# Add this route to app_v2.py before if __name__ == '__main__':

@app.route('/compare', methods=['POST'])
def compare():
    """
    Novel: Run all 3 models individually on same image.
    Returns per-model Grad-CAM, predictions, confidence, probabilities.
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image'}), 400
    f = request.files['image']
    try:
        img_bytes = f.read()
        tensor, img_np = preprocess(img_bytes)

        # Leaf validation
        leaf_ok, plant_ratio = is_leaf_image(img_np)
        if not leaf_ok:
            return jsonify({
                'error': 'not_a_leaf',
                'message': f'No plant leaf detected. Please upload a clear leaf photo.'
            }), 422

        original_b64 = img_to_b64(img_np)
        comparison   = {}
        weights = {"CNN": 0.25, "ResNet50": 0.35, "EfficientNet": 0.40}

        for name, model in MODELS.items():
            # Individual prediction
            with torch.no_grad():
                out = model(tensor)
                if isinstance(out, tuple): out = out[0]
                probs = torch.softmax(out, dim=-1) if out.min() < 0 else out
                conf, idx = probs.max(dim=-1)

            stress   = STRESS_CLASSES[idx.item()]
            conf_pct = round(conf.item() * 100, 1)
            severity = SeverityEstimator.estimate(stress, conf.item())
            affected = SeverityEstimator.get_affected_percentage(conf.item(), stress)

            # Individual Grad-CAM
            gradcam_b64 = generate_gradcam(name, tensor, img_np,
                                           STRESS_CLASSES.index(stress))

            comparison[name] = {
                "stress_type":   stress,
                "confidence":    conf_pct,
                "severity":      severity,
                "affected_pct":  affected,
                "weight":        weights[name],
                "gradcam":       gradcam_b64,
                "probabilities": {
                    cls: round(p * 100, 2)
                    for cls, p in zip(STRESS_CLASSES, probs[0].tolist())
                },
                "treatments": [
                    {"title": t[0], "description": t[1], "urgency": t[2]}
                    for t in TREATMENT_DB.get(stress, [])[:2]
                ]
            }

        # Ensemble result
        all_probs = []
        for (name, model), w in zip(MODELS.items(), [0.25, 0.35, 0.40]):
            with torch.no_grad():
                out = model(tensor)
                if isinstance(out, tuple): out = out[0]
                probs = torch.softmax(out, dim=-1) if out.min() < 0 else out
            all_probs.append(probs[0] * w)

        ep      = torch.stack(all_probs).sum(0)
        e_conf, e_idx = ep.max(0)
        e_stress = STRESS_CLASSES[e_idx.item()]

        ensemble = {
            "stress_type":   e_stress,
            "confidence":    round(e_conf.item() * 100, 1),
            "severity":      SeverityEstimator.estimate(e_stress, e_conf.item()),
            "affected_pct":  SeverityEstimator.get_affected_percentage(e_conf.item(), e_stress),
            "gradcam":       generate_gradcam('EfficientNet', tensor, img_np,
                                              STRESS_CLASSES.index(e_stress)),
            "probabilities": {
                cls: round(p.item() * 100, 2)
                for cls, p in zip(STRESS_CLASSES, ep)
            }
        }

        # Agreement analysis
        predictions = [comparison[m]["stress_type"] for m in MODELS]
        agreement   = len(set(predictions)) == 1
        agree_pct   = max(predictions.count(p) for p in set(predictions)) / len(predictions) * 100

        return jsonify({
            "original_image": original_b64,
            "models":         comparison,
            "ensemble":       ensemble,
            "agreement":      agreement,
            "agree_pct":      round(agree_pct, 1),
            "verdict":        "Strong consensus" if agreement else
                              "Partial agreement" if agree_pct >= 67 else
                              "Models disagree — ensemble used"
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
