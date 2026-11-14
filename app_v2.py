"""
PhytoSense AI v2 — Complete Flask Web Application
Novel Features:
  1. Real-time webcam detection
  2. AI Plant Doctor Chatbot
  3. Disease progression timeline
  4. Multi-leaf batch upload
  5. Telegram bot integration
Run: python app_v2.py → open http://localhost:5000
"""

import os, io, sys, json, base64, traceback, uuid
from pathlib import Path
import torch, numpy as np, cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from flask import Flask, render_template, request, jsonify, session
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import (PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
                   STRESS_CLASSES, TREATMENT_DB, SeverityEstimator)
from database import init_db, save_scan, get_plant_timeline, get_all_plants, save_chat_message, get_chat_history
from chatbot import get_chatbot_response

app = Flask(__name__)
app.secret_key = "phytosense-secret-2026"
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024

DEVICE     = torch.device("cpu")
CHECKPOINT = Path(__file__).parent / "checkpoints"
IMG_SIZE   = 224

TRANSFORM = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

# ── Load models ───────────────────────────────────────────────
print("[PhytoSense v2] Loading models...")
MODELS = {}
for name, cls in [("CNN",PlantStressCNN),("ResNet50",ResNet50Stress),("EfficientNet",EfficientNetB3Stress)]:
    m = cls().to(DEVICE).eval()
    ck = CHECKPOINT / f"{name}_best.pt"
    if ck.exists():
        m.load_state_dict(torch.load(ck, map_location=DEVICE))
        print(f"  ✓ {name} loaded")
    MODELS[name] = m
print("[PhytoSense v2] Ready!\n")
def is_leaf_image(img_np):
    """
    Strict leaf validator using multiple checks:
    1. Green/plant color dominance
    2. Texture analysis (leaves have organic texture)
    3. Rejection of common non-leaf scenes
    """
    img_float = img_np.astype(np.float32)
    r = img_float[:,:,0]
    g = img_float[:,:,1]
    b = img_float[:,:,2]

    mean_r = r.mean()
    mean_g = g.mean()
    mean_b = b.mean()
    total  = mean_r + mean_g + mean_b + 1e-6

    # ── CHECK 1: Reject obviously non-leaf scenes ──────────────
    # Mostly white (paper, wall, sky)
    if img_float.mean() > 190:
        return False, 0.0

    # Mostly black (night, dark room)
    if img_float.mean() < 25:
        return False, 0.0

    # Mostly blue (sky, water, blue objects)
    if mean_b > mean_g * 1.25 and mean_b > mean_r * 1.1:
        return False, 0.0

    # Mostly red (faces, red objects)
    if mean_r > mean_g * 1.6 and mean_r > mean_b * 1.6:
        return False, 0.0

    # Mostly grey (concrete, roads, metal)
    # Calculate diffs for later use
    r_g_diff = abs(mean_r - mean_g)
    g_b_diff = abs(mean_g - mean_b)
    r_b_diff = abs(mean_r - mean_b)

    # Mostly grey only if VERY uniform AND very bright (walls/concrete)
    if r_g_diff < 8 and g_b_diff < 8 and r_b_diff < 8 and img_float.mean() > 160:
        return False, 0.0

    # ── CHECK 2: Plant pixel analysis ─────────────────────────
    # Pure green leaves
    green_pixels = (
        (g > r * 1.08) &
        (g > b * 1.08) &
        (g > 40)
    )

    # Yellowish-green (stressed/drought leaves)
    yellow_green = (
        (g > b * 1.15) &
        (r > b * 0.9) &
        (g > 50) &
        (r < 220)
    )

    # Brown/dark (diseased/dry leaves)
    brown_pixels = (
        (r > 60) & (r < 200) &
        (g > 40) & (g < 160) &
        (b < 100) &
        (r > g) & (g > b * 1.1)
    )

    # Yellow (nutrient deficiency)
    yellow_pixels = (
        (r > 150) & (g > 140) &
        (b < 100) &
        (r > b * 1.8) & (g > b * 1.6)
    )

    h, w = img_np.shape[:2]
    total_pixels = h * w

    green_ratio  = green_pixels.sum()  / total_pixels
    yellow_g_ratio = yellow_green.sum() / total_pixels
    brown_ratio  = brown_pixels.sum()  / total_pixels
    yellow_ratio = yellow_pixels.sum() / total_pixels

    plant_ratio = green_ratio + yellow_g_ratio * 0.8 + brown_ratio * 0.6 + yellow_ratio * 0.7

    # ── CHECK 3: Texture check (leaves aren't smooth) ──────────
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Too smooth = screen, paper, solid colored object
    if laplacian_var < 80 and plant_ratio < 0.25:
        return False, plant_ratio

    # ── CHECK 4: Edge density (leaves have veins/edges) ────────
    edges = cv2.Canny(gray, 30, 100)
    edge_density = edges.sum() / (255 * total_pixels)

# ── FINAL DECISION ──────────────────────────────────────────
    # If green ratio is strong enough alone → definitely leaf
    if green_ratio > 0.20:
        return True, plant_ratio

    # If moderate plant ratio + some texture → likely leaf
    if plant_ratio > 0.18 and laplacian_var > 80:
        return True, plant_ratio

    # Borderline — any plant pixels + edges
    if plant_ratio > 0.12 and edge_density > 0.015 and laplacian_var > 60:
        return True, plant_ratio

    # Last chance — if image has decent texture and some plant color
    if plant_ratio > 0.10 and laplacian_var > 200:
        return True, plant_ratio

    return False, plant_ratio

# ── Helpers ───────────────────────────────────────────────────────────────────
def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    np_img = np.array(img)
    tensor = TRANSFORM(image=np_img)["image"].unsqueeze(0).to(DEVICE)
    return tensor, np_img

@torch.no_grad()
def run_ensemble(tensor):
    weights, all_probs, individual = [0.25,0.35,0.40], [], {}
    for (name, model), w in zip(MODELS.items(), weights):
        out = model(tensor)
        if isinstance(out, tuple): out = out[0]
        probs = torch.softmax(out, dim=-1) if out.min()<0 else out
        conf, idx = probs.max(dim=-1)
        individual[name] = {"prediction":STRESS_CLASSES[idx.item()],"confidence": round(conf.item()*100, 1),
                            "probabilities":{c:round(p*100,2) for c,p in zip(STRESS_CLASSES,probs[0].tolist())}}
        all_probs.append(probs[0] * w)
    ep = torch.stack(all_probs).sum(0)
    conf, idx = ep.max(0)
    sc = STRESS_CLASSES[idx.item()]
    return {
        "stress_type": sc,
        "confidence": round(conf.item()*100,1),
        "severity": SeverityEstimator.estimate(sc, conf.item()),
        "affected_percentage": SeverityEstimator.get_affected_percentage(conf.item(), sc),
        "low_confidence": conf.item() * 100 < 60,
        "confidence_warning": "Low confidence — this crop type may not be in our training data (Tomato, Pepper, Potato supported). Results may be inaccurate." if conf.item() * 100 < 60 else None,
        "individual_models": individual,
        "ensemble_probabilities": {c:round(p.item()*100,2) for c,p in zip(STRESS_CLASSES,ep)},
        "treatments": [{"title":t[0],"description":t[1],"urgency":t[2]} for t in TREATMENT_DB.get(sc,[])],
    }

def generate_gradcam(model_name, tensor, img_np, class_idx=None):
    if model_name not in MODELS:
        return None
    model = MODELS[model_name]
    act, grad = {}, {}
    if model_name == "CNN":       target = model.stage4[0].pw
    elif model_name == "ResNet50": target = model.model.layer4[-1].conv3
    else:                          target = model.model.features[-1][0]
    h1 = target.register_forward_hook(lambda m,i,o: act.update({'v':o.detach()}))
    h2 = target.register_full_backward_hook(lambda m,gi,go: grad.update({'v':go[0].detach()}))
    try:
        out = model(tensor)
        if isinstance(out, tuple): out = out[0]
        if class_idx is None: class_idx = out.argmax(1).item()
        model.zero_grad(); out[0, class_idx].backward(retain_graph=True)
        w = grad['v'].mean(dim=(2,3), keepdim=True)
        cam = torch.relu((w * act['v']).sum(1)).squeeze().cpu().numpy()
        if cam.max() > cam.min(): cam = (cam - cam.min()) / (cam.max() - cam.min())
        h, wi = img_np.shape[:2]
        cam_r = cv2.resize(cam, (wi, h))
        hm = cv2.applyColorMap(np.uint8(255*cam_r), cv2.COLORMAP_JET)
        ov = cv2.addWeighted(cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR), 0.55, hm, 0.45, 0)
        ov_rgb = cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO(); Image.fromarray(ov_rgb).save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode()
    except: return None
    finally: h1.remove(); h2.remove()

def make_prob_chart(probs):
    fig, ax = plt.subplots(figsize=(7,3.5))
    fig.patch.set_facecolor('#0a1a0e'); ax.set_facecolor('#0d2010')
    vals = list(probs.values()); mx = max(vals)
    colors = ['#00e05a' if v==mx else '#1a5a30' for v in vals]
    bars = ax.barh(list(probs.keys()), vals, color=colors, height=0.55, edgecolor='none')
    ax.set_xlim(0,105); ax.set_xlabel('Confidence (%)', color='#4a8a5a', fontsize=9)
    ax.tick_params(colors='#4a8a5a', labelsize=8)
    for sp in ax.spines.values(): sp.set_color('#1a3a20')
    ax.xaxis.grid(True, color='#1a3a20', linewidth=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, vals):
        ax.text(val+1, bar.get_y()+bar.get_height()/2, f'{val:.1f}%', va='center', color='#00e05a', fontsize=8)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format='PNG', facecolor=fig.get_facecolor(), dpi=120); plt.close()
    return base64.b64encode(buf.getvalue()).decode()

def make_timeline_chart(timeline):
    """Generate progression chart showing severity over time."""
    if len(timeline) < 2: return None
    dates = [t["scan_date"][:10] for t in timeline]
    confs = [t["confidence"] for t in timeline]
    sevmap = {"None":0,"Mild":1,"Moderate":2,"Severe":3}
    sevs  = [sevmap.get(t["severity"],0) for t in timeline]
    colors_map = {0:'#4caf50',1:'#ffe55c',2:'#ff9800',3:'#ff4444'}

    fig, (ax1, ax2) = plt.subplots(2,1, figsize=(8,5), sharex=True)
    fig.patch.set_facecolor('#0a1a0e')
    for ax in [ax1,ax2]: ax.set_facecolor('#0d2010')

    ax1.plot(dates, confs, 'o-', color='#00e05a', linewidth=2, markersize=7)
    ax1.fill_between(range(len(dates)), confs, alpha=0.15, color='#00e05a')
    ax1.set_ylabel('Confidence %', color='#4a8a5a', fontsize=9)
    ax1.tick_params(colors='#4a8a5a', labelsize=7)
    ax1.set_ylim(0,105); ax1.yaxis.grid(True, color='#1a3a20', linewidth=0.5)
    for sp in ax1.spines.values(): sp.set_color('#1a3a20')
    ax1.set_title('Disease Progression Timeline', color='#00e05a', fontsize=11, pad=8)

    bar_colors = [colors_map[s] for s in sevs]
    ax2.bar(range(len(dates)), [s+1 for s in sevs], color=bar_colors, edgecolor='none', width=0.6)
    ax2.set_yticks([1,2,3,4]); ax2.set_yticklabels(['None','Mild','Moderate','Severe'], fontsize=7, color='#4a8a5a')
    ax2.set_xticks(range(len(dates))); ax2.set_xticklabels(dates, rotation=30, ha='right', fontsize=7, color='#4a8a5a')
    ax2.set_ylabel('Severity', color='#4a8a5a', fontsize=9)
    ax2.yaxis.grid(True, color='#1a3a20', linewidth=0.5)
    for sp in ax2.spines.values(): sp.set_color('#1a3a20')

    plt.tight_layout(pad=1.5)
    buf = io.BytesIO(); plt.savefig(buf, format='PNG', facecolor=fig.get_facecolor(), dpi=130); plt.close()
    return base64.b64encode(buf.getvalue()).decode()

def img_to_b64(np_img):
    buf = io.BytesIO(); Image.fromarray(np_img).save(buf, format='JPEG', quality=82)
    return base64.b64encode(buf.getvalue()).decode()

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'session_id' not in session: session['session_id'] = str(uuid.uuid4())
    return render_template('index_v2.html')

@app.route('/analyse', methods=['POST'])
def analyse():
    if 'image' not in request.files: return jsonify({'error':'No image'}),400
    f = request.files['image']
    try:
        img_bytes = f.read()
        tensor, img_np = preprocess(img_bytes)

        # Leaf validation check
        leaf_ok, plant_ratio = is_leaf_image(img_np)
        if not leaf_ok:
            return jsonify({
                'error': 'not_a_leaf',
                'message': f'No plant leaf detected in this image (plant pixel ratio: {plant_ratio:.1%}). Please upload a clear photo of a plant leaf.',
                'plant_ratio': round(plant_ratio * 100, 1)
            }), 422

        result = run_ensemble(tensor)
        result['original_image'] = img_to_b64(img_np)
        result['gradcam_image']  = generate_gradcam('EfficientNet', tensor, img_np,
                                   STRESS_CLASSES.index(result['stress_type']))
        result['prob_chart']     = make_prob_chart(result['ensemble_probabilities'])

        # Auto-generate plant_id from filename if not provided
        plant_id   = request.form.get('plant_id', '').strip()
        plant_name = request.form.get('plant_name', '').strip()
        notes      = request.form.get('notes', '')

        if not plant_id:
            # Generate from filename + timestamp
            import time
            base = Path(f.filename).stem[:8] if f.filename else 'plant'
            plant_id = f"{base}-{int(time.time())%10000}"

        if not plant_name:
            plant_name = result['stress_type'] + ' Plant'

        # Always save to DB
        save_scan(plant_id, plant_name, result,
                  result['original_image'], result['gradcam_image'], notes)

        result['plant_id'] = plant_id
        result['plant_name'] = plant_name

        session['last_diagnosis'] = {k:v for k,v in result.items()
                                     if k not in ['original_image','gradcam_image','prob_chart']}
        return jsonify(result)
    except Exception as e:
        traceback.print_exc(); return jsonify({'error':str(e)}),500

# ── FEATURE 1: Webcam ─────────────────────────────────────────────────────────
@app.route('/webcam_analyse', methods=['POST'])
def webcam_analyse():
    """Analyse a base64 frame from webcam."""
    data = request.get_json()
    if not data or 'frame' not in data: return jsonify({'error':'No frame'}),400
    try:
        img_data = base64.b64decode(data['frame'].split(',')[1] if ',' in data['frame'] else data['frame'])
        tensor, img_np = preprocess(img_data)
        result = run_ensemble(tensor)
        result['gradcam_image'] = generate_gradcam('EfficientNet', tensor, img_np,
                                  STRESS_CLASSES.index(result['stress_type']))
        session['last_diagnosis'] = {k:v for k,v in result.items() if 'image' not in k and 'chart' not in k}
        return jsonify(result)
    except Exception as e:
        traceback.print_exc(); return jsonify({'error':str(e)}),500

# ── FEATURE 2: Chatbot ────────────────────────────────────────────────────────
@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    if not data or 'message' not in data: return jsonify({'error':'No message'}),400
    user_msg  = data['message']
    diagnosis = session.get('last_diagnosis')
    sid = session.get('session_id', 'default')
    save_chat_message(sid, 'user', user_msg)
    response = get_chatbot_response(user_msg, diagnosis)
    save_chat_message(sid, 'assistant', response)
    return jsonify({'response': response})

# ── FEATURE 3: Timeline ───────────────────────────────────────────────────────
@app.route('/timeline/<plant_id>')
def timeline(plant_id):
    tl = get_plant_timeline(plant_id)
    chart = make_timeline_chart(tl)
    return jsonify({'timeline': tl, 'chart': chart})

@app.route('/plants')
def plants():
    return jsonify({'plants': get_all_plants()})

# ── FEATURE 4: Batch upload ───────────────────────────────────────────────────
@app.route('/batch_analyse', methods=['POST'])
def batch_analyse():
    files = request.files.getlist('images')
    if not files: return jsonify({'error':'No images'}),400
    results = []
    for f in files[:20]:  # limit to 20
        try:
            tensor, img_np = preprocess(f.read())
            res = run_ensemble(tensor)
            res['filename']       = f.filename
            res['thumbnail']      = img_to_b64(img_np)
            res['gradcam_image']  = generate_gradcam('EfficientNet', tensor, img_np,
                                    STRESS_CLASSES.index(res['stress_type']))
            results.append(res)
        except Exception as e:
            results.append({'filename': f.filename, 'error': str(e)})

    # Summary stats
    stress_counts = {}
    for r in results:
        if 'stress_type' in r:
            s = r['stress_type']
            stress_counts[s] = stress_counts.get(s, 0) + 1

    return jsonify({'results': results, 'summary': stress_counts, 'total': len(results)})

@app.route('/health')
def health():
    return jsonify({'status':'ok','models':list(MODELS.keys()),'version':'2.0'})

@app.route('/evaluation')
def evaluation():
    import base64
    charts = {}
    eval_dir = Path(__file__).parent / "evaluation_results"
    for chart in ["confusion_matrices","per_class_f1","model_comparison","training_history"]:
        img_path = eval_dir / f"{chart}.png"
        if img_path.exists():
            with open(img_path, "rb") as f:
                charts[chart] = base64.b64encode(f.read()).decode()
    metrics_path = eval_dir / "metrics_report.json"
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
    return jsonify({"charts": charts, "metrics": metrics})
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
        if not leaf_ok and plant_ratio < 0.05:
            return jsonify({
                'error': 'not_a_leaf',
                'message': f'No plant leaf detected (plant ratio: {plant_ratio:.1%}). Please upload a clear leaf photo.'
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
            gradcam_b64 = generate_gradcam(
                name, tensor, img_np,
                STRESS_CLASSES.index(stress) if stress in STRESS_CLASSES else None
            ) # pyright: ignore[reportInvalidTypeForm]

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

if __name__ == '__main__':
    print("="*55)
    print("  PhytoSense AI v2 — All Novel Features Active")
    print("  → http://localhost:5000")
    print("="*55)
    app.run(debug=False, host='0.0.0.0', port=5000)
