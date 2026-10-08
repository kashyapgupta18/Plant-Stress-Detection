"""
PhytoSense AI — Inference Script
Usage:
    python predict.py --image path/to/leaf.jpg
    python predict.py --image leaf.jpg --model ensemble --gradcam --severity
"""

import argparse
import json
import torch
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from model import (
    PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
    PhytoSenseEnsemble, STRESS_CLASSES, TREATMENT_DB, SeverityEstimator
)
from gradcam import (
    GradCAMPlusPlus, get_target_layer,
    overlay_heatmap, generate_multi_model_gradcam, generate_severity_heatmap
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


def load_models(checkpoint_dir: str = "checkpoints") -> dict:
    """Load all three trained models."""
    import os
    models = {}

    cnn = PlantStressCNN().to(DEVICE).eval()
    ckpt = os.path.join(checkpoint_dir, "CNN_best.pt")
    if os.path.exists(ckpt):
        cnn.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    models["CNN"] = cnn

    resnet = ResNet50Stress().to(DEVICE).eval()
    ckpt = os.path.join(checkpoint_dir, "ResNet50_best.pt")
    if os.path.exists(ckpt):
        resnet.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    models["ResNet50"] = resnet

    effnet = EfficientNetB3Stress().to(DEVICE).eval()
    ckpt = os.path.join(checkpoint_dir, "EfficientNet_best.pt")
    if os.path.exists(ckpt):
        effnet.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    models["EfficientNet"] = effnet

    return models


def preprocess_image(image_path: str):
    """Returns (tensor, numpy_bgr) pair."""
    img_pil = Image.open(image_path).convert("RGB")
    img_np  = np.array(img_pil)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    tensor  = TRANSFORM(image=img_np)["image"].unsqueeze(0).to(DEVICE)
    return tensor, img_bgr, img_np


@torch.no_grad()
def predict_single_model(model, tensor):
    """Run single-model inference."""
    model.eval()
    output = model(tensor)
    if isinstance(output, tuple):
        output = output[0]
    if output.min() < 0:  # logits
        probs = torch.softmax(output, dim=-1)
    else:
        probs = output
    confidence, idx = probs.max(dim=-1)
    return {
        "prediction":    STRESS_CLASSES[idx.item()],
        "confidence":    round(confidence.item() * 100, 1),
        "probabilities": {
            cls: round(p * 100, 1)
            for cls, p in zip(STRESS_CLASSES, probs[0].tolist())
        },
    }


def run_ensemble_inference(models_dict: dict, tensor):
    """
    Novel: Weighted ensemble with per-model results.
    Returns full inference report.
    """
    individual = {}
    all_probs  = []
    weights    = [0.25, 0.35, 0.40]  # CNN, ResNet50, EfficientNet

    for (name, model), weight in zip(models_dict.items(), weights):
        result = predict_single_model(model, tensor)
        individual[name] = result
        probs  = torch.tensor(list(result["probabilities"].values()))
        all_probs.append(probs * weight)

    ensemble_probs = torch.stack(all_probs).sum(dim=0)
    conf, idx      = ensemble_probs.max(dim=-1)
    stress_class   = STRESS_CLASSES[idx.item()]
    confidence     = round(conf.item(), 1)

    severity        = SeverityEstimator.estimate(stress_class, conf.item())
    affected_pct    = SeverityEstimator.get_affected_percentage(conf.item(), stress_class)
    treatments      = TREATMENT_DB.get(stress_class, [])

    return {
        "stress_type":        stress_class,
        "ensemble_confidence": confidence,
        "severity":           severity,
        "affected_percentage": affected_pct,
        "individual_models":  individual,
        "ensemble_probabilities": {
            cls: round(p.item() * 100, 1)
            for cls, p in zip(STRESS_CLASSES, ensemble_probs)
        },
        "treatments": [
            {"title": t[0], "description": t[1], "urgency": t[2]}
            for t in treatments
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",       required=True, help="Path to leaf image")
    parser.add_argument("--checkpoint",  default="checkpoints")
    parser.add_argument("--gradcam",     action="store_true", help="Generate Grad-CAM heatmaps")
    parser.add_argument("--severity",    action="store_true", help="Show severity colour map")
    parser.add_argument("--output_dir",  default="outputs")
    parser.add_argument("--json_output", action="store_true", help="Print results as JSON")
    args = parser.parse_args()

    import os
    os.makedirs(args.output_dir, exist_ok=True)

    # Load
    print("[PhytoSense] Loading models...")
    models = load_models(args.checkpoint)

    # Preprocess
    tensor, img_bgr, img_rgb = preprocess_image(args.image)

    # Inference
    print("[PhytoSense] Running ensemble inference...")
    report = run_ensemble_inference(models, tensor)

    # Print results
    if args.json_output:
        print(json.dumps(report, indent=2))
    else:
        print("\n" + "="*55)
        print("  PHYTOSENSE AI — ANALYSIS REPORT")
        print("="*55)
        print(f"  Stress Type    : {report['stress_type']}")
        print(f"  Severity       : {report['severity']}")
        print(f"  Confidence     : {report['ensemble_confidence']}%")
        print(f"  Area Affected  : {report['affected_percentage']}%")
        print("\n  Individual Model Votes:")
        for name, res in report["individual_models"].items():
            print(f"    {name:15s}: {res['prediction']:22s} ({res['confidence']}%)")
        print("\n  Treatments:")
        for t in report["treatments"]:
            print(f"    [{t['urgency']:8s}] {t['title']}: {t['description'][:60]}...")
        print("="*55)

    # Grad-CAM
    if args.gradcam:
        print("[PhytoSense] Generating Grad-CAM visualizations...")
        save_path = os.path.join(args.output_dir, "gradcam_comparison.png")
        generate_multi_model_gradcam(
            models, tensor, img_bgr,
            class_idx=None,
            save_path=save_path,
            use_plusplus=True,
        )

    # Severity heatmap
    if args.severity:
        from gradcam import GradCAMPlusPlus, get_target_layer
        print("[PhytoSense] Generating severity heatmap...")
        target_layer = get_target_layer("EfficientNet", models["EfficientNet"])
        gcam         = GradCAMPlusPlus(models["EfficientNet"], target_layer)
        cam, _       = gcam.generate(tensor)
        sev_map      = generate_severity_heatmap(
            cv2.resize(cam, (img_bgr.shape[1], img_bgr.shape[0]))
        )
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_rgb);               axes[0].set_title("Original");          axes[0].axis("off")
        axes[1].imshow(sev_map);               axes[1].set_title("Severity Map");      axes[1].axis("off")
        axes[2].imshow(img_rgb); axes[2].imshow(sev_map, alpha=0.5)
        axes[2].set_title("Overlay");          axes[2].axis("off")
        plt.suptitle(f"Severity: {report['severity']} | {report['stress_type']}", fontsize=13)
        plt.tight_layout()
        sev_path = os.path.join(args.output_dir, "severity_map.png")
        plt.savefig(sev_path, dpi=120); plt.close()
        print(f"  Saved severity map → {sev_path}")

    return report


if __name__ == "__main__":
    main()
