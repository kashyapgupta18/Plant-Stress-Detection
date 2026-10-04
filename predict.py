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
