"""
PhytoSense AI — Model Definitions
Deep Learning Based Plant Stress Detection
Models: Custom CNN + ResNet50 + EfficientNet-B3 Ensemble
Novel: Multi-stress (not just disease), Grad-CAM explainability,
       Severity scoring, Treatment recommendation output
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, EfficientNet_B3_Weights


# ─────────────────────────────────────────────
# STRESS CLASS CONFIG
# ─────────────────────────────────────────────

STRESS_CLASSES = [
    "Healthy",
    "Leaf Disease",
    "Drought Stress",
    "Nutrient Deficiency",
    "Pest Damage",
]

SEVERITY_THRESHOLDS = {
