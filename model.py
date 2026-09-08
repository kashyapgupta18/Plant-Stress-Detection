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
    "Healthy":             (1.0, "None"),
    "Leaf Disease":        (0.85, "Severe", 0.65, "Moderate", "Mild"),
    "Drought Stress":      (0.80, "Severe", 0.55, "Moderate", "Mild"),
    "Nutrient Deficiency": (0.75, "Severe", 0.50, "Moderate", "Mild"),
    "Pest Damage":         (0.80, "Severe", 0.60, "Moderate", "Mild"),
}

TREATMENT_DB = {
    "Healthy": [
        ("Maintain Regimen",      "Continue current watering and fertilisation schedule.",    "Low"),
        ("Preventive Spray",      "Apply neem oil solution every 2 weeks as prevention.",     "Low"),
        ("Soil Health Check",     "Test soil pH quarterly; maintain between 6.0–7.0.",        "Low"),
    ],
    "Leaf Disease": [
        ("Fungicide Application", "Apply copper-based fungicide every 7–10 days.",           "High"),
        ("Remove Infected Leaves","Prune and dispose of affected foliage immediately.",       "High"),
        ("Improve Air Circulation","Space plants adequately and avoid overhead watering.",    "Medium"),
        ("Biological Control",    "Introduce Trichoderma-based bioagent to soil.",           "Medium"),
    ],
    "Drought Stress": [
        ("Immediate Irrigation",  "Water deeply at root zone; aim for 2–3 cm soil moisture.","High"),
        ("Mulching",              "Apply 5–8 cm organic mulch to retain soil moisture.",     "Medium"),
