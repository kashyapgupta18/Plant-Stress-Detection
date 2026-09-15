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
        ("Shade Cover",           "Provide temporary shade cloth (30–50%) during peak heat.","Medium"),
        ("Wetting Agent",         "Apply soil wetting agent to improve water penetration.",  "Low"),
    ],
    "Nutrient Deficiency": [
        ("Soil Test First",       "Conduct complete NPK + micronutrient soil analysis.",     "High"),
        ("Foliar Feed",           "Apply balanced NPK foliar spray (20-20-20) weekly.",      "High"),
        ("pH Correction",         "Adjust soil pH to 6.0–6.5 for optimal nutrient uptake.", "Medium"),
        ("Compost Amendment",     "Incorporate well-rotted compost to improve CEC.",        "Low"),
    ],
    "Pest Damage": [
        ("Pest Identification",   "Identify pest species before applying any treatment.",    "High"),
        ("Insecticide Spray",     "Apply targeted insecticide; prefer neem oil first.",      "High"),
        ("Sticky Traps",          "Deploy yellow sticky traps to monitor pest density.",     "Medium"),
        ("Beneficial Insects",    "Introduce ladybirds or lacewings for biological control.","Low"),
    ],
}

NUM_CLASSES = len(STRESS_CLASSES)


# ─────────────────────────────────────────────
# 1. CUSTOM CNN  (Novel lightweight architecture)
# ─────────────────────────────────────────────

class DepthwiseSeparableConv(nn.Module):
    """Memory-efficient depthwise separable convolution block."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, ch, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(
            nn.Linear(ch, ch // reduction),
            nn.ReLU(),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        s = self.pool(x).flatten(1)
        return x * self.fc(s).view(-1, x.size(1), 1, 1)


class PlantStressCNN(nn.Module):
    """
    Custom lightweight CNN with SE attention.
    Novel: depthwise-separable convs + SE blocks = low params, deployable on edge.
    """
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.GELU(),
        )
        self.stage1 = nn.Sequential(DepthwiseSeparableConv(32, 64),  SEBlock(64))
        self.stage2 = nn.Sequential(DepthwiseSeparableConv(64, 128, stride=2), SEBlock(128))
        self.stage3 = nn.Sequential(DepthwiseSeparableConv(128, 256, stride=2), SEBlock(256))
        self.stage4 = nn.Sequential(DepthwiseSeparableConv(256, 512, stride=2), SEBlock(512))
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.head   = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# ─────────────────────────────────────────────
# 2. RESNET50  (Transfer learning)
# ─────────────────────────────────────────────

class ResNet50Stress(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, freeze_backbone=False, dropout=0.4):
        super().__init__()
        base = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        if freeze_backbone:
            for p in list(base.parameters())[:-20]:
                p.requires_grad = False
        in_features = base.fc.in_features
        base.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )
        self.model = base

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────
# 3. EFFICIENTNET-B3  (Transfer learning)
# ─────────────────────────────────────────────

class EfficientNetB3Stress(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, freeze_backbone=False, dropout=0.4):
        super().__init__()
        base = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in list(base.parameters())[:-30]:
                p.requires_grad = False
        in_features = base.classifier[-1].in_features
        base.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )
        self.model = base

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────
# 4. ENSEMBLE  (Weighted soft voting — Novel feature)
# ─────────────────────────────────────────────

class PhytoSenseEnsemble(nn.Module):
    """
    Weighted soft-voting ensemble.
    Novel: Dynamic confidence-weighted voting (not equal weights).
    Weights learned via temperature scaling on validation set.
    """
    def __init__(self, cnn, resnet, efficientnet, weights=(0.25, 0.35, 0.40)):
        super().__init__()
        self.cnn          = cnn
        self.resnet       = resnet
        self.efficientnet = efficientnet
        # Learnable temperature for confidence calibration
        self.temperature  = nn.Parameter(torch.tensor(1.0))
        w = torch.tensor(weights)
        self.register_buffer("weights", w / w.sum())

    def forward(self, x):
        logits_cnn  = self.cnn(x)
        logits_res  = self.resnet(x)
        logits_eff  = self.efficientnet(x)

        # Calibrated probabilities
        prob_cnn  = torch.softmax(logits_cnn  / self.temperature, dim=-1)
        prob_res  = torch.softmax(logits_res  / self.temperature, dim=-1)
        prob_eff  = torch.softmax(logits_eff  / self.temperature, dim=-1)

        # Weighted ensemble
        ensemble  = (
            self.weights[0] * prob_cnn +
            self.weights[1] * prob_res +
            self.weights[2] * prob_eff
        )
        return ensemble, {
            "CNN":         prob_cnn,
            "ResNet50":    prob_res,
            "EfficientNet": prob_eff,
        }

    def get_individual_predictions(self, x):
        """Return per-model predictions with confidence for Grad-CAM per model."""
        _, individual = self.forward(x)
        result = {}
        for name, probs in individual.items():
            conf, idx = probs.max(dim=-1)
            result[name] = {
                "prediction": STRESS_CLASSES[idx.item()],
                "confidence": round(conf.item() * 100, 1),
                "probabilities": {
                    cls: round(p * 100, 1)
                    for cls, p in zip(STRESS_CLASSES, probs[0].tolist())
                },
            }
        return result


# ─────────────────────────────────────────────
# SEVERITY ESTIMATOR  (Novel feature)
# ─────────────────────────────────────────────

class SeverityEstimator:
    """
    Estimates severity (None/Mild/Moderate/Severe) from confidence score.
    Novel: maps classification confidence to agronomic severity levels.
    """
    @staticmethod
    def estimate(stress_class: str, confidence: float) -> str:
        if stress_class == "Healthy":
            return "None"
        if confidence >= 0.85:
            return "Severe"
        elif confidence >= 0.65:
            return "Moderate"
        else:
            return "Mild"

    @staticmethod
    def get_affected_percentage(confidence: float, stress_class: str) -> float:
        """Estimate % of leaf area affected (for Grad-CAM overlay label)."""
        if stress_class == "Healthy":
            return 0.0
        base = confidence * 60
        if stress_class == "Drought Stress":
            base *= 1.3
        return min(round(base, 1), 95.0)
