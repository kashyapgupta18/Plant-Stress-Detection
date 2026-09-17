"""
PhytoSense AI — Full Training Pipeline
Deep Learning Based Plant Stress Detection Using Kaggle Dataset (PlantVillage)

Run:
    python train.py --epochs 30 --batch_size 32 --model all

Novel features trained here:
  1. Multi-stress classification (5 classes incl. drought & nutrient deficiency)
  2. Data augmentation with albumentations (realistic field conditions)
  3. Focal Loss (handles class imbalance without oversampling)
  4. Cosine annealing LR schedule with warm restarts
  5. Early stopping with best-model checkpoint
  6. Per-class accuracy metrics + confusion matrix
"""

import argparse
import os
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from model import (
    PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
    PhytoSenseEnsemble, STRESS_CLASSES, NUM_CLASSES, SeverityEstimator
)


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE     = 224
SEED         = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"[PhytoSense] Device: {DEVICE}")
print(f"[PhytoSense] Stress classes: {STRESS_CLASSES}")


# ─────────────────────────────────────────────
# DATASET  (PlantVillage + stress augmentation)
# ─────────────────────────────────────────────

# Mapping PlantVillage folders → our 5 stress classes
PLANTVILLAGE_MAP = {
    # Leaf Disease
    "early_blight":         "Leaf Disease",
    "late_blight":          "Leaf Disease",
    "bacterial_spot":       "Leaf Disease",
    "leaf_mold":            "Leaf Disease",
    "septoria":             "Leaf Disease",
    "mosaic_virus":         "Leaf Disease",
    "yellow_leaf_curl":     "Leaf Disease",
    "target_spot":          "Leaf Disease",
    "leaf_blight":          "Leaf Disease",
    "cercospora":           "Leaf Disease",
    "common_rust":          "Leaf Disease",
    "black_rot":            "Leaf Disease",
    "powdery_mildew":       "Leaf Disease",
    "scab":                 "Leaf Disease",
    # Pest Damage
    "spider_mites":         "Pest Damage",
    "mites":                "Pest Damage",
    # Healthy
    "healthy":              "Healthy",
    # Drought Stress — new folder
    "drought":              "Drought Stress",
