"""
PhytoSense AI — Evaluation & Report Generator
Run AFTER training all 3 models:
    python evaluate.py

Generates:
  1. Confusion matrix (per model + ensemble)
  2. Per-class accuracy, precision, recall, F1
  3. Training curve charts
  4. Model comparison bar chart
  5. Full evaluation report (JSON + PNG)
"""

import os, json, sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model import (
    PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
    STRESS_CLASSES, NUM_CLASSES
)
from train import PlantStressDataset, VAL_TRANSFORMS

DEVICE      = torch.device("cpu")
CHECKPOINT  = Path("checkpoints")
OUTPUT_DIR  = Path("evaluation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("  PhytoSense AI — Evaluation Report Generator")
print("=" * 60)

# ── Load Dataset ─────────────────────────────────────────────
print("\n[1/5] Loading validation dataset...")
full_ds = PlantStressDataset("data/PlantVillage", transform=VAL_TRANSFORMS)
n_val   = int(len(full_ds) * 0.2)
n_train = len(full_ds) - n_val
_, val_ds = torch.utils.data.random_split(
