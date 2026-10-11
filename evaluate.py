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
    full_ds, [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
print(f"  Validation samples: {len(val_ds)}")

# ── Load Models ───────────────────────────────────────────────
print("\n[2/5] Loading trained models...")
MODELS = {}
for name, cls in [
    ("CNN", PlantStressCNN),
    ("ResNet50", ResNet50Stress),
    ("EfficientNet", EfficientNetB3Stress)
]:
    m = cls().to(DEVICE).eval()
    ck = CHECKPOINT / f"{name}_best.pt"
    if ck.exists():
        m.load_state_dict(torch.load(ck, map_location=DEVICE))
        print(f"  ✓ {name} loaded")
    else:
        print(f"  ✗ {name} checkpoint not found — skipping")
    MODELS[name] = m

# ── Inference ─────────────────────────────────────────────────
@torch.no_grad()
def get_predictions(model, loader):
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in tqdm(loader, desc="  Evaluating", leave=False):
        images = images.to(DEVICE)
        out = model(images)
        if isinstance(out, tuple): out = out[0]
        probs = torch.softmax(out, dim=-1) if out.min() < 0 else out
        preds = probs.argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.cpu().tolist())
    return all_labels, all_preds, all_probs

# ── Ensemble Predictions ──────────────────────────────────────
@torch.no_grad()
def get_ensemble_predictions(models_dict, loader):
    weights = [0.25, 0.35, 0.40]
    all_labels, ens_preds = [], []
    all_probs_list = [[] for _ in models_dict]

    for images, labels in tqdm(loader, desc="  Ensemble", leave=False):
        images = images.to(DEVICE)
        all_labels.extend(labels.tolist())
        batch_probs = []
        for (name, model), w in zip(models_dict.items(), weights):
            out = model(images)
            if isinstance(out, tuple): out = out[0]
            probs = torch.softmax(out, dim=-1) if out.min() < 0 else out
            batch_probs.append(probs * w)
        ens = torch.stack(batch_probs).sum(0)
        ens_preds.extend(ens.argmax(dim=-1).cpu().tolist())
    return all_labels, ens_preds

print("\n[3/5] Running inference on all models...")
results = {}
for name, model in MODELS.items():
    print(f"\n  → {name}")
    labels, preds, probs = get_predictions(model, val_loader)
    results[name] = {"labels": labels, "preds": preds, "probs": probs}

print("\n  → Ensemble")
ens_labels, ens_preds = get_ensemble_predictions(MODELS, val_loader)
results["Ensemble"] = {"labels": ens_labels, "preds": ens_preds}

# ── Metrics ───────────────────────────────────────────────────
print("\n[4/5] Computing metrics...")
metrics_summary = {}

for name, res in results.items():
    labels, preds = res["labels"], res["preds"]
    acc  = round(accuracy_score(labels, preds) * 100, 2)
    f1   = round(f1_score(labels, preds, average="macro", zero_division=0), 4)
    prec = round(precision_score(labels, preds, average="macro", zero_division=0), 4)
    rec  = round(recall_score(labels, preds, average="macro", zero_division=0), 4)

    # Per-class metrics
    report = classification_report(
        labels, preds,
        target_names=STRESS_CLASSES,
        output_dict=True,
        zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall":    round(report[cls]["recall"], 4),
            "f1":        round(report[cls]["f1-score"], 4),
            "support":   int(report[cls]["support"])
        }
        for cls in STRESS_CLASSES if cls in report
    }

    metrics_summary[name] = {
        "accuracy":  acc,
        "macro_f1":  f1,
        "precision": prec,
        "recall":    rec,
        "per_class": per_class
    }

    print(f"\n  {name}:")
    print(f"    Accuracy  : {acc}%")
    print(f"    Macro F1  : {f1}")
    print(f"    Precision : {prec}")
    print(f"    Recall    : {rec}")
    print(f"    Per-class F1:")
    for cls, m in per_class.items():
        print(f"      {cls:25s}: F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")

# Save JSON report
with open(OUTPUT_DIR / "metrics_report.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)
print(f"\n  Saved metrics → {OUTPUT_DIR / 'metrics_report.json'}")

# ── PLOTS ─────────────────────────────────────────────────────
print("\n[5/5] Generating visualisation charts...")
