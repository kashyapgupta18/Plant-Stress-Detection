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

DARK_BG   = "#0a1a0e"
CARD_BG   = "#0d2010"
GREEN     = "#00cc55"
MUTED     = "#4a7a55"
AXIS_COL  = "#6aaa78"

def apply_dark_style(fig, axes_list):
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes_list:
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=AXIS_COL, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#1e4a28")
        ax.xaxis.label.set_color(AXIS_COL)
        ax.yaxis.label.set_color(AXIS_COL)
        ax.title.set_color(GREEN)

# ── Plot 1: Confusion Matrices (2×2 grid) ─────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle("PhytoSense AI — Confusion Matrices", color=GREEN, fontsize=15, fontweight="bold", y=1.01)
fig.patch.set_facecolor(DARK_BG)

model_names = ["CNN", "ResNet50", "EfficientNet", "Ensemble"]
positions   = [(0,0), (0,1), (1,0), (1,1)]

for mn, (r, c) in zip(model_names, positions):
    ax  = axes[r][c]
    res = results[mn]
    cm  = confusion_matrix(res["labels"], res["preds"])
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    sns.heatmap(
        cm_pct, annot=True, fmt=".1f", cmap="Greens",
        xticklabels=[c[:8] for c in STRESS_CLASSES],
        yticklabels=[c[:8] for c in STRESS_CLASSES],
        ax=ax, cbar=False,
        annot_kws={"size": 9},
        linewidths=0.5, linecolor="#1e4a28"
    )
    acc = metrics_summary[mn]["accuracy"]
    f1  = metrics_summary[mn]["macro_f1"]
    ax.set_title(f"{mn}  |  Acc: {acc}%  |  F1: {f1}", color=GREEN, fontsize=11, pad=8)
    ax.set_xlabel("Predicted", color=AXIS_COL, fontsize=9)
    ax.set_ylabel("True", color=AXIS_COL, fontsize=9)
    ax.tick_params(colors=AXIS_COL, labelsize=8)
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values(): sp.set_color("#1e4a28")

plt.tight_layout(pad=2)
plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print("  ✓ confusion_matrices.png")

# ── Plot 2: Per-Class F1 Comparison ───────────────────────────
fig, ax = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)

x      = np.arange(len(STRESS_CLASSES))
width  = 0.2
colors = [GREEN, "#00b4a0", "#f5c518", "#ff9800"]

for i, (mn, col) in enumerate(zip(model_names, colors)):
    f1s = [metrics_summary[mn]["per_class"].get(cls, {}).get("f1", 0) for cls in STRESS_CLASSES]
    bars = ax.bar(x + i * width, f1s, width, label=mn, color=col, alpha=0.88, edgecolor="none")
    for bar, val in zip(bars, f1s):
        if val > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7, color=col)

ax.set_xlabel("Stress Class", color=AXIS_COL, fontsize=10)
ax.set_ylabel("F1 Score", color=AXIS_COL, fontsize=10)
ax.set_title("Per-Class F1 Score — All Models vs Ensemble", color=GREEN, fontsize=12, pad=10)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(STRESS_CLASSES, rotation=15, ha="right", color=AXIS_COL, fontsize=9)
ax.set_ylim(0, 1.12)
ax.yaxis.grid(True, color="#1e4a28", linewidth=0.5)
ax.set_axisbelow(True)
ax.tick_params(colors=AXIS_COL)
for sp in ax.spines.values(): sp.set_color("#1e4a28")
legend = ax.legend(facecolor=DARK_BG, edgecolor="#1e4a28", labelcolor=AXIS_COL, fontsize=9)
fig.suptitle("PhytoSense AI — Per-Class F1 Score Comparison", color=GREEN, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "per_class_f1.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("  ✓ per_class_f1.png")

# ── Plot 3: Model Comparison Summary ──────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("PhytoSense AI — Model Comparison Summary", color=GREEN, fontsize=13, fontweight="bold")

metrics_to_plot = [
    ("accuracy",  "Accuracy (%)",  [metrics_summary[m]["accuracy"] for m in model_names]),
    ("macro_f1",  "Macro F1",      [metrics_summary[m]["macro_f1"] for m in model_names]),
    ("precision", "Precision",     [metrics_summary[m]["precision"] for m in model_names]),
]
bar_colors = [GREEN, "#00b4a0", "#f5c518", "#ff9800"]

for ax, (key, ylabel, vals) in zip(axes, metrics_to_plot):
    bars = ax.bar(model_names, vals, color=bar_colors, edgecolor="none", width=0.55)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}" if key != "accuracy" else f"{val:.1f}%",
                ha="center", va="bottom", fontsize=9, color="white")
    ax.set_ylabel(ylabel, color=AXIS_COL, fontsize=9)
    ax.set_title(ylabel, color=GREEN, fontsize=10, pad=8)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=AXIS_COL, labelsize=9)
    ax.yaxis.grid(True, color="#1e4a28", linewidth=0.5)
    ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_color("#1e4a28")

plt.tight_layout(pad=2)
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("  ✓ model_comparison.png")

# ── Plot 4: Training History ───────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("PhytoSense AI — Training History", color=GREEN, fontsize=13, fontweight="bold")
colors_hist = {
    "CNN": GREEN, "ResNet50": "#00b4a0", "EfficientNet": "#f5c518"
}
for mn, col in colors_hist.items():
    hist_file = CHECKPOINT / f"{mn}_history.json"
    if not hist_file.exists():
        continue
    with open(hist_file) as f:
        hist = json.load(f)
    epochs = range(1, len(hist["val_acc"]) + 1)
    for ax, (train_key, val_key, title) in zip(axes, [
        ("train_loss", "val_loss", "Loss"),
        ("train_acc",  "val_acc",  "Accuracy (%)"),
        (None,         "val_f1",   "Validation F1"),
    ]):
        if train_key:
            ax.plot(epochs, hist[train_key], "--", color=col, alpha=0.5, linewidth=1.5)
        ax.plot(epochs, hist[val_key], "-", color=col, label=mn, linewidth=2, marker="o", markersize=4)
        ax.set_title(title, color=GREEN, fontsize=10)
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=AXIS_COL, labelsize=8)
        ax.yaxis.grid(True, color="#1e4a28", linewidth=0.5)
        ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_color("#1e4a28")
        legend = ax.legend(facecolor=DARK_BG, edgecolor="#1e4a28", labelcolor=AXIS_COL, fontsize=8)

plt.tight_layout(pad=2)
plt.savefig(OUTPUT_DIR / "training_history.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("  ✓ training_history.png")

# ── Final Summary ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  EVALUATION COMPLETE")
print("=" * 60)
print(f"\n  Output folder: {OUTPUT_DIR.absolute()}")
print("\n  Files generated:")
for f in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"    ✓ {f.name}")
for f in sorted(OUTPUT_DIR.glob("*.json")):
    print(f"    ✓ {f.name}")

print("\n  FINAL RESULTS:")
print(f"  {'Model':15s} {'Accuracy':>10s} {'Macro F1':>10s} {'Precision':>10s} {'Recall':>10s}")
print("  " + "-" * 55)
for mn in model_names:
    m = metrics_summary[mn]
    print(f"  {mn:15s} {m['accuracy']:>9.2f}% {m['macro_f1']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f}")
print("=" * 60)
