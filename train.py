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
    # Nutrient Deficiency — new folder
    "nutrient":             "Nutrient Deficiency",
}

# Albumentations augmentation pipeline — simulates real field conditions
TRAIN_TRANSFORMS = A.Compose([
    A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.7, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.Rotate(limit=30, p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.6),
    A.GaussNoise(p=0.3),
    A.MotionBlur(blur_limit=5, p=0.2),
    A.RandomShadow(p=0.2),           # simulates field lighting variation
    A.CoarseDropout(num_holes_range=(1,8), hole_height_range=(8,16), hole_width_range=(8,16), p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

VAL_TRANSFORMS = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


class PlantStressDataset(Dataset):
    """
    Loads images from PlantVillage directory structure.
    Maps raw folder names to 5 stress classes.
    Supports custom stress datasets (drought, nutrient deficiency images).
    """

    def __init__(self, root_dir: str, transform=None, split="train"):
        self.root_dir  = Path(root_dir)
        self.transform = transform
        self.samples   = []
        self.class_counts = {c: 0 for c in STRESS_CLASSES}

        self._scan_directory()

    def _scan_directory(self):
        for folder in self.root_dir.iterdir():
            if not folder.is_dir():
                continue
            folder_lower = folder.name.lower()

            # Match folder name to stress class
            stress_class = None
            for key, val in PLANTVILLAGE_MAP.items():
                if key in folder_lower:
                    stress_class = val
                    break

            if stress_class is None:
                # Try to infer from folder name directly
                for sc in STRESS_CLASSES:
                    if sc.lower().replace(" ", "_") in folder_lower:
                        stress_class = sc
                        break

            if stress_class is None:
                print(f"  [WARN] Unknown folder: {folder.name} — skipping")
                continue

            label = STRESS_CLASSES.index(stress_class)
            for img_path in folder.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    self.samples.append((str(img_path), label))
                    self.class_counts[stress_class] += 1

        print(f"[Dataset] Loaded {len(self.samples)} samples")
        for cls, count in self.class_counts.items():
            print(f"  {cls:25s}: {count:5d}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, label


# ─────────────────────────────────────────────
# FOCAL LOSS  (Novel: handles class imbalance)
# ─────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy examples, focuses on hard misclassifications.
    Critical for plant stress datasets where 'Healthy' dominates.
    """
    def __init__(self, alpha=1.0, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha     = alpha
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none")
        pt      = torch.exp(-ce_loss)
        f_loss  = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return f_loss.mean() if self.reduction == "mean" else f_loss


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        with torch.amp.autocast("cpu", enabled=False):
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            # For ensemble, convert log-softmax
            if outputs.min() >= 0:  # probabilities
                loss = nn.NLLLoss()(torch.log(outputs + 1e-9), labels)
            else:
                loss = criterion(outputs, labels)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        if outputs.min() >= 0:
            loss = nn.NLLLoss()(torch.log(outputs + 1e-9), labels)
        else:
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / total, 100.0 * correct / total, f1, all_preds, all_labels


def train_model(model, train_loader, val_loader, model_name,
                epochs=30, lr=1e-3, save_dir="checkpoints"):

    os.makedirs(save_dir, exist_ok=True)
    criterion  = FocalLoss(gamma=2.0)
    optimizer  = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler     = torch.amp.GradScaler("cpu", enabled=False)

    best_f1, patience, no_improve = 0.0, 7, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}

    print(f"\n{'='*55}")
    print(f"  Training: {model_name}  |  Epochs: {epochs}  |  LR: {lr}")
    print(f"{'='*55}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss,   val_acc, val_f1, preds, labels = evaluate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        improved = ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            torch.save(model.state_dict(),
                       os.path.join(save_dir, f"{model_name}_best.pt"))
            improved = "  ✓ saved"
        else:
            no_improve += 1

        print(
            f"  Epoch {epoch:3d}/{epochs} | "
            f"Loss {train_loss:.4f}/{val_loss:.4f} | "
            f"Acc {train_acc:.1f}%/{val_acc:.1f}% | "
            f"F1 {val_f1:.4f} | "
            f"{time.time()-t0:.1f}s{improved}"
        )

        if no_improve >= patience:
            print(f"  [Early Stop] No improvement for {patience} epochs.")
            break

    # Final metrics
    print(f"\n  Best macro-F1: {best_f1:.4f}")
    present = sorted(set(labels)); print(classification_report(labels, preds, target_names=[STRESS_CLASSES[i] for i in present], labels=present))

    # Save history
    with open(os.path.join(save_dir, f"{model_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, model_name, save_dir)
    plot_confusion_matrix(labels, preds, model_name, save_dir)

    return best_f1


def plot_training_curves(history, model_name, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"PhytoSense — {model_name} Training", fontsize=13)

    for ax, (key1, key2, title) in zip(axes, [
        ("train_loss", "val_loss", "Loss"),
        ("train_acc",  "val_acc",  "Accuracy (%)"),
        (None,         "val_f1",   "Validation Macro-F1"),
    ]):
        if key1:
            ax.plot(history[key1], label="Train")
        ax.plot(history[key2], label="Val")
        ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_curves.png"), dpi=120)
    plt.close()


def plot_confusion_matrix(labels, preds, model_name, save_dir):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=STRESS_CLASSES, yticklabels=STRESS_CLASSES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_confusion.png"), dpi=120)
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PhytoSense Training")
    parser.add_argument("--data_dir",   type=str, default="data/PlantVillage")
    parser.add_argument("--save_dir",   type=str, default="checkpoints")
    parser.add_argument("--model",      type=str, default="all",
                        choices=["cnn", "resnet50", "efficientnet", "ensemble", "all"])
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--val_split",  type=float, default=0.2)
    args = parser.parse_args()

    # Build dataset
    full_dataset = PlantStressDataset(args.data_dir, transform=TRAIN_TRANSFORMS)
    n_val  = int(len(full_dataset) * args.val_split)
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    # Apply val transforms to val set
    val_ds.dataset.transform = VAL_TRANSFORMS

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=False
)

    results = {}

    # Train individual models
    if args.model in ("cnn", "all"):
        cnn = PlantStressCNN().to(DEVICE)
        f1  = train_model(cnn, train_loader, val_loader, "CNN",
                          args.epochs, args.lr, args.save_dir)
        results["CNN"] = f1

    if args.model in ("resnet50", "all"):
        resnet = ResNet50Stress().to(DEVICE)
        f1     = train_model(resnet, train_loader, val_loader, "ResNet50",
                             args.epochs, args.lr * 0.1, args.save_dir)
        results["ResNet50"] = f1

    if args.model in ("efficientnet", "all"):
        effnet = EfficientNetB3Stress().to(DEVICE)
        f1     = train_model(effnet, train_loader, val_loader, "EfficientNet",
                             args.epochs, args.lr * 0.1, args.save_dir)
        results["EfficientNet"] = f1

    # Ensemble fine-tune (load best checkpoints)
    if args.model in ("ensemble", "all"):
        cnn    = PlantStressCNN().to(DEVICE)
        resnet = ResNet50Stress().to(DEVICE)
        effnet = EfficientNetB3Stress().to(DEVICE)

        for m, name in [(cnn, "CNN"), (resnet, "ResNet50"), (effnet, "EfficientNet")]:
            ckpt = os.path.join(args.save_dir, f"{name}_best.pt")
            if os.path.exists(ckpt):
                m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                print(f"[Ensemble] Loaded {name} from {ckpt}")

        ensemble = PhytoSenseEnsemble(cnn, resnet, effnet).to(DEVICE)
        f1 = train_model(ensemble, train_loader, val_loader, "Ensemble",
                         epochs=10, lr=1e-4, save_dir=args.save_dir)
        results["Ensemble"] = f1

    print("\n" + "="*55)
    print("  FINAL RESULTS SUMMARY")
    print("="*55)
    for model_name, f1 in results.items():
        print(f"  {model_name:15s}: Macro-F1 = {f1:.4f}")


if __name__ == "__main__":
    main()
