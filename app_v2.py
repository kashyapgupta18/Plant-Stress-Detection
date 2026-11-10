"""
PhytoSense AI v2 — Complete Flask Web Application
Novel Features:
  1. Real-time webcam detection
  2. AI Plant Doctor Chatbot
  3. Disease progression timeline
  4. Multi-leaf batch upload
  5. Telegram bot integration
Run: python app_v2.py → open http://localhost:5000
"""

import os, io, sys, json, base64, traceback, uuid
from pathlib import Path
import torch, numpy as np, cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from flask import Flask, render_template, request, jsonify, session
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import (PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
                   STRESS_CLASSES, TREATMENT_DB, SeverityEstimator)
from database import init_db, save_scan, get_plant_timeline, get_all_plants, save_chat_message, get_chat_history
from chatbot import get_chatbot_response

app = Flask(__name__)
app.secret_key = "phytosense-secret-2026"
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024

DEVICE     = torch.device("cpu")
CHECKPOINT = Path(__file__).parent / "checkpoints"
IMG_SIZE   = 224

TRANSFORM = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

# ── Load models ───────────────────────────────────────────────
print("[PhytoSense v2] Loading models...")
MODELS = {}
for name, cls in [("CNN",PlantStressCNN),("ResNet50",ResNet50Stress),("EfficientNet",EfficientNetB3Stress)]:
    m = cls().to(DEVICE).eval()
    ck = CHECKPOINT / f"{name}_best.pt"
    if ck.exists():
        m.load_state_dict(torch.load(ck, map_location=DEVICE))
        print(f"  ✓ {name} loaded")
    MODELS[name] = m
print("[PhytoSense v2] Ready!\n")
def is_leaf_image(img_np):
    """
    Strict leaf validator using multiple checks:
    1. Green/plant color dominance
    2. Texture analysis (leaves have organic texture)
    3. Rejection of common non-leaf scenes
    """
    img_float = img_np.astype(np.float32)
    r = img_float[:,:,0]
    g = img_float[:,:,1]
    b = img_float[:,:,2]

    mean_r = r.mean()
    mean_g = g.mean()
    mean_b = b.mean()
    total  = mean_r + mean_g + mean_b + 1e-6

    # ── CHECK 1: Reject obviously non-leaf scenes ──────────────
    # Mostly white (paper, wall, sky)
    if img_float.mean() > 190:
        return False, 0.0

    # Mostly black (night, dark room)
    if img_float.mean() < 25:
        return False, 0.0

    # Mostly blue (sky, water, blue objects)
    if mean_b > mean_g * 1.25 and mean_b > mean_r * 1.1:
        return False, 0.0

    # Mostly red (faces, red objects)
    if mean_r > mean_g * 1.6 and mean_r > mean_b * 1.6:
        return False, 0.0

    # Mostly grey (concrete, roads, metal)
    # Calculate diffs for later use
    r_g_diff = abs(mean_r - mean_g)
    g_b_diff = abs(mean_g - mean_b)
    r_b_diff = abs(mean_r - mean_b)

    # Mostly grey only if VERY uniform AND very bright (walls/concrete)
    if r_g_diff < 8 and g_b_diff < 8 and r_b_diff < 8 and img_float.mean() > 160:
        return False, 0.0

    # ── CHECK 2: Plant pixel analysis ─────────────────────────
    # Pure green leaves
    green_pixels = (
        (g > r * 1.08) &
        (g > b * 1.08) &
        (g > 40)
    )

    # Yellowish-green (stressed/drought leaves)
    yellow_green = (
        (g > b * 1.15) &
        (r > b * 0.9) &
        (g > 50) &
        (r < 220)
    )

    # Brown/dark (diseased/dry leaves)
    brown_pixels = (
        (r > 60) & (r < 200) &
        (g > 40) & (g < 160) &
        (b < 100) &
        (r > g) & (g > b * 1.1)
    )

    # Yellow (nutrient deficiency)
    yellow_pixels = (
        (r > 150) & (g > 140) &
        (b < 100) &
        (r > b * 1.8) & (g > b * 1.6)
    )

    h, w = img_np.shape[:2]
    total_pixels = h * w

    green_ratio  = green_pixels.sum()  / total_pixels
    yellow_g_ratio = yellow_green.sum() / total_pixels
    brown_ratio  = brown_pixels.sum()  / total_pixels
    yellow_ratio = yellow_pixels.sum() / total_pixels

    plant_ratio = green_ratio + yellow_g_ratio * 0.8 + brown_ratio * 0.6 + yellow_ratio * 0.7

    # ── CHECK 3: Texture check (leaves aren't smooth) ──────────
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Too smooth = screen, paper, solid colored object
    if laplacian_var < 80 and plant_ratio < 0.25:
        return False, plant_ratio

    # ── CHECK 4: Edge density (leaves have veins/edges) ────────
    edges = cv2.Canny(gray, 30, 100)
    edge_density = edges.sum() / (255 * total_pixels)

# ── FINAL DECISION ──────────────────────────────────────────
