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
