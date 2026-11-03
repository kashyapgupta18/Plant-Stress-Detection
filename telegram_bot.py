"""
PhytoSense AI v2 — Telegram Bot
Novel: First plant stress detection system with Telegram integration.
Farmers can send a leaf photo directly in Telegram and get full diagnosis.

Setup:
    1. Create a bot via @BotFather on Telegram → get TOKEN
    2. pip install python-telegram-bot
    3. Set TOKEN in this file or as env variable TELEGRAM_BOT_TOKEN
    4. Run: python telegram_bot.py

Usage (farmer):
    - Send any leaf photo to the bot
    - Get instant diagnosis with severity + treatment
"""

import os
import io
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent))
from model import (
    PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
    STRESS_CLASSES, TREATMENT_DB, SeverityEstimator
)
from chatbot import get_chatbot_response

try:
    from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import (
        Application, CommandHandler, MessageHandler,
        filters, ContextTypes, CallbackQueryHandler
    )
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    print("[TelegramBot] python-telegram-bot not installed.")
    print("  Run: pip install python-telegram-bot")

TOKEN      = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
DEVICE     = torch.device("cpu")
CHECKPOINT = Path(__file__).parent / "checkpoints"
IMG_SIZE   = 224

TRANSFORM = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

SEV_EMOJI = {"None":"🟢", "Mild":"🟡", "Moderate":"🟠", "Severe":"🔴"}
URG_EMOJI = {"High":"🔴", "Medium":"🟡", "Low":"🟢"}

# Store per-user last diagnosis for chatbot context
user_context = {}


def load_models():
    models = {}
    for name, cls in [("CNN", PlantStressCNN), ("ResNet50", ResNet50Stress), ("EfficientNet", EfficientNetB3Stress)]:
        m = cls().to(DEVICE).eval()
        ckpt = CHECKPOINT / f"{name}_best.pt"
        if ckpt.exists():
            m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        models[name] = m
    print("[TelegramBot] Models loaded!")
    return models


@torch.no_grad()
def run_inference(image_bytes, models_dict):
    img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np  = np.array(img_pil)
    tensor  = TRANSFORM(image=img_np)["image"].unsqueeze(0).to(DEVICE)

    weights   = [0.25, 0.35, 0.40]
    all_probs = []
    individual = {}

    for (name, model), w in zip(models_dict.items(), weights):
        output = model(tensor)
        if isinstance(output, tuple): output = output[0]
        probs = torch.softmax(output, dim=-1) if output.min() < 0 else output
        conf, idx = probs.max(dim=-1)
        individual[name] = {"prediction": STRESS_CLASSES[idx.item()], "confidence": round(conf.item()*100,1)}
        all_probs.append(probs[0] * w)

    ens = torch.stack(all_probs).sum(dim=0)
    conf, idx   = ens.max(dim=-1)
    stress      = STRESS_CLASSES[idx.item()]
    confidence  = round(conf.item() * 100, 1)
    severity    = SeverityEstimator.estimate(stress, conf.item())
    affected    = SeverityEstimator.get_affected_percentage(conf.item(), stress)
    treatments  = TREATMENT_DB.get(stress, [])

    return {
        "stress_type": stress,
        "confidence": confidence,
        "severity": severity,
        "affected_percentage": affected,
        "individual_models": individual,
        "treatments": [{"title":t[0],"description":t[1],"urgency":t[2]} for t in treatments],
    }


def format_diagnosis_message(result):
    sev_emoji = SEV_EMOJI.get(result["severity"], "⚪")
    lines = [
        "🌿 *PhytoSense AI — Plant Diagnosis*",
        "━━━━━━━━━━━━━━━━━━━━",
        f"🔬 *Stress Type:* {result['stress_type']}",
        f"{sev_emoji} *Severity:* {result['severity']}",
        f"📊 *Confidence:* {result['confidence']}%",
        f"🍃 *Area Affected:* {result['affected_percentage']}%",
        "",
        "🤖 *Model Votes:*",
    ]
    for name, v in result["individual_models"].items():
        lines.append(f"  • {name}: {v['prediction']} ({v['confidence']}%)")

    lines += ["", "💊 *Treatments:*"]
    for t in result["treatments"][:3]:
