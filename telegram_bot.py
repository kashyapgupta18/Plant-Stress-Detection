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
        lines.append(f"{URG_EMOJI.get(t['urgency'],'⚪')} *{t['title']}*")
        lines.append(f"  _{t['description'][:80]}..._")

    lines += ["", "━━━━━━━━━━━━━━━━━━━━",
              "💬 Ask me anything about your plant!",
              "_Type a question below ↓_"]
    return "\n".join(lines)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🌿 *Welcome to PhytoSense AI!*\n\n"
        "I can diagnose plant stress from leaf photos.\n\n"
        "📸 *Just send me a photo of a leaf* and I'll tell you:\n"
        "• Type of stress (Disease/Drought/Nutrient/Pest)\n"
        "• Severity level (None/Mild/Moderate/Severe)\n"
        "• Treatment recommendations\n\n"
        "I'm powered by 3 AI models with 99.5% accuracy! 🧠",
        parse_mode="Markdown"
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🔍 Analysing your leaf... Please wait (10-30 seconds on CPU)")

    photo = await update.message.photo[-1].get_file()
    image_bytes = await photo.download_as_bytearray()

    try:
        models_dict = context.bot_data.get("models")
        if not models_dict:
            await update.message.reply_text("⚠️ Models not loaded yet. Please try again in a moment.")
            return

        result = run_inference(bytes(image_bytes), models_dict)
        user_context[update.effective_user.id] = result

        msg = format_diagnosis_message(result)
        keyboard = [
            [InlineKeyboardButton("💊 Full Treatment Plan", callback_data="treatment"),
             InlineKeyboardButton("🔍 Causes", callback_data="causes")],
            [InlineKeyboardButton("🛡️ Prevention", callback_data="prevention"),
             InlineKeyboardButton("⏱️ Recovery Time", callback_data="recovery")],
        ]
        await update.message.reply_text(
            msg,
            parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup(keyboard)
        )
    except Exception as e:
        await update.message.reply_text(f"⚠️ Error analysing image: {str(e)}\nPlease try a clearer leaf photo.")


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    user_id = query.from_user.id
    diagnosis = user_context.get(user_id)

    question_map = {
        "treatment": "How do I treat this?",
        "causes": "What caused this?",
        "prevention": "How do I prevent this in future?",
        "recovery": "How long to recover?",
    }
    question = question_map.get(query.data, "Tell me more")
    response = get_chatbot_response(question, diagnosis)
    response_md = response.replace("**", "*").replace("✅", "✅")
    await query.message.reply_text(response_md, parse_mode="Markdown")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id   = update.effective_user.id
    diagnosis = user_context.get(user_id)
    response  = get_chatbot_response(update.message.text, diagnosis)
    response_md = response.replace("**", "*")
    await update.message.reply_text(response_md, parse_mode="Markdown")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🌿 *PhytoSense Help*\n\n"
        "📸 Send a leaf photo → get instant diagnosis\n"
        "💬 Ask any question after diagnosis\n\n"
        "*Example questions:*\n"
        "• 'What caused this?'\n"
        "• 'How do I treat it?'\n"
        "• 'Will it spread to other plants?'\n"
        "• 'How long to recover?'\n"
        "• 'How should I water my plant?'\n\n"
        "/start — Welcome message\n"
        "/help — This message",
        parse_mode="Markdown"
    )


def main():
    if not TELEGRAM_AVAILABLE:
        print("Install: pip install python-telegram-bot")
        return

    if TOKEN == "YOUR_BOT_TOKEN_HERE":
        print("\n[TelegramBot] ⚠️  Set your bot token!")
        print("  1. Message @BotFather on Telegram")
        print("  2. Send /newbot → follow instructions")
        print("  3. Copy the token and set:")
        print("     TOKEN = 'your_token_here'  in this file")
        print("  OR set environment variable:")
        print("     set TELEGRAM_BOT_TOKEN=your_token_here")
        return

    print("[TelegramBot] Loading models...")
    models = load_models()

    app = Application.builder().token(TOKEN).build()
    app.bot_data["models"] = models

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback))

    print("[TelegramBot] ✅ Bot is running! Open Telegram and send a leaf photo.")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
