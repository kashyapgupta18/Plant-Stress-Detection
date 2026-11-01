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

