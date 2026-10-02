"""
PhytoSense AI — Inference Script
Usage:
    python predict.py --image path/to/leaf.jpg
    python predict.py --image leaf.jpg --model ensemble --gradcam --severity
"""

import argparse
import json
import torch
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from model import (
    PlantStressCNN, ResNet50Stress, EfficientNetB3Stress,
    PhytoSenseEnsemble, STRESS_CLASSES, TREATMENT_DB, SeverityEstimator
)
from gradcam import (
    GradCAMPlusPlus, get_target_layer,
    overlay_heatmap, generate_multi_model_gradcam, generate_severity_heatmap
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
