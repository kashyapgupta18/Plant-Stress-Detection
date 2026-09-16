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

