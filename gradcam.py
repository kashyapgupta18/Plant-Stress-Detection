"""
PhytoSense AI — Grad-CAM Explainability Module
Generates per-class activation heatmaps for CNN, ResNet50, EfficientNet.
Novel contribution: multi-model Grad-CAM comparison overlay.
"""

import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Registers forward/backward hooks on the target convolutional layer.
    """

    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.activations  = None
        self.gradients    = None
        self._register_hooks()

    def _register_hooks(self):
