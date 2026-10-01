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
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        """
        Args:
            input_tensor: (1, 3, H, W) normalised image tensor.
            class_idx: target class index. If None, uses predicted class.
        Returns:
            heatmap: (H, W) numpy array in [0, 1].
        """
        self.model.eval()
        output = self.model(input_tensor)

        # Handle ensemble output tuple
        if isinstance(output, tuple):
            output = output[0]

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)

        # Global Average Pool the gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam     = F.relu(cam)
        cam     = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, class_idx


class GradCAMPlusPlus(GradCAM):
    """Grad-CAM++ for sharper, more precise localization."""

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        if isinstance(output, tuple):
            output = output[0]
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward(retain_graph=True)

        grads        = self.gradients                        # (1, C, H, W)
        activations  = self.activations                      # (1, C, H, W)

        # Grad-CAM++ weights
        alpha_num   = grads ** 2
        alpha_denom = 2 * grads ** 2 + (activations * grads ** 3).sum(dim=(2, 3), keepdim=True) + 1e-7
        alpha       = alpha_num / alpha_denom
        weights     = (alpha * F.relu(score.exp() * grads)).sum(dim=(2, 3), keepdim=True)

        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, class_idx


def get_target_layer(model_name: str, model):
    """Returns the last convolutional layer for each architecture."""
    if model_name == "CNN":
        return model.stage4[0].pw          # last pointwise conv
    elif model_name == "ResNet50":
        return model.model.layer4[-1].conv3
    elif model_name == "EfficientNet":
        return model.model.features[-1][0]  # last conv in features
    raise ValueError(f"Unknown model: {model_name}")


def overlay_heatmap(image_np: np.ndarray, cam: np.ndarray,
                    alpha: float = 0.45, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    """
    Overlays Grad-CAM heatmap onto original image.
    Args:
        image_np: (H, W, 3) uint8 BGR image.
        cam:      (H, W) float32 array in [0, 1].
    Returns:
        overlay:  (H, W, 3) uint8 BGR with heatmap.
    """
    h, w = image_np.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap     = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
    overlay     = cv2.addWeighted(image_np, 1 - alpha, heatmap, alpha, 0)
    return overlay


def generate_multi_model_gradcam(
    models_dict: dict,
    input_tensor: torch.Tensor,
    original_image: np.ndarray,
    class_idx: int = None,
    save_path: str = None,
    use_plusplus: bool = True,
) -> dict:
    """
    Novel: Generates Grad-CAM for ALL 3 models side-by-side for comparison.
    Shows which regions each architecture focuses on.

    Args:
        models_dict: {"CNN": model, "ResNet50": model, "EfficientNet": model}
        input_tensor: preprocessed (1, 3, 224, 224)
        original_image: raw (H, W, 3) BGR numpy array
        class_idx: target class (None = predicted)
        save_path: save figure if provided
    Returns:
        cams: dict of {model_name: (H, W) cam array}
    """
    GradCAMClass = GradCAMPlusPlus if use_plusplus else GradCAM
    results      = {}

    fig, axes = plt.subplots(1, len(models_dict) + 1, figsize=(5 * (len(models_dict) + 1), 5))
    fig.patch.set_facecolor("#060d08")

    # Original image
    axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original", color="#00ff66", fontsize=12, pad=10)
    axes[0].axis("off")

    for ax, (name, model) in zip(axes[1:], models_dict.items()):
        target_layer = get_target_layer(name, model)
        gcam         = GradCAMClass(model, target_layer)
        cam, pred_cls = gcam.generate(input_tensor, class_idx)
        results[name] = cam

        overlay = overlay_heatmap(original_image.copy(), cam)
        ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}\n(Grad-CAM++)", color="#00cc55", fontsize=10, pad=10)
        ax.axis("off")

    plt.suptitle("PhytoSense — Multi-Model Grad-CAM Comparison",
                 color="#00ff66", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[Grad-CAM] Saved to {save_path}")

    plt.show()
    return results


def generate_severity_heatmap(cam: np.ndarray, threshold_mild=0.3,
                               threshold_moderate=0.55, threshold_severe=0.75):
    """
    Novel: Converts Grad-CAM activation into 3-level severity map.
    Returns coloured severity mask.
    """
    severity_map = np.zeros((*cam.shape, 3), dtype=np.uint8)
    severity_map[cam >= threshold_severe]   = [255, 50,  50]   # Red   — Severe
    severity_map[(cam >= threshold_moderate) & (cam < threshold_severe)] = [255, 165, 0]   # Orange — Moderate
    severity_map[(cam >= threshold_mild)     & (cam < threshold_moderate)] = [255, 235, 60]  # Yellow — Mild
    severity_map[cam < threshold_mild]      = [80,  200, 120]  # Green  — Healthy
    return severity_map
