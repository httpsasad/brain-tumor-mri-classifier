"""Grad-CAM & Grad-CAM++: where did the model look?

Hooks capture the activations and gradients of the last convolutional
block of the backbone; their channel-weighted combination is the
class-activation heatmap, upsampled and overlaid on the original MRI.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import CLASSES, IMAGE_SIZE, LOW_CONFIDENCE_THRESHOLD
from .model import get_last_conv_layer
from .predict import format_logits
from .utils import load_image, load_image_bytes, preprocess_image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer=None,
                 method: str = "gradcam"):
        if method not in ("gradcam", "gradcam++"):
            raise ValueError(f"Unsupported explanation method: {method!r}")
        self.model = model
        self.model.eval()
        self.method = method
        self.target_layer = target_layer or get_last_conv_layer(model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.last_logits: torch.Tensor | None = None
        self._fwd = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def _compute_weights(self, acts: torch.Tensor, grads: torch.Tensor) -> torch.Tensor:
        if self.method == "gradcam++":
            grad_sq = grads.pow(2)
            grad_cu = grad_sq * grads
            global_sum = (acts * grad_cu).sum(dim=(2, 3), keepdim=True)
            denom = (2.0 * grad_sq + global_sum).clamp_min(1e-8)
            alpha = grad_sq / denom
            return (alpha * torch.relu(grads)).sum(dim=(2, 3), keepdim=True)
        return grads.mean(dim=(2, 3), keepdim=True)

    def __call__(self, tensor: torch.Tensor, class_idx: int | None = None):
        """Return (heatmap 2-D float array in [0, 1], explained class idx)."""
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(tensor)
            self.last_logits = logits.detach()
            if class_idx is None:
                class_idx = int(torch.argmax(logits, dim=1).item())
            score = logits[0, class_idx]
            score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire")
        weights = self._compute_weights(self.activations, self.gradients)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)[0, 0]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy(), class_idx

    def close(self):
        self._fwd.remove()
        self._bwd.remove()


def _heatmap_rgb(heatmap: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    heat_resized = cv2.resize(heatmap, size)
    heat_u8 = np.uint8(255 * np.clip(heat_resized, 0.0, 1.0))
    coloured = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB), heat_resized


def overlay_heatmap(original: Image.Image, heatmap: np.ndarray,
                    alpha: float = 0.45) -> Image.Image:
    """Blend a JET-coloured heatmap onto the original image (same size)."""
    coloured, _ = _heatmap_rgb(heatmap, (original.width, original.height))
    base = np.asarray(original.convert("RGB")).astype(np.float32)
    blended = np.clip((1 - alpha) * base + alpha * coloured.astype(np.float32),
                      0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def heatmap_to_rgba_png(heatmap: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Render JET heatmap as transparent RGBA image for interactive blending."""
    coloured, heat_resized = _heatmap_rgb(heatmap, size)
    alpha = np.uint8(255 * np.clip(heat_resized * 0.85, 0.0, 0.90))
    rgba = np.dstack([coloured, alpha])
    return Image.fromarray(rgba, mode="RGBA")


def explain_image(
    model,
    image: Image.Image,
    device=None,
    class_idx: int | None = None,
    classes=None,
    top_k: int = 3,
    method: str = "gradcam",
    target_class: str | None = None,
    image_size: int = IMAGE_SIZE,
    letterbox: bool = True,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
):
    """Return dict with prediction, top-k, heatmap overlay PIL image and array."""
    device = device or next(model.parameters()).device
    classes = list(classes or CLASSES)
    if target_class is not None:
        if target_class not in classes:
            raise ValueError(f"Unknown target class: {target_class!r}")
        class_idx = classes.index(target_class)

    tensor = preprocess_image(image, image_size=image_size, letterbox=letterbox).to(device)
    gradcam = GradCAM(model, method=method)
    try:
        heatmap, explained_idx = gradcam(tensor, class_idx)
        pred = format_logits(
            gradcam.last_logits,
            classes=classes,
            top_k=top_k,
            confidence_threshold=confidence_threshold,
        )
    finally:
        gradcam.close()
    overlay = overlay_heatmap(image, heatmap)
    heatmap_rgba = heatmap_to_rgba_png(heatmap, (image.width, image.height))
    return {
        "predicted_class": pred["predicted_class"],
        "label": pred["label"],
        "confidence": pred["confidence"],
        "low_confidence": pred["low_confidence"],
        "entropy": pred["entropy"],
        "top_predictions": pred["top_predictions"],
        "all_probabilities": pred["all_probabilities"],
        "gradcam_class": classes[explained_idx],
        "class_index": explained_idx,
        "method": method,
        "heatmap": heatmap,
        "overlay": overlay,
        "heatmap_rgba": heatmap_rgba,
    }


def explain_file(path: str | Path, model, device=None, **kwargs):
    return explain_image(model, load_image(path), device, **kwargs)


def explain_bytes(data: bytes, model, device=None, **kwargs):
    return explain_image(model, load_image_bytes(data), device, **kwargs)


def overlay_to_base64_png(overlay: Image.Image) -> str:
    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
