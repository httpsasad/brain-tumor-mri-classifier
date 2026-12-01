import base64
import io

import numpy as np
import torch

from brain_tumor.explain import GradCAM, explain_image, overlay_heatmap, overlay_to_base64_png
from brain_tumor.model import build_model
from brain_tumor.utils import load_image_bytes
from tests.conftest import make_synthetic_image


def test_gradcam_heatmap_shape_and_range():
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    tensor = torch.randn(1, 3, 224, 224)
    gradcam = GradCAM(model)
    try:
        heatmap, class_idx = gradcam(tensor)
    finally:
        gradcam.close()
    # EfficientNet-B0 downsamples 224 -> 7x7 at the last conv block.
    assert heatmap.shape == (7, 7)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert 0 <= class_idx < 4


def test_explain_image_overlay_size(sample_image_bytes):
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    image = load_image_bytes(sample_image_bytes)
    result = explain_image(model, image)
    assert result["predicted_class"] in ["glioma", "meningioma", "pituitary", "notumor"]
    assert result["overlay"].size == (224, 224)
    assert result["heatmap"].shape == (7, 7)


def test_overlay_heatmap_and_base64():
    image = make_synthetic_image("glioma", seed=3)
    heatmap = np.random.default_rng(0).random((7, 7)).astype(np.float32)
    overlay = overlay_heatmap(image, heatmap)
    assert overlay.size == image.size
    encoded = overlay_to_base64_png(overlay)
    raw = base64.b64decode(encoded)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic bytes
    assert len(raw) > 100


def test_gradcam_plus_plus_and_target_class(sample_image_bytes):
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    image = load_image_bytes(sample_image_bytes)
    result = explain_image(
        model, image, method="gradcam++", target_class="meningioma"
    )
    assert result["gradcam_class"] == "meningioma"
    assert result["method"] == "gradcam++"
    assert result["heatmap"].shape == (7, 7)
    assert result["heatmap_rgba"].mode == "RGBA"
    assert result["heatmap_rgba"].size == image.size
