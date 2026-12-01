"""Shared fixtures: sys.path setup + a tiny synthetic dataset."""
import os
import sys
from pathlib import Path

# Tests must not depend on whether a smoke-train checkpoint happens to
# exist in models/ — point MODEL_PATH at a file that never exists.
os.environ["MODEL_PATH"] = "/tmp/brain-tumor-test-no-checkpoint/best.pt"

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]
CENTRES = {"glioma": (70, 70), "meningioma": (154, 70), "pituitary": (112, 160)}


def make_synthetic_image(cls: str, seed: int = 0, size: int = 224) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.normal(loc=28, scale=10, size=(size, size))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    if cls in CENTRES:
        draw = ImageDraw.Draw(img)
        cx, cy = CENTRES[cls]
        draw.ellipse([cx - 25, cy - 25, cx + 25, cy + 25], fill=(240, 240, 240))
    return img


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    """Small 4-class dataset on disk: 8 images per class (32 total)."""
    root = tmp_path_factory.mktemp("synthetic")
    for i, cls in enumerate(CLASSES):
        folder = root / cls
        folder.mkdir()
        for j in range(8):
            make_synthetic_image(cls, seed=i * 10 + j).save(folder / f"{cls}_{j}.jpg")
    return root


@pytest.fixture(scope="session")
def sample_image_bytes():
    import io

    buf = io.BytesIO()
    make_synthetic_image("glioma", seed=1).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def sample_image_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("img") / "glioma.jpg"
    make_synthetic_image("glioma", seed=1).save(path)
    return path
