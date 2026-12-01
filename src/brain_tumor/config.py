"""Configuration: defaults + optional config.yaml loading.

The YAML file is the single source of truth for training runs; every
value here is the fallback when no YAML (or no key) is present, so the
package also works standalone (e.g. in tests) without the file.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is in requirements.txt
    yaml = None

CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]

CLASS_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumor",
    "notumor": "No tumor",
}

CLASS_DESCRIPTIONS = {
    "glioma": "Tumor arising from glial cells in the brain or spinal cord.",
    "meningioma": "Tumor arising from the meninges, the membranes around the brain.",
    "pituitary": "Tumor of the pituitary gland, at the base of the brain.",
    "notumor": "No tumor visible in this MRI slice.",
}

IMAGE_SIZE = 224
NUM_CLASSES = 4
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
MODEL_NAME = "efficientnet_b0"
SUPPORTED_MODELS = ("efficientnet_b0", "efficientnet_b2", "convnext_tiny", "resnet50")
LABEL_SMOOTHING = 0.1
SEED = 42
EARLY_STOPPING_PATIENCE = 5
LOW_CONFIDENCE_THRESHOLD = 0.60

# ImageNet mean/std — EfficientNet-B0 was designed around these.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def default_config() -> dict:
    """Return the full default configuration as a nested dict."""
    return {
        "model": {
            "name": MODEL_NAME,
            "num_classes": NUM_CLASSES,
            "dropout": DROPOUT,
            "pretrained": False,
            "freeze_backbone": False,
            "label_smoothing": LABEL_SMOOTHING,
            "use_focal_loss": False,
            "focal_gamma": 2.0,
            "confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        },
        "data": {
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "num_workers": 2,
            "train_split": 0.7,
            "val_split": 0.15,
            "test_split": 0.15,
            "data_dir": "data/brain-tumor-mri",
            "classes": list(CLASSES),
            "letterbox": True,
            "horizontal_flip": True,
            "use_weighted_sampler": True,
        },
        "training": {
            "epochs": EPOCHS,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "min_delta": 0.001,
            "mixed_precision": True,
            "seed": SEED,
            "grad_clip": 1.0,
            "checkpoint_metric": "macro_f1",
        },
        "paths": {
            "output_dir": "models",
            "checkpoint": "models/best.pt",
            "metrics": "models/metrics.json",
            "confusion_matrix": "models/confusion_matrix.png",
            "history": "models/history.csv",
        },
    }


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load config.yaml (searched next to the project root, then CWD).

    Falls back to defaults when the file or PyYAML is missing.
    """
    cfg = default_config()
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(Path(__file__).resolve().parents[2] / "config.yaml")
    candidates.append(Path.cwd() / "config.yaml")
    for candidate in candidates:
        if candidate.is_file() and yaml is not None:
            with open(candidate, encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            return _deep_merge(cfg, loaded)
    return cfg


def get_model_path() -> Path:
    """Checkpoint path, honouring the MODEL_PATH env var."""
    return Path(os.environ.get("MODEL_PATH", "models/best.pt"))
