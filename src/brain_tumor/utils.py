"""Shared helpers: seeding, device selection, image preprocessing."""
from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


class SquarePad:
    """Pad an image to a square so resizing preserves tumor aspect ratio."""

    def __init__(self, fill: int = 0):
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        if w == h:
            return image
        side = max(w, h)
        pad_w = side - w
        pad_h = side - h
        padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
        return ImageOps.expand(image, border=padding, fill=self.fill)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(
    image_size: int = IMAGE_SIZE,
    augment: bool = False,
    letterbox: bool = True,
    horizontal_flip: bool = True,
):
    """Preprocessing pipelines.

    MRI scans are grayscale, but pretrained CNN/ConvNeXt backbones expect
    3-channel input, so images are converted to RGB first, optionally
    square-padded (letterbox), and normalised with ImageNet statistics.
    """
    steps: list = []
    if letterbox:
        steps.append(SquarePad(fill=0))
    steps.append(transforms.Resize((image_size, image_size)))
    if augment:
        if horizontal_flip:
            steps.append(transforms.RandomHorizontalFlip(p=0.5))
        steps.extend([
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        ])
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(steps)


def load_image(path: str | Path) -> Image.Image:
    """Open an image file as RGB; raises ValueError on bad input."""
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - re-raised as a clean error
        raise ValueError(f"Could not read image file: {path}") from exc


def load_image_bytes(data: bytes) -> Image.Image:
    """Open image bytes (e.g. an upload) as RGB; ValueError on bad input."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Uploaded file is not a valid image") from exc


def preprocess_image(
    image: Image.Image, image_size: int = IMAGE_SIZE, letterbox: bool = True
) -> torch.Tensor:
    """PIL image -> normalised (1, 3, H, W) tensor ready for the model."""
    transform = build_transforms(
        image_size=image_size, augment=False, letterbox=letterbox
    )
    return transform(image).unsqueeze(0)


def preprocess_bytes(
    data: bytes, image_size: int = IMAGE_SIZE, letterbox: bool = True
) -> torch.Tensor:
    return preprocess_image(
        load_image_bytes(data), image_size=image_size, letterbox=letterbox
    )


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """De-normalise a (3, H, W) tensor back to a displayable PIL image."""
    arr = tensor.detach().cpu().float().numpy()
    mean = np.array(IMAGENET_MEAN)[:, None, None]
    std = np.array(IMAGENET_STD)[:, None, None]
    arr = np.clip((arr * std + mean) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))
