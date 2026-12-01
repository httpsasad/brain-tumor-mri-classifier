"""Generate a small deterministic synthetic 4-class MRI-like dataset.

Each class gets a distinct grayscale pattern so a model can actually
learn something from it (useful for smoke training and tests):
  glioma      — bright blob, upper-left
  meningioma  — bright blob, upper-right
  pituitary   — bright blob, centre-bottom
  notumor     — plain noisy background, no blob

Images are 224x224 grayscale saved as RGB JPEGs under data/synthetic/.
This is NOT real MRI data — it only exists so the pipeline can be
exercised end-to-end without the 7k-image Kaggle download.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]

# Blob centre (x, y) per class; notumor has none.
BLOB_CENTRE = {
    "glioma": (70, 70),
    "meningioma": (154, 70),
    "pituitary": (112, 160),
}


def make_image(cls: str, rng: np.random.Generator, size: int = 224) -> Image.Image:
    # Dark noisy background, like an MRI slice.
    arr = rng.normal(loc=28, scale=10, size=(size, size))
    # Soft skull-like ellipse ring.
    yy, xx = np.mgrid[0:size, 0:size]
    ring = ((xx - size / 2) / 95) ** 2 + ((yy - size / 2) / 100) ** 2
    arr += np.where((ring > 0.85) & (ring < 1.05), 45, 0)
    arr += np.where(ring <= 0.85, 18, 0)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    if cls in BLOB_CENTRE:
        draw = ImageDraw.Draw(img)
        cx, cy = BLOB_CENTRE[cls]
        r = int(rng.integers(18, 30))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 235, 235))
        draw.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2],
                     fill=(255, 255, 255))
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic MRI-like data.")
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    total = 0
    for cls in CLASSES:
        folder = out / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            make_image(cls, rng).save(folder / f"{cls}_{i:03d}.jpg", quality=90)
            total += 1
    print(f"Wrote {total} synthetic images ({args.per_class} per class) to {out}")


if __name__ == "__main__":
    main()
