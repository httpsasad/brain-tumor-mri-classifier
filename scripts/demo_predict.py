"""Demo: predict + Grad-CAM on one image, save the overlay next to it.

Usage:
    python scripts/demo_predict.py path/to/mri.jpg [--checkpoint models/best.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_tumor.explain import explain_file
from brain_tumor.predict import load_predictor, predict_image_file
from brain_tumor.utils import load_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo prediction + Grad-CAM.")
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default=None, help="Grad-CAM overlay output path")
    args = parser.parse_args()

    result = predict_image_file(args.image, args.checkpoint)
    print(json.dumps(result, indent=2))
    model, device, classes, trained = load_predictor(args.checkpoint)
    explained = explain_file(args.image, model, device, classes=classes)
    out = Path(args.out) if args.out else Path(args.image).with_suffix("").with_name(
        Path(args.image).stem + "_gradcam.png")
    explained["overlay"].save(out)
    print(f"Grad-CAM overlay saved to {out} (class: {explained['predicted_class']})")
    if not trained:
        print("NOTE: no trained checkpoint — results are from an untrained model.")


if __name__ == "__main__":
    main()
