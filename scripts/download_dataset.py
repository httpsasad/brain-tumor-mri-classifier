"""Download the Brain Tumor MRI Dataset from Kaggle.

Dataset: masoudnickparvar/brain-tumor-mri-dataset (7,023 images)
    https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Setup:  pip install kaggle
        Kaggle -> Account -> Create New API Token -> ~/.kaggle/kaggle.json
Usage:   python scripts/download_dataset.py [--out data]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "masoudnickparvar/brain-tumor-mri-dataset"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the brain tumor MRI dataset.")
    parser.add_argument("--out", default="data", help="Output directory")
    parser.add_argument("--dataset", default=DATASET)
    args = parser.parse_args()

    if shutil.which("kaggle") is None:
        print("The `kaggle` CLI is not installed. Run: pip install kaggle", file=sys.stderr)
        print("Then put your API token at ~/.kaggle/kaggle.json "
              "(Kaggle -> Account -> Create New API Token).", file=sys.stderr)
        raise SystemExit(1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", args.dataset,
           "-p", str(out), "--unzip"]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\nDone. Expected layout:\n  {out}/Training/glioma|meningioma|pituitary|notumor/\n"
          f"  {out}/Testing/glioma|meningioma|pituitary|notumor/\n"
          "Train with: python -m brain_tumor.train --data-dir data "
          "(the loader finds Training/ automatically).")


if __name__ == "__main__":
    main()
