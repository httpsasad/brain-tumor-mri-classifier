"""Export a trained checkpoint to ONNX for portable inference.

Usage:
    python scripts/export_onnx.py [--checkpoint models/best.pt] [--out models/best.onnx]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from brain_tumor.predict import load_checkpoint_meta, load_predictor


def verify_onnx_parity(model: torch.nn.Module, onnx_path: Path, dummy: torch.Tensor) -> float:
    import onnxruntime as ort

    with torch.no_grad():
        pt_out = model(dummy).cpu().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {sess.get_inputs()[0].name: dummy.cpu().numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if not np.allclose(pt_out, ort_out, atol=2e-3, rtol=1e-3):
        raise RuntimeError(f"ONNX parity check failed (max_diff={max_diff:.6f})")
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX.")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--out", default="models/best.onnx")
    args = parser.parse_args()

    model, device, classes, trained = load_predictor(args.checkpoint)
    meta = load_checkpoint_meta(args.checkpoint)
    image_size = meta["image_size"]
    if not trained:
        print("WARNING: no trained checkpoint found — exporting untrained model.")
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # dynamo=False uses the classic exporter, which needs no onnxscript.
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14, dynamo=False,
    )
    max_diff = verify_onnx_parity(model, out, dummy)
    print(f"Exported {out} (model={meta['model_name']}, size={image_size}, "
          f"classes={classes}, max_diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
