"""Inference: load a checkpoint and classify one image (file or bytes)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .config import (
    CLASSES,
    CLASS_LABELS,
    IMAGE_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_NAME,
    get_model_path,
)
from .model import build_model
from .utils import get_device, load_image, load_image_bytes, preprocess_image


def load_checkpoint_meta(checkpoint: str | Path | None = None) -> dict:
    """Read lightweight metadata (image_size, letterbox, model_name, threshold)."""
    path = Path(checkpoint) if checkpoint else get_model_path()
    meta = {
        "image_size": IMAGE_SIZE,
        "letterbox": True,
        "confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "model_name": MODEL_NAME,
        "classes": list(CLASSES),
    }
    if not path.is_file():
        return meta
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        cfg = state.get("config") or {}
        model_cfg = cfg.get("model", {})
        data_cfg = cfg.get("data", {})
        meta["classes"] = list(state.get("classes", CLASSES))
        meta["image_size"] = int(data_cfg.get("image_size", IMAGE_SIZE))
        meta["letterbox"] = bool(data_cfg.get("letterbox", True))
        meta["confidence_threshold"] = float(
            model_cfg.get("confidence_threshold", LOW_CONFIDENCE_THRESHOLD)
        )
        meta["model_name"] = str(model_cfg.get("name", MODEL_NAME))
    return meta


def load_predictor(checkpoint: str | Path | None = None, device=None):
    """Return (model, device, classes, trained_flag).

    If no checkpoint exists, a randomly-initialised model is returned
    and ``trained`` is False — the caller must say so, never pretend
    the prediction came from a trained model.
    """
    device = device or get_device()
    path = Path(checkpoint) if checkpoint else get_model_path()
    trained = False
    if path.is_file():
        state = torch.load(path, map_location=device, weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            classes = state.get("classes", CLASSES)
            model_cfg = (state.get("config") or {}).get("model", {})
            state_dict = state["state_dict"]
        else:
            classes = CLASSES
            model_cfg = {}
            state_dict = state
        model = build_model(
            num_classes=len(classes),
            dropout=model_cfg.get("dropout", 0.3),
            pretrained=False,
            model_name=model_cfg.get("name", MODEL_NAME),
        )
        model.load_state_dict(state_dict)
        trained = True
    else:
        classes = CLASSES
        model = build_model(num_classes=len(classes), pretrained=False)
    model.to(device).eval()
    return model, device, list(classes), trained


def format_logits(
    logits: torch.Tensor,
    classes=None,
    top_k: int = 3,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    is_probs: bool = False,
) -> dict:
    """Convert (1, C) logits or probabilities into prediction + uncertainty dict."""
    classes = classes or CLASSES
    probs = logits[0] if is_probs else torch.softmax(logits, dim=1)[0]
    sorted_probs, sorted_idx = torch.topk(probs, k=len(classes))
    all_probs = [
        {"class": classes[i], "label": CLASS_LABELS.get(classes[i], classes[i]),
         "confidence": float(p)}
        for p, i in zip(sorted_probs.tolist(), sorted_idx.tolist())
    ]
    top = all_probs[:min(top_k, len(all_probs))]
    best = top[0]
    p_clamped = probs.clamp_min(1e-12)
    raw_entropy = float(-(p_clamped * torch.log(p_clamped)).sum().item())
    norm_entropy = raw_entropy / math.log(max(len(classes), 2))
    return {
        "predicted_class": best["class"],
        "label": best["label"],
        "confidence": best["confidence"],
        "low_confidence": bool(best["confidence"] < confidence_threshold),
        "entropy": round(norm_entropy, 4),
        "top_predictions": top,
        "all_probabilities": all_probs,
    }


def predict_tensor(
    model,
    tensor: torch.Tensor,
    device=None,
    classes=None,
    top_k: int = 3,
    tta: bool = False,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> dict:
    device = device or get_device()
    x = tensor.to(device)
    with torch.no_grad():
        if tta:
            batch = torch.cat([x, torch.flip(x, dims=[3])], dim=0)
            probs = torch.softmax(model(batch), dim=1).mean(dim=0, keepdim=True)
            return format_logits(
                probs, classes=classes, top_k=top_k,
                confidence_threshold=confidence_threshold, is_probs=True,
            )
        logits = model(x)
    return format_logits(
        logits, classes=classes, top_k=top_k,
        confidence_threshold=confidence_threshold,
    )


class ONNXPredictor:
    """Lightweight ONNX Runtime wrapper matching :func:`predict_tensor` output."""

    def __init__(self, onnx_path: str | Path, classes=None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.classes = list(classes or CLASSES)

    def predict_tensor(
        self,
        tensor: torch.Tensor,
        top_k: int = 3,
        tta: bool = False,
        confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    ) -> dict:
        x = tensor.detach().cpu()
        if tta:
            batch = torch.cat([x, torch.flip(x, dims=[3])], dim=0).numpy()
            logits = torch.from_numpy(self.session.run(None, {self.input_name: batch})[0])
            probs = torch.softmax(logits, dim=1).mean(dim=0, keepdim=True)
            return format_logits(
                probs, classes=self.classes, top_k=top_k,
                confidence_threshold=confidence_threshold, is_probs=True,
            )
        logits = torch.from_numpy(
            self.session.run(None, {self.input_name: x.numpy()})[0]
        )
        return format_logits(
            logits, classes=self.classes, top_k=top_k,
            confidence_threshold=confidence_threshold,
        )


def predict_image_file(
    path: str | Path, checkpoint: str | Path | None = None, tta: bool = False
) -> dict:
    model, device, classes, trained = load_predictor(checkpoint)
    meta = load_checkpoint_meta(checkpoint)
    image = load_image(path)
    tensor = preprocess_image(
        image, image_size=meta["image_size"], letterbox=meta["letterbox"]
    )
    result = predict_tensor(
        model, tensor, device, classes,
        tta=tta, confidence_threshold=meta["confidence_threshold"],
    )
    result["trained_model"] = trained
    return result


def predict_image_bytes(
    data: bytes, checkpoint: str | Path | None = None, tta: bool = False
) -> dict:
    model, device, classes, trained = load_predictor(checkpoint)
    meta = load_checkpoint_meta(checkpoint)
    image = load_image_bytes(data)
    tensor = preprocess_image(
        image, image_size=meta["image_size"], letterbox=meta["letterbox"]
    )
    result = predict_tensor(
        model, tensor, device, classes,
        tta=tta, confidence_threshold=meta["confidence_threshold"],
    )
    result["trained_model"] = trained
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one brain MRI image.")
    parser.add_argument("image", help="Path to an MRI image (jpg/png)")
    parser.add_argument("--checkpoint", default=None, help="Path to best.pt")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    result = predict_image_file(args.image, args.checkpoint)
    print(json.dumps(result, indent=2))
    if not result["trained_model"]:
        print("\nNOTE: no trained checkpoint found — prediction is from an "
              "untrained model. Train first: python -m brain_tumor.train")


if __name__ == "__main__":
    main()
