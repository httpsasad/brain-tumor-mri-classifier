"""Evaluation: accuracy, per-class precision/recall/F1, confusion matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

from .config import CLASSES, get_model_path
from .dataset import get_loaders
from .model import build_model
from .utils import get_device


@torch.no_grad()
def evaluate_model(model, loader, device) -> dict:
    model.eval()
    preds, targets, probs = [], [], []
    for images, labels in loader:
        logits = model(images.to(device))
        batch_probs = torch.softmax(logits, dim=1)
        preds.extend(logits.argmax(1).cpu().tolist())
        probs.extend(batch_probs.cpu().tolist())
        targets.extend(labels.tolist())
    return compute_metrics(targets, preds, probs=probs)


def compute_metrics(targets, preds, classes=None, probs=None) -> dict:
    classes = classes or CLASSES
    labels = list(range(len(classes)))
    cm = confusion_matrix(targets, preds, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    report = classification_report(targets, preds, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    per_class = {
        cls: {"precision": round(report[cls]["precision"], 4),
              "recall": round(report[cls]["recall"], 4),
              "f1": round(report[cls]["f1-score"], 4),
              "support": int(report[cls]["support"])}
        for cls in classes
    }
    macro_f1 = round(float(f1_score(targets, preds, labels=labels, average="macro", zero_division=0)), 4)
    weighted_f1 = round(float(f1_score(targets, preds, labels=labels, average="weighted", zero_division=0)), 4)

    roc_auc_ovr = None
    if probs is not None and len(set(targets)) == len(classes):
        try:
            roc_auc_ovr = round(
                float(roc_auc_score(targets, np.asarray(probs), multi_class="ovr", average="macro", labels=labels)),
                4,
            )
        except ValueError:
            roc_auc_ovr = None

    return {
        "accuracy": round(float(np.mean(np.array(targets) == np.array(preds))), 4),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc_ovr": roc_auc_ovr,
        "per_class": per_class,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "normalized_confusion_matrix": np.round(cm_norm, 4).tolist(),
    }


def plot_confusion_matrix(cm, classes, out_path: str | Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Brain Tumor MRI Classifier")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(checkpoint, loader=None, device=None, classes=None,
                        data_dir=None, batch_size: int = 32) -> dict:
    """Evaluate a saved checkpoint; builds a test loader if none given."""
    device = device or get_device()
    classes = classes or CLASSES
    path = Path(checkpoint)
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        classes = state.get("classes", classes)
        cfg = state.get("config") or {}
        model_cfg = cfg.get("model", {})
        data_cfg = cfg.get("data", {})
        state_dict = state["state_dict"]
    else:
        model_cfg, data_cfg = {}, {}
        state_dict = state
    model = build_model(
        num_classes=len(classes),
        dropout=model_cfg.get("dropout", 0.3),
        pretrained=False,
        model_name=model_cfg.get("name", "efficientnet_b0"),
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()
    if loader is None:
        if data_dir is None:
            raise ValueError("Provide loader or data_dir")
        _, _, loader, _, _ = get_loaders(
            data_dir,
            image_size=data_cfg.get("image_size", 224),
            batch_size=batch_size,
            letterbox=data_cfg.get("letterbox", True),
        )
    metrics = evaluate_model(model, loader, device)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--plot", default="models/confusion_matrix.png")
    args = parser.parse_args()
    checkpoint = args.checkpoint or str(get_model_path())
    _, _, loader, classes, _ = get_loaders(args.data_dir, batch_size=args.batch_size)
    metrics = evaluate_checkpoint(checkpoint, loader, classes=classes)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    for cls, m in metrics["per_class"].items():
        print(f"  {cls:12s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} (n={m['support']})")
    if args.plot:
        plot_confusion_matrix(np.array(metrics["confusion_matrix"]), classes, args.plot)
        print(f"Confusion matrix saved to {args.plot}")


if __name__ == "__main__":
    main()
