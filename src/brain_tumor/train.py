"""Full training loop: AdamW, cosine LR, early stopping, mixed precision.

Usage:
    python -m brain_tumor.train --data-dir data/brain-tumor-mri --epochs 20
    python -m brain_tumor.train --data-dir data/synthetic --epochs 2 --batch-size 8
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .config import CLASSES, SUPPORTED_MODELS, load_config
from .dataset import get_loaders
from .model import build_loss, build_model, count_parameters, unfreeze_backbone
from .utils import get_device, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None,
                    grad_clip: float = 1.0):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        if scaler is not None:  # CUDA mixed precision
            with torch.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += loss.item() * len(targets)
        correct += int((logits.argmax(1) == targets).sum())
        total += len(targets)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        total_loss += criterion(logits, targets).item() * len(targets)
        preds = logits.argmax(1)
        correct += int((preds == targets).sum())
        total += len(targets)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "macro_f1": macro_f1,
        "preds": all_preds,
        "targets": all_targets,
    }


def train(config: dict | None = None, **overrides) -> dict:
    """Run training from a config dict; overrides win. Returns metrics dict."""
    cfg = load_config() if config is None else config
    for section, values in overrides.items():
        if isinstance(values, dict):
            cfg.setdefault(section, {}).update(values)
    model_cfg, data_cfg, train_cfg, paths_cfg = (
        cfg["model"], cfg["data"], cfg["training"], cfg["paths"])
    set_seed(train_cfg["seed"])
    device = get_device()
    print(f"Device: {device}")

    use_weighted_sampler = data_cfg.get("use_weighted_sampler", True)
    train_loader, val_loader, test_loader, classes, class_weights = get_loaders(
        data_dir=data_cfg["data_dir"],
        image_size=data_cfg["image_size"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        train_split=data_cfg["train_split"],
        val_split=data_cfg["val_split"],
        test_split=data_cfg["test_split"],
        seed=train_cfg["seed"],
        use_weighted_sampler=use_weighted_sampler,
        letterbox=data_cfg.get("letterbox", True),
        horizontal_flip=data_cfg.get("horizontal_flip", True),
    )
    print(f"Classes: {classes} | train={len(train_loader.dataset)} "
          f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    model = build_model(
        num_classes=model_cfg["num_classes"], dropout=model_cfg["dropout"],
        pretrained=model_cfg["pretrained"],
        freeze_backbone=model_cfg["freeze_backbone"],
        model_name=model_cfg["name"])
    print(f"Parameters: {count_parameters(model)}")
    model.to(device)

    # WeightedRandomSampler already balances class frequency per epoch; only
    # apply inverse-frequency loss weights when uniform sampling is used.
    loss_weights = None if use_weighted_sampler else class_weights.to(device)
    criterion = build_loss(
        use_focal_loss=model_cfg["use_focal_loss"],
        focal_gamma=model_cfg["focal_gamma"],
        label_smoothing=model_cfg["label_smoothing"],
        class_weights=loss_weights,
    )
    total_epochs = train_cfg["epochs"]
    unfreeze_epoch = (
        max(1, total_epochs // 4) + 1
        if model_cfg["freeze_backbone"] and total_epochs > 1
        else None
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"],
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=(unfreeze_epoch - 1 if unfreeze_epoch else max(total_epochs, 1))
        )
        if train_cfg["scheduler"] == "cosine" else None
    )
    use_amp = bool(train_cfg["mixed_precision"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    out_dir = Path(paths_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(paths_cfg["checkpoint"])
    checkpoint_metric = train_cfg.get("checkpoint_metric", "macro_f1")
    history, best_score, best_val_acc = [], -1.0, 0.0
    bad_epochs = 0

    for epoch in range(1, total_epochs + 1):
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            unfreeze_backbone(model)
            fine_tune_lr = train_cfg["lr"] * 0.1
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=fine_tune_lr,
                weight_decay=train_cfg["weight_decay"],
            )
            scheduler = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(total_epochs - epoch + 1, 1)
                )
                if train_cfg["scheduler"] == "cosine" else None
            )
            print(f"Unfroze backbone at epoch {epoch} (lr={fine_tune_lr:.2e})")

        start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            train_cfg["grad_clip"])
        val = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        row = {"epoch": epoch, "train_loss": round(train_loss, 4),
               "train_acc": round(train_acc, 4), "val_loss": round(val["loss"], 4),
               "val_acc": round(val["accuracy"], 4),
               "val_macro_f1": round(val["macro_f1"], 4),
               "lr": optimizer.param_groups[0]["lr"],
               "seconds": round(time.time() - start, 1)}
        history.append(row)
        print(f"Epoch {epoch}/{total_epochs} — "
              f"loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val_loss {val['loss']:.4f} val_acc {val['accuracy']:.4f} "
              f"val_f1 {val['macro_f1']:.4f}")

        score = val["macro_f1"] if checkpoint_metric == "macro_f1" else val["accuracy"]
        if score > best_score + train_cfg["min_delta"]:
            best_score = score
            best_val_acc = val["accuracy"]
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "config": cfg, "val_accuracy": best_val_acc,
                        "val_macro_f1": val["macro_f1"],
                        "epoch": epoch}, checkpoint)
            print(f"  -> saved best checkpoint ({checkpoint_metric}={best_score:.4f}) to {checkpoint}")
        else:
            bad_epochs += 1
            if bad_epochs >= train_cfg["early_stopping_patience"]:
                print(f"Early stopping after {epoch} epochs "
                      f"(no improvement for {bad_epochs})")
                break

    # Final test evaluation with the best checkpoint.
    from .evaluate import evaluate_checkpoint  # local import: avoids cycles
    test_metrics = evaluate_checkpoint(checkpoint, test_loader, device, classes)
    metrics = {
        "best_val_accuracy": best_val_acc,
        "best_val_macro_f1": round(best_score, 4) if checkpoint_metric == "macro_f1" else None,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_roc_auc_ovr": test_metrics["roc_auc_ovr"],
        "per_class": test_metrics["per_class"],
        "classification_report": test_metrics["classification_report"],
        "history": history,
        "classes": classes,
    }
    with open(paths_cfg["metrics"], "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    if history:
        with open(paths_cfg["history"], "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Metrics written to {paths_cfg['metrics']}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the brain tumor classifier.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--no-flip", action="store_true",
                        help="Disable random horizontal flip augmentation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data"]["data_dir"] = args.data_dir
    if args.model:
        cfg["model"]["name"] = args.model
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.output_dir:
        cfg["paths"]["output_dir"] = args.output_dir
        for key in ("checkpoint", "metrics", "confusion_matrix", "history"):
            cfg["paths"][key] = str(Path(args.output_dir) / Path(cfg["paths"][key]).name)
    if args.pretrained:
        cfg["model"]["pretrained"] = True
    if args.freeze_backbone:
        cfg["model"]["freeze_backbone"] = True
    if args.focal_loss:
        cfg["model"]["use_focal_loss"] = True
    if args.no_flip:
        cfg["data"]["horizontal_flip"] = False
    train(cfg)


if __name__ == "__main__":
    main()
