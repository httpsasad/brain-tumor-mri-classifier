"""Model: transfer-learning backbones (EfficientNet / ConvNeXt / ResNet) + losses.

Supports ``efficientnet_b0`` (default), ``efficientnet_b2``, ``convnext_tiny``,
and ``resnet50``. Freezing the backbone trains only the classifier head first;
unfreeze it later for full fine-tuning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

_BACKBONE_SPECS = {
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "classifier",
    ),
    "efficientnet_b2": (
        models.efficientnet_b2,
        models.EfficientNet_B2_Weights.IMAGENET1K_V1,
        "classifier",
    ),
    "convnext_tiny": (
        models.convnext_tiny,
        models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        "classifier",
    ),
    "resnet50": (
        models.resnet50,
        models.ResNet50_Weights.IMAGENET1K_V2,
        "fc",
    ),
}


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017).

    Down-weights easy examples so hard / minority classes get more
    gradient. With gamma=0 it reduces to plain cross-entropy.
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0,
                 weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ce = nn.CrossEntropyLoss(
            weight=weight, label_smoothing=label_smoothing, reduction="none"
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, targets)
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def build_model(
    num_classes: int = 4,
    dropout: float = 0.3,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    model_name: str = "efficientnet_b0",
) -> nn.Module:
    """Build the classifier. ``pretrained=False`` by default so tests
    and smoke runs never need to download ImageNet weights."""
    if model_name not in _BACKBONE_SPECS:
        supported = ", ".join(_BACKBONE_SPECS)
        raise ValueError(f"Unsupported model: {model_name!r} (choose from {supported})")

    builder, default_weights, head_attr = _BACKBONE_SPECS[model_name]
    backbone = builder(weights=default_weights if pretrained else None)

    if model_name == "convnext_tiny":
        in_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif head_attr == "fc":
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )

    if freeze_backbone:
        for name, param in backbone.named_parameters():
            if not name.startswith(head_attr):
                param.requires_grad = False
    return backbone


def unfreeze_backbone(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


def get_last_conv_layer(model: nn.Module) -> nn.Module:
    """Last convolutional block — the Grad-CAM target across backbones."""
    if hasattr(model, "features"):
        return model.features[-1]
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    raise ValueError(f"Cannot locate last conv layer on {type(model).__name__}")


def build_loss(
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.1,
    class_weights: torch.Tensor | None = None,
) -> nn.Module:
    if use_focal_loss:
        return FocalLoss(gamma=focal_gamma, label_smoothing=label_smoothing,
                         weight=class_weights)
    return nn.CrossEntropyLoss(weight=class_weights,
                               label_smoothing=label_smoothing)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
