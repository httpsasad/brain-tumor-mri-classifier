import pytest
import torch

from brain_tumor.model import (
    FocalLoss,
    build_loss,
    build_model,
    count_parameters,
    get_last_conv_layer,
    unfreeze_backbone,
)


def test_build_model_forward_shape():
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)


def test_classifier_head_has_dropout_and_linear():
    model = build_model(num_classes=4, dropout=0.3, pretrained=False)
    head = model.classifier
    assert head[0].p == 0.3
    assert head[1].out_features == 4
    assert head[1].in_features == 1280


def test_freeze_backbone_leaves_only_head_trainable():
    model = build_model(num_classes=4, pretrained=False, freeze_backbone=True)
    params = count_parameters(model)
    assert params["trainable"] < params["total"]
    assert params["trainable"] > 0
    unfreeze_backbone(model)
    assert count_parameters(model)["trainable"] == count_parameters(model)["total"]


def test_last_conv_layer_is_conv():
    model = build_model(num_classes=4, pretrained=False)
    layer = get_last_conv_layer(model)
    # features[-1] is a Conv2dNormActivation block wrapping a 1x1 Conv2d.
    assert isinstance(layer, torch.nn.Module)
    assert isinstance(layer[0], torch.nn.Conv2d)
    assert layer[0].out_channels == 1280


def test_focal_loss_matches_cross_entropy_at_gamma_zero():
    logits = torch.randn(4, 4)
    targets = torch.tensor([0, 1, 2, 3])
    focal = FocalLoss(gamma=0.0)
    ce = torch.nn.CrossEntropyLoss()
    assert torch.allclose(focal(logits, targets), ce(logits, targets), atol=1e-6)


def test_build_loss_returns_focal_or_ce():
    assert isinstance(build_loss(use_focal_loss=True), FocalLoss)
    assert isinstance(build_loss(use_focal_loss=False), torch.nn.CrossEntropyLoss)


@pytest.mark.parametrize("model_name", ["efficientnet_b0", "efficientnet_b2", "convnext_tiny", "resnet50"])
def test_supported_backbones_forward_freeze_and_gradcam_layer(model_name):
    model = build_model(num_classes=4, pretrained=False, freeze_backbone=True, model_name=model_name)
    params = count_parameters(model)
    assert 0 < params["trainable"] < params["total"]
    unfreeze_backbone(model)
    assert count_parameters(model)["trainable"] == params["total"]
    layer = get_last_conv_layer(model)
    assert isinstance(layer, torch.nn.Module)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 4)
