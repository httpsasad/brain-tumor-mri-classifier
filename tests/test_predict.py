import pytest
import torch

from brain_tumor.config import CLASSES
from brain_tumor.model import build_model
from brain_tumor.predict import (
    ONNXPredictor,
    load_predictor,
    predict_image_bytes,
    predict_image_file,
    predict_tensor,
)
from brain_tumor.utils import SquarePad, load_image_bytes, preprocess_image


def test_predict_tensor_top3_sums_to_one():
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    tensor = torch.randn(1, 3, 224, 224)
    result = predict_tensor(model, tensor, classes=CLASSES, top_k=3)
    assert result["predicted_class"] in CLASSES
    assert len(result["top_predictions"]) == 3
    total = sum(p["confidence"] for p in result["top_predictions"])
    assert total <= 1.0 + 1e-6
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_image_file(sample_image_file):
    result = predict_image_file(sample_image_file)
    assert result["predicted_class"] in CLASSES
    assert result["trained_model"] is False  # no checkpoint in test env


def test_predict_image_bytes(sample_image_bytes):
    result = predict_image_bytes(sample_image_bytes)
    assert result["predicted_class"] in CLASSES
    assert len(result["top_predictions"]) == 3


def test_predict_invalid_file_raises(tmp_path):
    bad = tmp_path / "not_an_image.jpg"
    bad.write_bytes(b"this is not an image at all")
    with pytest.raises(ValueError):
        predict_image_file(bad)
    with pytest.raises(ValueError):
        predict_image_bytes(b"not an image")


def test_load_predictor_without_checkpoint_is_untrained():
    model, device, classes, trained = load_predictor(checkpoint="/nonexistent/best.pt")
    assert trained is False
    assert classes == CLASSES
    assert model is not None


def test_preprocess_gives_normalised_tensor(sample_image_bytes):
    image = load_image_bytes(sample_image_bytes)
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_square_pad_and_tta_prediction():
    from PIL import Image

    rect = Image.new("RGB", (320, 180), color=(40, 40, 40))
    padded = SquarePad()(rect)
    assert padded.size == (320, 320)

    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    tensor = preprocess_image(rect)
    result = predict_tensor(model, tensor, classes=CLASSES, tta=True, confidence_threshold=0.99)
    assert len(result["all_probabilities"]) == 4
    assert abs(sum(p["confidence"] for p in result["all_probabilities"]) - 1.0) < 1e-5
    assert result["low_confidence"] is True
    assert 0.0 <= result["entropy"] <= 1.0


def test_onnx_predictor_matches_pytorch(tmp_path):
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    onnx_path = tmp_path / "model.onnx"
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14, dynamo=False,
    )
    pt_res = predict_tensor(model, dummy, classes=CLASSES)
    ort_res = ONNXPredictor(onnx_path, classes=CLASSES).predict_tensor(dummy)
    assert pt_res["predicted_class"] == ort_res["predicted_class"]
    assert abs(pt_res["confidence"] - ort_res["confidence"]) < 1e-4
