import base64

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["classes"] == ["glioma", "meningioma", "pituitary", "notumor"]


def test_classes():
    res = client.get("/classes")
    assert res.status_code == 200
    assert len(res.json()["classes"]) == 4
    assert res.json()["classes"][0]["id"] == "glioma"


def test_root_serves_web_ui():
    res = client.get("/")
    assert res.status_code == 200
    assert "Brain Tumor MRI Classifier" in res.text


def test_predict_with_synthetic_image(sample_image_bytes):
    res = client.post("/predict", files={"file": ("mri.jpg", sample_image_bytes, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_class"] in ["glioma", "meningioma", "pituitary", "notumor"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["top_predictions"]) == 3
    assert data["trained_model"] is False


def test_predict_explain_returns_gradcam_png(sample_image_bytes):
    res = client.post("/predict-explain",
                      files={"file": ("mri.jpg", sample_image_bytes, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_class"] in ["glioma", "meningioma", "pituitary", "notumor"]
    raw = base64.b64decode(data["gradcam_png_base64"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_predict_invalid_file_returns_400():
    res = client.post("/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    assert res.status_code == 400


def test_predict_empty_file_returns_400():
    res = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert res.status_code == 400


def test_health_detects_existing_checkpoint(monkeypatch, tmp_path):
    import api.main as api_main

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"placeholder")
    monkeypatch.setenv("MODEL_PATH", str(ckpt))
    monkeypatch.setitem(api_main._state, "model", None)
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["checkpoint_exists"] is True
    assert data["trained_model"] is True


def test_predict_oversized_file_returns_413(monkeypatch):
    import api.main as api_main

    monkeypatch.setattr(api_main, "MAX_UPLOAD_BYTES", 16)
    res = client.post("/predict", files={"file": ("big.jpg", b"x" * 32, "image/jpeg")})
    assert res.status_code == 413


def test_predict_tta_and_explain_gradcam_plus_plus(sample_image_bytes):
    res_p = client.post(
        "/predict?tta=true",
        files={"file": ("mri.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert res_p.status_code == 200
    pdata = res_p.json()
    assert pdata["tta"] is True
    assert len(pdata["all_probabilities"]) == 4
    assert "entropy" in pdata and "inference_ms" in pdata

    res_e = client.post(
        "/predict-explain?method=gradcam%2B%2B&target_class=glioma",
        files={"file": ("mri.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert res_e.status_code == 200
    edata = res_e.json()
    assert edata["method"] == "gradcam++"
    assert edata["gradcam_class"] == "glioma"
    assert base64.b64decode(edata["heatmap_png_base64"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_predict_explain_invalid_method_returns_400(sample_image_bytes):
    res = client.post(
        "/predict-explain?method=badmethod",
        files={"file": ("mri.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert res.status_code == 400


def test_samples_endpoint_returns_list():
    res = client.get("/samples")
    assert res.status_code == 200
    assert isinstance(res.json()["samples"], list)
