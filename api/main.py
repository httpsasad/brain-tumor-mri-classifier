"""FastAPI service: /predict, /predict-explain, /health, /classes + web UI.

The model loads lazily on first use. If no trained checkpoint exists,
an untrained model is used for smoke-testing and every response says
``trained_model: false`` — the API never pretends to diagnose.
Run from the project root:  uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# Allow running as `uvicorn api.main:app` from the project root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from brain_tumor.config import (  # noqa: E402
    CLASSES,
    CLASS_DESCRIPTIONS,
    CLASS_LABELS,
    IMAGE_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_NAME,
    get_model_path,
)
from brain_tumor.explain import explain_image, overlay_to_base64_png  # noqa: E402
from brain_tumor.predict import (  # noqa: E402
    ONNXPredictor,
    load_checkpoint_meta,
    load_predictor,
    predict_tensor,
)
from brain_tumor.utils import load_image_bytes, preprocess_image  # noqa: E402

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_SYNTHETIC_DIR = ROOT / "data" / "synthetic"

app = FastAPI(
    title="Brain Tumor MRI Classifier",
    description="Transfer-learning classifier for brain MRI (glioma / meningioma / "
                "pituitary / no tumor) with Grad-CAM & Grad-CAM++ explanations. "
                "Research and education only — not a medical device.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_DEFAULT_META = {
    "image_size": IMAGE_SIZE,
    "letterbox": True,
    "confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
    "model_name": MODEL_NAME,
}
_state: dict = {
    "model": None,
    "onnx": None,
    "device": None,
    "classes": CLASSES,
    "trained": False,
    "meta": dict(_DEFAULT_META),
    "checkpoint_path": None,
    "checkpoint_mtime": None,
}
_model_lock = threading.Lock()
_gradcam_lock = threading.Lock()


def _resolve_onnx_path(ckpt_path: Path) -> Path | None:
    if os.environ.get("USE_ONNX", "").lower() not in ("1", "true", "yes"):
        return None
    env_onnx = os.environ.get("ONNX_PATH")
    candidate = Path(env_onnx) if env_onnx else ckpt_path.with_suffix(".onnx")
    return candidate if candidate.is_file() else None


def get_model():
    ckpt_path = get_model_path()
    mtime = ckpt_path.stat().st_mtime if ckpt_path.is_file() else None
    needs_reload = (
        _state["model"] is None
        or _state["checkpoint_path"] != str(ckpt_path)
        or _state["checkpoint_mtime"] != mtime
    )
    if needs_reload:
        with _model_lock:
            ckpt_path = get_model_path()
            mtime = ckpt_path.stat().st_mtime if ckpt_path.is_file() else None
            if (
                _state["model"] is None
                or _state["checkpoint_path"] != str(ckpt_path)
                or _state["checkpoint_mtime"] != mtime
            ):
                model, device, classes, trained = load_predictor(ckpt_path)
                meta = load_checkpoint_meta(ckpt_path)
                onnx_path = _resolve_onnx_path(ckpt_path)
                onnx_pred = ONNXPredictor(onnx_path, classes=classes) if onnx_path else None
                _state.update(
                    model=model,
                    onnx=onnx_pred,
                    device=device,
                    classes=classes,
                    trained=trained,
                    meta=meta,
                    checkpoint_path=str(ckpt_path),
                    checkpoint_mtime=mtime,
                )
                print(
                    f"Model loaded (trained={trained}, arch={meta['model_name']}, "
                    f"onnx={onnx_pred is not None}, checkpoint={ckpt_path})"
                )
    return (
        _state["model"],
        _state["device"],
        _state["classes"],
        _state["trained"],
        _state["meta"],
        _state["onnx"],
    )


async def _read_upload(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 10 MB)")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    return b"".join(chunks)


@app.get("/health")
def health():
    model_path = get_model_path()
    checkpoint_exists = model_path.is_file()
    if _state["model"] is not None and _state["checkpoint_path"] == str(model_path):
        trained = _state["trained"]
    else:
        trained = checkpoint_exists
    return {
        "status": "ok",
        "model_loaded": _state["model"] is not None,
        "trained_model": trained,
        "checkpoint_exists": checkpoint_exists,
        "checkpoint": str(model_path),
        "model_name": _state["meta"]["model_name"],
        "onnx_active": _state["onnx"] is not None,
        "samples_available": _SYNTHETIC_DIR.is_dir(),
        "classes": CLASSES,
    }


@app.get("/classes")
def classes():
    return {
        "classes": [
            {"id": c, "label": CLASS_LABELS[c], "description": CLASS_DESCRIPTIONS[c]}
            for c in CLASSES
        ]
    }


@app.get("/samples")
def list_samples():
    """Return one synthetic sample path per class when data/synthetic exists."""
    samples = []
    if _SYNTHETIC_DIR.is_dir():
        for cls in CLASSES:
            folder = _SYNTHETIC_DIR / cls
            if not folder.is_dir():
                continue
            files = sorted(folder.glob("*.jpg"))
            if files:
                samples.append({
                    "class": cls,
                    "label": CLASS_LABELS[cls],
                    "filename": files[0].name,
                    "url": f"/samples/{cls}/{files[0].name}",
                })
    return {"samples": samples}


@app.get("/samples/{cls}/{filename}")
def get_sample(cls: str, filename: str):
    if cls not in CLASSES or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = _SYNTHETIC_DIR / cls / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(path, media_type="image/jpeg")


def _run_predict(image, model, device, classes, meta, onnx_pred, tta: bool):
    t0 = time.perf_counter()
    tensor = preprocess_image(
        image, image_size=meta["image_size"], letterbox=meta["letterbox"]
    )
    if onnx_pred is not None:
        result = onnx_pred.predict_tensor(
            tensor, tta=tta, confidence_threshold=meta["confidence_threshold"]
        )
    else:
        result = predict_tensor(
            model, tensor, device, classes,
            tta=tta, confidence_threshold=meta["confidence_threshold"],
        )
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    result["model_name"] = meta["model_name"]
    result["tta"] = tta
    return result


def _run_explain(image, model, device, classes, meta, method: str, target_class: str | None):
    t0 = time.perf_counter()
    with _gradcam_lock:
        result = explain_image(
            model,
            image,
            device,
            classes=classes,
            method=method,
            target_class=target_class,
            image_size=meta["image_size"],
            letterbox=meta["letterbox"],
            confidence_threshold=meta["confidence_threshold"],
        )
    overlay_b64 = overlay_to_base64_png(result["overlay"])
    heatmap_b64 = overlay_to_base64_png(result["heatmap_rgba"])
    elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
    return result, overlay_b64, heatmap_b64, elapsed


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    tta: bool = Query(default=False, description="Enable horizontal-flip test-time augmentation"),
):
    data = await _read_upload(file)
    try:
        image = load_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    model, device, classes, trained, meta, onnx_pred = await anyio.to_thread.run_sync(get_model)
    result = await anyio.to_thread.run_sync(
        _run_predict, image, model, device, classes, meta, onnx_pred, tta
    )
    result["trained_model"] = trained
    if not trained:
        result["warning"] = ("No trained checkpoint found — prediction is from an "
                             "untrained model. Train on the real dataset first.")
    elif result.get("low_confidence"):
        result["warning"] = (
            "Low-confidence prediction — verify the scan quality or confirm this is a brain MRI slice."
        )
    return JSONResponse(result)


@app.post("/predict-explain")
async def predict_explain(
    file: UploadFile = File(...),
    method: str = Query(default="gradcam", description="gradcam or gradcam++"),
    target_class: str | None = Query(default=None, description="Optional class to explain"),
):
    """Prediction + Grad-CAM / Grad-CAM++ heatmap overlay as base64 PNGs."""
    if method not in ("gradcam", "gradcam++"):
        raise HTTPException(status_code=400, detail="method must be 'gradcam' or 'gradcam++'")
    data = await _read_upload(file)
    try:
        image = load_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    model, device, classes, trained, meta, _ = await anyio.to_thread.run_sync(get_model)
    if target_class is not None and target_class not in classes:
        raise HTTPException(status_code=400, detail=f"Unknown target_class: {target_class}")
    result, overlay_b64, heatmap_b64, elapsed = await anyio.to_thread.run_sync(
        _run_explain, image, model, device, classes, meta, method, target_class
    )
    warning = None
    if not trained:
        warning = "No trained checkpoint found — Grad-CAM is from an untrained model."
    elif result["low_confidence"]:
        warning = "Low-confidence prediction — verify the scan quality or confirm this is a brain MRI slice."
    return JSONResponse({
        "predicted_class": result["predicted_class"],
        "label": result["label"],
        "confidence": result["confidence"],
        "low_confidence": result["low_confidence"],
        "entropy": result["entropy"],
        "top_predictions": result["top_predictions"],
        "all_probabilities": result["all_probabilities"],
        "gradcam_class": result["gradcam_class"],
        "method": result["method"],
        "model_name": meta["model_name"],
        "inference_ms": elapsed,
        "gradcam_png_base64": overlay_b64,
        "heatmap_png_base64": heatmap_b64,
        "trained_model": trained,
        "warning": warning,
    })


@app.get("/")
def index():
    ui = ROOT / "web" / "index.html"
    if ui.is_file():
        return FileResponse(ui, media_type="text/html")
    return {"message": "Brain Tumor MRI Classifier API — see /docs", "ui": "missing"}


@app.get("/app.js")
def app_js():
    return FileResponse(ROOT / "web" / "app.js", media_type="application/javascript")


@app.get("/styles.css")
def styles_css():
    return FileResponse(ROOT / "web" / "styles.css", media_type="text/css")
