# 🧠 Brain Tumor MRI Classifier — with Explainable AI (Grad-CAM)

Classify a brain MRI slice into **glioma / meningioma / pituitary / no tumor**
with an **EfficientNet-B0** transfer-learning model, and see *where* the
model looked via a **Grad-CAM** heatmap overlay.

Upload an MRI in the web UI and get:
- the predicted class + confidence,
- the top-3 predictions,
- a Grad-CAM heatmap showing which region drove the decision.

## Architecture

```
MRI image (224×224, RGB)
        │
        ▼
┌──────────────────────────────┐
│  EfficientNet-B0 backbone    │  (torchvision, ImageNet-pretrained
│  features[-1]  ──► Grad-CAM  │   optional; weights=None by default)
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Classifier head             │
│  Dropout(0.3) → Linear       │
│  (1280 → 4 classes)          │
└──────────────┬───────────────┘
               ▼
   softmax → glioma | meningioma | pituitary | notumor
```

| Path | What it does |
| --- | --- |
| `src/brain_tumor/train.py` | Training loop: AdamW, cosine LR, early stopping, mixed precision, best-checkpoint saving, metrics JSON + history CSV |
| `src/brain_tumor/dataset.py` | ImageFolder loader, fixed train/val/test split, augmentation (flip / rotate / brightness / contrast), class weights + weighted sampler |
| `src/brain_tumor/model.py` | EfficientNet-B0 builder, custom head (dropout 0.3), freeze/unfreeze, focal-loss option + label smoothing |
| `src/brain_tumor/predict.py` | Load a checkpoint and classify one image (file or bytes), top-3 |
| `src/brain_tumor/explain.py` | Grad-CAM (forward/backward hooks on last conv block), heatmap overlay, base64 PNG |
| `src/brain_tumor/evaluate.py` | Accuracy, per-class precision/recall/F1, confusion-matrix plot |
| `src/brain_tumor/config.py` | Class list, defaults, `config.yaml` loading |
| `src/brain_tumor/utils.py` | Seeding, device selection, image preprocessing |
| `api/main.py` | FastAPI service (`/`, `/health`, `/classes`, `/predict`, `/predict-explain`) |
| `web/` | Dark medical web UI — drag-drop upload, preview, Predict + Explain, top-3 bars, Grad-CAM display |
| `scripts/download_dataset.py` | Kaggle download helper |
| `scripts/generate_synthetic_data.py` | Deterministic synthetic 4-class MRI-like data for smoke tests |
| `scripts/export_onnx.py` | Export a checkpoint to ONNX |
| `scripts/demo_predict.py` | CLI demo: predict + save Grad-CAM overlay |
| `tests/` | 32 pytest tests (config, model, dataset, predict, Grad-CAM, API) — all passing |

## Classes (4)

| Class | Meaning |
| --- | --- |
| `glioma` | Tumor arising from glial cells |
| `meningioma` | Tumor arising from the meninges |
| `pituitary` | Tumor of the pituitary gland |
| `notumor` | No tumor visible in this slice |

## Dataset

The **Brain Tumor MRI Dataset** (Kaggle,
[`masoudnickparvar/brain-tumor-mri-dataset`](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset),
7,023 images) is **not** in this repo.

```bash
pip install kaggle
# Put your Kaggle API token at ~/.kaggle/kaggle.json
# (Kaggle -> Account -> Create New API Token)
python scripts/download_dataset.py
# or manually:
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data --unzip
```

Expected layout afterwards (the loader also accepts a flat
`<root>/<class>/` layout):

```
data/
    Training/
        glioma/  meningioma/  pituitary/  notumor/
    Testing/
        glioma/  meningioma/  pituitary/  notumor/
```

No dataset yet? Generate the synthetic smoke-test set instead:

```bash
python scripts/generate_synthetic_data.py --per-class 20
# -> data/synthetic/{glioma,meningioma,pituitary,notumor}/*.jpg
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Train

```bash
python -m brain_tumor.train --data-dir data/brain-tumor-mri --epochs 20
# CPU smoke run on synthetic data:
PYTHONPATH=src python -m brain_tumor.train --data-dir data/synthetic --epochs 2 --batch-size 8
```

Edit `config.yaml` for image size, batch size, LR, dropout, focal loss,
label smoothing, early-stopping patience, etc. Outputs in `models/`:

- `best.pt` — best checkpoint (state_dict + classes + config + val accuracy)
- `metrics.json` — test accuracy, per-class P/R/F1, classification report
- `history.csv` — per-epoch loss/accuracy
- `confusion_matrix.png` — from `evaluate.py`

A GPU (or Colab) is recommended for the full 7k-image dataset; CPU
training works but is slow. Published results for this dataset with
EfficientNet-style models are typically **~95–98% test accuracy** —
your number will depend on the split and hyper-parameters; see
`models/metrics.json` after your own run.

## Evaluate

```bash
PYTHONPATH=src python -m brain_tumor.evaluate --data-dir data/brain-tumor-mri
```

## Inference (command line)

```bash
PYTHONPATH=src python -m brain_tumor.predict path/to/mri.jpg
python scripts/demo_predict.py path/to/mri.jpg   # also saves *_gradcam.png
```

Or in Python:

```python
from brain_tumor.predict import predict_image_file

result = predict_image_file("mri.jpg")
print(result["predicted_class"])  # e.g. "meningioma"
print(result["confidence"])       # e.g. 0.91
print(result["top_predictions"])  # top-3 with confidences
```

## Run the API + web UI

```bash
uvicorn api.main:app --port 8000
```

Open **http://127.0.0.1:8000** — upload an MRI in the browser.

| Endpoint | Description |
| --- | --- |
| `GET /` | Web UI |
| `GET /health` | Service status + whether a trained model is loaded |
| `GET /classes` | All 4 classes with labels + descriptions |
| `POST /predict` | Multipart image upload → JSON prediction + top-3 |
| `POST /predict-explain` | Prediction + Grad-CAM overlay as base64 PNG |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@mri.jpg"
```

```json
{
  "predicted_class": "meningioma",
  "label": "Meningioma",
  "confidence": 0.91,
  "top_predictions": [
    {"class": "meningioma", "label": "Meningioma", "confidence": 0.91},
    {"class": "glioma", "label": "Glioma", "confidence": 0.06},
    {"class": "pituitary", "label": "Pituitary tumor", "confidence": 0.02}
  ],
  "trained_model": true
}
```

Environment variables (see `.env.example`):

- `MODEL_PATH` — checkpoint path (default `models/best.pt`)
- `MAX_UPLOAD_BYTES` — max upload size (default 10 MB)

If no model is trained yet, the API still answers (untrained model, for
smoke-testing) but every response carries `"trained_model": false` and a
warning — it never pretends an untrained prediction is a diagnosis.

## Grad-CAM — how the explanation works

Grad-CAM hooks the last convolutional block (`features[-1]`) of
EfficientNet-B0, records its activations and the gradient of the
predicted-class score w.r.t. them, weights each channel by its mean
gradient, and sums the result into a heatmap. The heatmap is upsampled
to 224×224, colour-mapped (JET) and blended over the original MRI.
Red = regions that most increased the predicted class score.

## Export to ONNX

```bash
python scripts/export_onnx.py --checkpoint models/best.pt --out models/best.onnx
```

## Docker

```bash
docker build -t brain-tumor-mri .
docker run -p 8000:8000 -v $PWD/models:/app/models brain-tumor-mri
```

## Tests

```bash
PYTHONPATH=src:. pytest -v
```

Tests use only the synthetic in-memory / tmp dataset — no download,
no GPU, no ImageNet weights needed.

## Results

| Split | Metric | Value |
| --- | --- | --- |
| Test | Accuracy | _fill in after training — see `models/metrics.json`_ |
| Test | Macro F1 | _fill in after training_ |

(Smoke run on synthetic data only verifies the pipeline end-to-end;
it is not a real accuracy claim.)

## Limitations — please read

- **No trained weights are included in this repo.** Model files
  (`.pt` / `.onnx`) are in `.gitignore` because they are large binaries.
  Train the model yourself with the commands above.
- **Full training was not run here** — the code is complete and tested,
  and a 2-epoch smoke train on synthetic data passes, but no model was
  trained on the real 7,023-image dataset in this environment, so no
  accuracy number is claimed for a shipped model.
- **⚠️ Medical disclaimer: this is NOT a medical device.** It is for
  research and education only. It must not be used to diagnose, treat,
  or make clinical decisions. MRI interpretation requires a qualified
  radiologist / clinician, and a single 2-D slice is not a diagnosis.
- The classifier only knows the 4 classes above; other pathologies or
  non-MRI images will be forced into one of them — check the confidence
  score, the top-3 list, and the Grad-CAM heatmap.
- Grad-CAM shows where the model looked, not why in a clinical sense;
  a plausible-looking heatmap is not evidence of correctness.

## License

MIT — see [LICENSE](LICENSE).
