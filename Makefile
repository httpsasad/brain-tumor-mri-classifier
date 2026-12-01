# Brain Tumor MRI Classifier — Makefile
# Just run `make` in the terminal to start the web UI + API at http://127.0.0.1:8000.

.DEFAULT_GOAL := run

ifeq ($(OS),Windows_NT)
	SEP := ;
	PYTHON ?= python
else
	SEP := :
	PYTHON ?= python3
endif

HOST ?= 127.0.0.1
PORT ?= 8000
DATA_DIR ?= data/brain-tumor-mri
MODEL ?= efficientnet_b0
EPOCHS ?= 20

export PYTHONPATH := src$(SEP).
ifneq ($(wildcard models/best.onnx),)
	export USE_ONNX := 1
endif

.PHONY: run dev test smoke-data smoke-train train evaluate onnx install docker-build docker-run clean help

run: ## Start the FastAPI server + Web UI (default when running `make`)
	@echo Starting Brain Tumor MRI Classifier at http://$(HOST):$(PORT) ...
	$(PYTHON) -m uvicorn api.main:app --host $(HOST) --port $(PORT)

dev: ## Start the server with auto-reload for development
	$(PYTHON) -m uvicorn api.main:app --host $(HOST) --port $(PORT) --reload

test: ## Run the full pytest test suite
	$(PYTHON) -m pytest -v

smoke-data: ## Generate deterministic 4-class synthetic MRI test data
	$(PYTHON) scripts/generate_synthetic_data.py --per-class 20

smoke-train: ## Quick 5-epoch pretrained synthetic smoke training + evaluation + ONNX export
	$(PYTHON) -m brain_tumor.train --data-dir data/synthetic --epochs 5 --batch-size 8 --num-workers 0 --lr 0.001 --pretrained --no-flip
	$(PYTHON) -m brain_tumor.evaluate --data-dir data/synthetic --plot models/confusion_matrix.png
	$(PYTHON) scripts/export_onnx.py --checkpoint models/best.pt --out models/best.onnx

train: ## Train on the real Kaggle dataset (set DATA_DIR, MODEL, EPOCHS as needed)
	$(PYTHON) -m brain_tumor.train --data-dir $(DATA_DIR) --model $(MODEL) --epochs $(EPOCHS) --pretrained --freeze-backbone

evaluate: ## Evaluate models/best.pt and plot confusion matrix
	$(PYTHON) -m brain_tumor.evaluate --data-dir $(DATA_DIR) --plot models/confusion_matrix.png

onnx: ## Export models/best.pt to models/best.onnx with parity verification
	$(PYTHON) scripts/export_onnx.py --checkpoint models/best.pt --out models/best.onnx

install: ## Install Python dependencies
	$(PYTHON) -m pip install -r requirements.txt

docker-build: ## Build Docker image
	docker build -t brain-tumor-mri .

docker-run: ## Run Docker container on port 8000
	docker run -p 8000:8000 -v "$(CURDIR)/models:/app/models" brain-tumor-mri

help: ## Show available targets
	@echo Available targets:
	@echo   make               Start Web UI and API (http://$(HOST):$(PORT))
	@echo   make dev           Start server with --reload
	@echo   make test          Run pytest suite
	@echo   make smoke-train   Train quick 5-epoch synthetic model + export ONNX
	@echo   make train         Train on real dataset (DATA_DIR=$(DATA_DIR))
	@echo   make evaluate      Evaluate checkpoint and save confusion matrix
	@echo   make onnx          Export models/best.pt to models/best.onnx
	@echo   make install       Install requirements.txt
	@echo   make docker-build  Build Docker image
	@echo   make docker-run    Run Docker container
