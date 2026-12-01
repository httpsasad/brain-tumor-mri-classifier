FROM python:3.12-slim

WORKDIR /app

# OpenCV (headless) needs only libgl1 in slim images; torch CPU wheel is used.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY config.yaml .env.example ./
COPY src/ ./src/
COPY api/ ./api/
COPY web/ ./web/
COPY scripts/ ./scripts/

ENV PYTHONPATH=/app/src
ENV MODEL_PATH=models/best.pt
EXPOSE 8000

# Train first (or mount a trained models/best.pt), then run:
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
