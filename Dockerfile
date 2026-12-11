# BYOU-AI FastAPI Backend — Cloud-Ready Dockerfile (Railway & Google Cloud Run)
# Build context: repository root (`BYOU-AI/`)
# Required runtime model files bundled from `models/`:
#   - models/face_detection_yunet_2023mar.onnx
#   - models/experiments/stage3a_v2/skintone_stage3a_v2_candidate.pkl
#   - models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl
# Required runtime environment variables (set in Railway / Cloud Run console, NEVER baked into image):
#   - GEMINI_API_KEY
# Optional environment variables:
#   - GEMINI_MODEL (default: gemini-3.5-flash-lite)
#   - GEMINI_TIMEOUT_SECONDS (default: 20)
#   - CORS_ALLOWED_ORIGINS (default: *)
#   - PORT (default: 8000; injected automatically by Railway & Cloud Run)

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    YUNET_MODEL_PATH=/app/models/face_detection_yunet_2023mar.onnx

WORKDIR /app

# System libraries required by OpenCV & scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Copy backend source code
COPY src/ ./src/

# Copy required local runtime model artifacts (YuNet ONNX + Skin Tone Stage 3A-v2 & Stage 3A fallback)
COPY models/face_detection_yunet_2023mar.onnx ./models/face_detection_yunet_2023mar.onnx
COPY models/experiments/stage3a_v2/skintone_stage3a_v2_candidate.pkl ./models/experiments/stage3a_v2/skintone_stage3a_v2_candidate.pkl
COPY models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl ./models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
