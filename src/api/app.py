"""BYOU-AI MVP FastAPI Backend (`src/api/app.py`).

Exposes the official BYOU-AI Single Image Inference Engine (`BYOUMVPInferenceEngine`) via:
- GET  /api/v1/health
- GET  /api/v1/model-info
- POST /api/v1/analyze  (multipart/form-data, field name: `image`)

Governance & security guarantees:
- Loads a single shared `BYOUMVPInferenceEngine` instance once at startup (lifespan).
- In-memory bytes processing only (zero permanent storage of user photos, zero face data in logs).
- Max upload size enforced (10 MB).
- Undertone is ALWAYS `{"status": "deferred", "label": None}`.
- Zero fallback or dummy predictions on failure.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

if __package__:
    from ..inference import BYOUMVPInferenceEngine
    from ..inference.mvp_pipeline import MODEL_STATUS_TAG
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.inference import BYOUMVPInferenceEngine
    from src.inference.mvp_pipeline import MODEL_STATUS_TAG

logger = logging.getLogger("byou_ai.api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
    "",
}

_engine: BYOUMVPInferenceEngine | None = None
_engine_load_error: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _engine, _engine_load_error
    try:
        _engine = BYOUMVPInferenceEngine()
        _engine_load_error = None
        logger.info("BYOUMVPInferenceEngine loaded successfully.")
    except Exception as exc:
        _engine = None
        _engine_load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Failed to initialize BYOUMVPInferenceEngine: %s", _engine_load_error)
    yield


app = FastAPI(
    title="BYOU-AI MVP Inference Service",
    version="1.0.0-mvp",
    description="Face Detection + Quality Gate + Skin Tone (Stage 3A) + Personal Color (Stage 3B). Undertone is DEFERRED.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _error_payload(
    status_code: int,
    status: str,
    error_code: str,
    message: str,
    quality_status: str = "fail",
    quality_warnings: list[str] | None = None,
    face_detection: dict[str, Any] | None = None,
    image_quality: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "status": status,
            "model_status": MODEL_STATUS_TAG,
            "skin_tone": None,
            "personal_color": None,
            "undertone": {"status": "deferred", "label": None},
            "quality_status": quality_status,
            "quality_warnings": quality_warnings or [],
            "face_detection": face_detection,
            "image_quality": image_quality,
            "error_code": error_code,
            "message": message,
        },
    )


@app.get("/api/v1/health")
def health() -> JSONResponse:
    loaded = _engine is not None
    code = 200 if loaded else 503
    return JSONResponse(
        status_code=code,
        content={
            "status": "ok" if loaded else "degraded",
            "service": "BYOU-AI MVP Inference Service",
            "model_status": MODEL_STATUS_TAG,
            "models_loaded": loaded,
            "components": {
                "face_detection": loaded,
                "quality_gate": loaded,
                "skin_tone_stage3a": loaded,
                "personal_color_stage3b": loaded,
                "undertone": "deferred",
            },
            "error": _engine_load_error,
        },
    )


@app.get("/api/v1/model-info")
def model_info() -> JSONResponse:
    if _engine is None:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error_code": "service_unavailable",
                "message": f"Model belum berhasil dimuat: {_engine_load_error}",
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "model_status": MODEL_STATUS_TAG,
            "skin_tone": {
                "stage": "Stage 3A",
                "model_family": "HistGradientBoostingClassifier",
                "model_id": _engine.skintone_experiment_id,
                "classes": _engine.skintone_classes,
                "num_features": len(_engine.skintone_feature_columns),
            },
            "personal_color": {
                "stage": "Stage 3B",
                "architecture": "mobilenet_v3_small",
                "model_id": _engine.pc_experiment_id,
                "classes": _engine.pc_classes,
                "image_size": _engine.pc_image_size,
                "normalization": _engine.pc_norm,
                "baseline_test_pass_review_macro_f1": 0.6445,
                "baseline_test_pass_review_balanced_accuracy": 0.6533,
            },
            "undertone": {
                "status": "deferred",
                "label": None,
                "note": "Undertone Classification ditunda sementara (PENDING / DEFERRED) pada MVP v1.",
            },
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        },
    )


@app.post("/api/v1/analyze")
async def analyze(image: UploadFile = File(...)) -> JSONResponse:
    if _engine is None:
        return _error_payload(
            status_code=503,
            status="service_unavailable",
            error_code="model_not_loaded",
            message="Layanan AI belum siap karena model gagal dimuat.",
        )

    content_type = (image.content_type or "").lower().strip()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        return _error_payload(
            status_code=400,
            status="invalid_image",
            error_code="unsupported_media_type",
            message=f"Format file tidak didukung ({content_type}). Gunakan JPEG, PNG, atau WEBP.",
        )

    # Read up to MAX_UPLOAD_BYTES + 1 to enforce size limit safely in memory
    raw_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
    await image.close()

    if not raw_bytes:
        return _error_payload(
            status_code=400,
            status="invalid_image",
            error_code="empty_file",
            message="File gambar kosong.",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return _error_payload(
            status_code=413,
            status="file_too_large",
            error_code="file_too_large",
            message=f"Ukuran file melebihi batas maksimum {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # Run synchronous CPU inference in threadpool so event loop remains responsive
    res = await asyncio.to_thread(_engine.predict_from_bytes, raw_bytes)

    if res.get("success") is True and res.get("status") == "completed":
        iq = res.get("image_quality") or {}
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "status": "completed",
                "model_status": MODEL_STATUS_TAG,
                "skin_tone": res["skin_tone"],
                "personal_color": res["personal_color"],
                "undertone": {"status": "deferred", "label": None},
                "quality_status": iq.get("status", "pass"),
                "quality_warnings": res.get("quality_warning", []),
                "face_detection": res.get("face_detection"),
                "orientation": res.get("orientation"),
                "image_quality": iq,
                "error_code": None,
                "message": res.get("message", "Analisis berhasil dilakukan."),
            },
        )

    # Map engine rejection/error statuses to appropriate HTTP status codes
    eng_status = str(res.get("status", "inference_error"))
    if eng_status == "invalid_image":
        http_code = 400
    elif eng_status in {
        "no_face",
        "multi_face",
        "orientation_uncertain",
        "quality_failed",
        "skin_roi_invalid",
        "face_crop_failed",
    }:
        http_code = 422
    else:
        http_code = 500

    iq = res.get("image_quality") or {"status": "fail", "reasons": [eng_status], "warnings": []}
    return _error_payload(
        status_code=http_code,
        status=eng_status,
        error_code=eng_status,
        message=str(res.get("message", "Analisis gagal diproses.")),
        quality_status=str(iq.get("status", "fail")),
        quality_warnings=list(res.get("quality_warning", [])),
        face_detection=res.get("face_detection"),
        image_quality=iq,
    )
