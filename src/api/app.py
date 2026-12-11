"""BYOU-AI FastAPI Backend (`src/api/app.py`).

Exposes the BYOU-AI Single Image Inference Engine (`BYOUMVPInferenceEngine`) via:
- GET  /api/v1/health
- GET  /api/v1/model-info
- POST /api/v1/analyze  (multipart/form-data, field name: `image`)

Governance & security guarantees:
- Loads a single shared `BYOUMVPInferenceEngine` instance once at startup (lifespan).
- In-memory bytes processing only (zero permanent storage of user photos, zero face data in logs).
- Max upload size enforced (10 MB).
- Skin Tone, Undertone, and Personal Color all use Google Gemini Vision API (1 structured request)
  after passing YuNet Face Detection and Stage 2 Quality Gate.
- Local experimental models (Stage 3A, Stage 3A-v2, Stage 3B) remain archived on disk and are
  NOT loaded or called in production inference.
- Zero fallback or dummy predictions on failure.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

if __package__:
    from ..inference import BYOUMVPInferenceEngine
    from ..inference.mvp_pipeline import (
        BLOCKING_REVIEW_REASONS,
        MODEL_STATUS_TAG,
        REASON_MESSAGES_ID,
        SKINTONE_STAGE3A_FALLBACK_PATH,
        SKINTONE_STAGE3A_V2_PATH,
        _build_skintone_feature_vector,
        _decode_bytes_to_bgr,
        _translate_reason,
    )
    from ..project_paths import MODELS_DIR
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.inference import BYOUMVPInferenceEngine
    from src.inference.mvp_pipeline import (
        BLOCKING_REVIEW_REASONS,
        MODEL_STATUS_TAG,
        REASON_MESSAGES_ID,
        SKINTONE_STAGE3A_FALLBACK_PATH,
        SKINTONE_STAGE3A_V2_PATH,
        _build_skintone_feature_vector,
        _decode_bytes_to_bgr,
        _translate_reason,
    )
    from src.project_paths import MODELS_DIR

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

STAGE3A_FALLBACK_PATH = SKINTONE_STAGE3A_FALLBACK_PATH
STAGE3A_V2_CANDIDATE_PATH = SKINTONE_STAGE3A_V2_PATH
_stage3a_fallback_bundle: dict[str, Any] | None = None
_v2_skintone_bundle: dict[str, Any] | None = None
_LOCAL_CLIENT_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _is_local_dev_request(request: Request) -> bool:
    """Allow test endpoints only from loopback/localhost unless explicitly enabled via env."""
    if os.getenv("BYOU_ENABLE_TEST_ENDPOINTS", "").strip().lower() == "true":
        return True
    client_host = (request.client.host if request.client else "").strip().lower()
    return client_host in _LOCAL_CLIENT_HOSTS


def _get_stage3a_fallback_bundle() -> dict[str, Any]:
    global _stage3a_fallback_bundle
    if _stage3a_fallback_bundle is None:
        if not STAGE3A_FALLBACK_PATH.is_file():
            raise FileNotFoundError(
                f"Model cadangan Stage 3A tidak ditemukan: {STAGE3A_FALLBACK_PATH}"
            )
        _stage3a_fallback_bundle = joblib.load(STAGE3A_FALLBACK_PATH)
    return _stage3a_fallback_bundle


def _get_v2_skintone_bundle() -> dict[str, Any]:
    global _v2_skintone_bundle
    if _v2_skintone_bundle is None:
        if not STAGE3A_V2_CANDIDATE_PATH.is_file():
            raise FileNotFoundError(
                f"Model kandidat Stage 3A-v2 tidak ditemukan: {STAGE3A_V2_CANDIDATE_PATH}"
            )
        _v2_skintone_bundle = joblib.load(STAGE3A_V2_CANDIDATE_PATH)
    return _v2_skintone_bundle


def _predict_skintone_single(
    estimator: Any,
    classes: list[str],
    x_vec: Any,
    model_id: str,
    model_path: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    probs_raw = estimator.predict_proba(x_vec)[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    est_classes = [str(c) for c in estimator.classes_]
    prob_map = {
        cls_name: round(float(probs_raw[est_classes.index(cls_name)]), 4)
        for cls_name in classes
        if cls_name in est_classes
    }
    label = max(prob_map, key=prob_map.get)
    return {
        "model_id": model_id,
        "model_path": model_path,
        "label": label,
        "confidence": prob_map[label],
        "probabilities": prob_map,
        "inference_ms": elapsed_ms,
    }


def _run_skintone_compare(raw_bytes: bytes) -> tuple[int, dict[str, Any]]:
    assert _engine is not None
    bgr, exif_applied, err = _decode_bytes_to_bgr(raw_bytes)
    if bgr is None:
        return 400, {
            "success": False,
            "status": "invalid_image",
            "error_code": "invalid_image",
            "message": err or REASON_MESSAGES_ID["corrupt_or_unreadable"],
        }

    # Exact same preprocessing, Quality Gate, and Skin ROI pipeline as production
    orient_res = _engine.orientation.canonicalize(bgr, exif_transposed=exif_applied)
    det = orient_res.face_detection
    q_rep = _engine.quality_checker.evaluate(orient_res, is_pre_cropped_dataset=False)

    blocking_reviews = [r for r in q_rep.review_reasons if r in BLOCKING_REVIEW_REASONS]
    is_blocking_review = q_rep.quality_status == "REVIEW" and (
        len(blocking_reviews) > 0 or len(q_rep.review_reasons) >= 2
    )

    if det.face_count == 0:
        return 422, {
            "success": False,
            "status": "no_face",
            "error_code": "no_face",
            "message": REASON_MESSAGES_ID["no_face"],
        }
    if det.face_count > 1:
        return 422, {
            "success": False,
            "status": "multi_face",
            "error_code": "multi_face",
            "message": REASON_MESSAGES_ID["multi_face"],
        }
    if orient_res.orientation_status == "uncertain":
        return 422, {
            "success": False,
            "status": "orientation_uncertain",
            "error_code": "orientation_uncertain",
            "message": REASON_MESSAGES_ID["orientation_uncertain"],
        }
    if q_rep.quality_status == "FAIL" or is_blocking_review:
        reasons = q_rep.fail_reasons if q_rep.quality_status == "FAIL" else (blocking_reviews or q_rep.review_reasons)
        msgs = [_translate_reason(r) for r in reasons]
        return 422, {
            "success": False,
            "status": "quality_failed",
            "error_code": "quality_failed",
            "message": msgs[0] if msgs else "Kualitas foto belum memenuhi syarat analisis.",
            "quality_reasons": reasons,
        }

    roi_res = _engine.skin_roi_extractor.extract(orient_res, build_tile=False)
    if not roi_res.is_usable:
        return 422, {
            "success": False,
            "status": "skin_roi_invalid",
            "error_code": "skin_roi_invalid",
            "message": REASON_MESSAGES_ID["skin_roi_invalid"],
        }

    roi_flat = roi_res.flat_feature_dict()
    s3a_bundle = _get_stage3a_fallback_bundle()
    v2_bundle = _get_v2_skintone_bundle()

    x_s3a = _build_skintone_feature_vector(roi_flat, list(s3a_bundle["feature_columns"]))
    x_v2 = _build_skintone_feature_vector(roi_flat, list(v2_bundle["feature_columns"]))

    prod_res = _predict_skintone_single(
        estimator=s3a_bundle["estimator"],
        classes=list(s3a_bundle["classes"]),
        x_vec=x_s3a,
        model_id=str(s3a_bundle.get("experiment_id", "stage3a_hgb")),
        model_path="models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl",
    )
    v2_res = _predict_skintone_single(
        estimator=v2_bundle["estimator"],
        classes=list(v2_bundle["classes"]),
        x_vec=x_v2,
        model_id=str(v2_bundle.get("experiment_id", "stage3a_v2_candidate")),
        model_path="models/experiments/stage3a_v2/skintone_stage3a_v2_candidate.pkl",
    )

    return 200, {
        "success": True,
        "status": "completed",
        "mode": "local_comparison_test_only",
        "quality_status": q_rep.quality_status.lower(),
        "skin_roi": {
            "status": roi_res.skin_roi_status,
            "valid_zones": int(roi_res.valid_zone_count),
            "total_valid_pixels": int(roi_res.total_valid_skin_pixels),
            "hex": roi_res.hex_str,
            "L": round(float(roi_res.lab[0]), 2) if roi_res.lab else None,
            "ITA": round(float(roi_res.ita), 2) if roi_res.ita is not None else None,
        },
        "stage3a_production": prod_res,
        "stage3a_v2_candidate": v2_res,
        "agreement": prod_res["label"] == v2_res["label"],
    }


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


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


app = FastAPI(
    title="BYOU-AI Inference Service",
    version="2.0.0-gemini-all-color",
    description=(
        "Face Detection (YuNet) + Quality Gate (Python) "
        "+ Skin Tone, Undertone & Personal Color (Google Gemini Vision API)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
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
            "undertone": {
                "status": "unavailable",
                "label": None,
                "confidence": None,
                "explanation": None,
            },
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
    gemini_ready = bool(
        loaded
        and (
            (_engine.combined_gemini_service and _engine.combined_gemini_service.is_configured)
            or _engine.undertone_service.is_configured
            or _engine.personal_color_service.is_configured
        )
    )
    code = 200 if loaded else 503
    return JSONResponse(
        status_code=code,
        content={
            "status": "ok" if loaded else "degraded",
            "service": "BYOU-AI Inference Service",
            "model_status": MODEL_STATUS_TAG,
            "models_loaded": loaded,
            "components": {
                "face_detection": loaded,
                "quality_gate": loaded,
                "skin_tone": "gemini_configured" if gemini_ready else "gemini_not_configured",
                "personal_color": "gemini_configured" if gemini_ready else "gemini_not_configured",
                "undertone": "gemini_configured" if gemini_ready else "gemini_not_configured",
                "gemini_configured": gemini_ready,
                "local_models_loaded_in_production": False,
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
    gemini_configured = bool(
        (_engine.combined_gemini_service and _engine.combined_gemini_service.is_configured)
        or _engine.personal_color_service.is_configured
    )
    gemini_model = (
        _engine.combined_gemini_service.model_name
        if _engine.combined_gemini_service is not None
        else _engine.personal_color_service.model_name
    )
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "model_status": MODEL_STATUS_TAG,
            "skin_tone": {
                "status": "gemini_configured" if gemini_configured else "gemini_not_configured",
                "provider": "gemini",
                "model": gemini_model,
                "configured": gemini_configured,
                "classes": ["Light", "Medium", "Deep", "Uncertain"],
                "archived_local_models": {
                    "stage3a_v2": "models/experiments/stage3a_v2/skintone_stage3a_v2_candidate.pkl",
                    "stage3a_baseline": "models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl",
                    "loaded_in_production": False,
                },
            },
            "personal_color": {
                "status": "gemini_configured" if gemini_configured else "gemini_not_configured",
                "provider": "gemini",
                "model": gemini_model,
                "configured": gemini_configured,
                "classes": ["Spring", "Summer", "Autumn", "Winter", "Uncertain"],
                "archived_local_model": {
                    "stage": "Stage 3B",
                    "architecture": "mobilenet_v3_small",
                    "path": "models/baseline/personal_color/personal_color_mobilenet_baseline.pth",
                    "loaded_in_production": False,
                },
            },
            "undertone": {
                "status": "gemini_configured" if gemini_configured else "gemini_not_configured",
                "provider": "gemini",
                "model": gemini_model,
                "configured": gemini_configured,
                "classes": ["warm", "cool", "neutral", "uncertain"],
                "note": "Skin Tone, Undertone, dan Personal Color dianalisis menggunakan Google Gemini Vision API hanya setelah foto lolos Quality Gate.",
            },
            "gemini_execution_mode": (
                "single_combined_request_all_3"
                if _engine.use_combined_gemini_request
                else "separate_requests"
            ),
            "cloud_ready": True,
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
                "undertone": res["undertone"],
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
    elif eng_status == "gemini_unavailable":
        http_code = 503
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
        error_code=str(res.get("error_code") or eng_status),
        message=str(res.get("message", "Analisis gagal diproses.")),
        quality_status=str(iq.get("status", "fail")),
        quality_warnings=list(res.get("quality_warning", [])),
        face_detection=res.get("face_detection"),
        image_quality=iq,
    )


@app.post(
    "/api/v1/test/skintone-compare",
    tags=["local-testing"],
    summary="Bandingkan Skin Tone Stage 3A (Produksi) vs Stage 3A-v2 (Kandidat) — Lokal Only",
)
async def test_skintone_compare(
    request: Request,
    image: UploadFile = File(...),
) -> JSONResponse:
    if not _is_local_dev_request(request):
        return JSONResponse(
            status_code=403,
            content={
                "success": False,
                "status": "forbidden",
                "error_code": "local_testing_only",
                "message": "Endpoint pengujian ini hanya diizinkan pada pengembangan lokal (localhost).",
            },
        )

    if _engine is None:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "status": "service_unavailable",
                "error_code": "model_not_loaded",
                "message": "Layanan AI belum siap karena model produksi gagal dimuat.",
            },
        )

    content_type = (image.content_type or "").lower().strip()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "status": "invalid_image",
                "error_code": "unsupported_media_type",
                "message": f"Format file tidak didukung ({content_type}). Gunakan JPEG, PNG, atau WEBP.",
            },
        )

    raw_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
    await image.close()

    if not raw_bytes:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "status": "invalid_image",
                "error_code": "empty_file",
                "message": "File gambar kosong.",
            },
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={
                "success": False,
                "status": "file_too_large",
                "error_code": "file_too_large",
                "message": f"Ukuran file melebihi batas maksimum {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            },
        )

    try:
        http_code, payload = await asyncio.to_thread(_run_skintone_compare, raw_bytes)
        return JSONResponse(status_code=http_code, content=payload)
    except FileNotFoundError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "status": "candidate_model_missing",
                "error_code": "candidate_model_missing",
                "message": str(exc),
            },
        )
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "status": "inference_error",
                "error_code": "inference_error",
                "message": f"Gagal menjalankan perbandingan model: {type(exc).__name__}: {exc}",
            },
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=port)
