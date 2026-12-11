"""Single Image Inference Engine (`src/inference/mvp_pipeline.py`).

Connects Stage 2 local computer-vision preprocessing with Google Gemini Vision API:
- Face Detection & Orientation: Stage 2 YuNet (`FaceDetector`, `OrientationCanonicalizer`)
- Quality Gate: Stage 2 (`QualityChecker`)
- Face Crop (256x256 contextual): Stage 2 (`FaceCropper`)
- Skin ROI (4-zone): Stage 2 (`SkinROIExtractor`, used for Quality Gate & visual hex swatch)
- Skin Tone (`Light | Medium | Deep | Uncertain`): Google Gemini Vision API
- Undertone (`warm | cool | neutral | uncertain`): Google Gemini Vision API
- Personal Color (`Spring | Summer | Autumn | Winter | Uncertain`): Google Gemini Vision API

Archived local experimental checkpoints (preserved on disk, NOT loaded or called in production):
- Skin Tone Stage 3A baseline: `models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl`
- Skin Tone Stage 3A-v2: `models/experiments/stage3a_v2/skintone_stage3a_v2_candidate.pkl`
- Personal Color Stage 3B CNN: `models/baseline/personal_color/personal_color_mobilenet_baseline.pth`

Governance guarantees:
- Zero fallback / dummy predictions when face detection, quality gate, or Gemini fails.
- Single structured multimodal Gemini request for all 3 analyses with independent validation.
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
except ImportError:  # pragma: no cover - lightweight cloud container without PyTorch
    torch = None
    nn = None
    models = None
    transforms = None

if __package__:
    from ..preprocessing import (
        DEFAULT_PREPROCESSING_CONFIG,
        FaceCropper,
        FaceDetector,
        OrientationCanonicalizer,
        QualityChecker,
        SkinROIExtractor,
    )
    from ..project_paths import MODELS_DIR
    from .gemini_personal_color import (
        GeminiCombinedColorService,
        GeminiPersonalColorService,
    )
    from .gemini_undertone import GeminiUndertoneService
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.preprocessing import (
        DEFAULT_PREPROCESSING_CONFIG,
        FaceCropper,
        FaceDetector,
        OrientationCanonicalizer,
        QualityChecker,
        SkinROIExtractor,
    )
    from src.project_paths import MODELS_DIR
    from src.inference.gemini_personal_color import (
        GeminiCombinedColorService,
        GeminiPersonalColorService,
    )
    from src.inference.gemini_undertone import GeminiUndertoneService

SKINTONE_STAGE3A_FALLBACK_PATH = (
    MODELS_DIR / "baseline" / "skintone" / "skintone_hist_gradient_boosting_baseline.pkl"
)
SKINTONE_STAGE3A_V2_PATH = (
    MODELS_DIR / "experiments" / "stage3a_v2" / "skintone_stage3a_v2_candidate.pkl"
)
# Active primary Skin Tone model for application testing (Stage 3A preserved as rollback fallback)
SKINTONE_MODEL_PATH = SKINTONE_STAGE3A_V2_PATH
PERSONAL_COLOR_MODEL_PATH = (
    MODELS_DIR / "baseline" / "personal_color" / "personal_color_mobilenet_baseline.pth"
)

MODEL_STATUS_TAG = "EXPERIMENTAL MVP — PENDING FINAL VALIDATION"

REASON_MESSAGES_ID: dict[str, str] = {
    # Face detection & orientation
    "no_face": "Wajah tidak terdeteksi. Pastikan satu wajah terlihat jelas menghadap kamera.",
    "FACE_NOT_DETECTED": "Wajah tidak terdeteksi. Pastikan satu wajah terlihat jelas menghadap kamera.",
    "multi_face": "Terdeteksi lebih dari satu wajah. Gunakan foto dengan satu wajah saja.",
    "MULTIPLE_FACES": "Terdeteksi lebih dari satu wajah. Gunakan foto dengan satu wajah saja.",
    "low_face_confidence_fail": "Wajah tidak terdeteksi dengan jelas. Perbaiki posisi wajah dan pencahayaan.",
    "low_face_confidence": "Wajah belum terdeteksi dengan cukup jelas. Arahkan wajah menghadap kamera.",
    "orientation_uncertain": "Orientasi wajah tidak dapat dipastikan. Pastikan posisi kepala tegak.",
    "high_head_roll": "Posisi kepala agak miring; disarankan menegakkan posisi wajah.",
    # Face completeness & framing
    "incomplete_face": "Seluruh bagian wajah belum terlihat lengkap. Pastikan dahi, mata, hidung, pipi, mulut, dan dagu masuk dalam frame.",
    "INCOMPLETE_FACE": "Seluruh bagian wajah belum terlihat lengkap. Pastikan dahi, mata, hidung, pipi, mulut, dan dagu masuk dalam frame.",
    "extreme_crop_truncated_landmarks": "Sebagian wajah terpotong keluar dari frame. Jauhkan kamera agar seluruh wajah terlihat.",
    "face_partially_clipped": "Sebagian tepi wajah terpotong. Jauhkan kamera sedikit agar seluruh wajah terlihat utuh.",
    "extreme_tight_crop": "Jarak wajah terlalu dekat dengan tepi frame. Jauhkan sedikit kamera dari wajah.",
    "tiny_face_fail": "Wajah terlalu kecil di dalam foto. Dekatkan kamera ke wajah.",
    "small_face": "Ukuran wajah agak kecil pada frame; disarankan mendekatkan kamera.",
    # Lighting, shadow & color cast
    "underexposed_fail": "Pencahayaan terlalu gelap. Silakan pindah ke tempat yang lebih terang.",
    "underexposed": "Pencahayaan terlalu gelap untuk analisis warna kulit. Pindah ke area yang lebih terang.",
    "LOW_LIGHT": "Pencahayaan terlalu gelap. Silakan pindah ke tempat yang lebih terang.",
    "overexposed_fail": "Foto terlalu terang. Hindari cahaya yang langsung mengenai wajah.",
    "overexposed": "Foto terlalu terang sehingga warna kulit tidak akurat. Kurangi cahaya langsung pada wajah.",
    "OVEREXPOSED": "Foto terlalu terang. Hindari cahaya yang langsung mengenai wajah.",
    "uneven_lighting_fail": "Pencahayaan wajah sangat tidak merata. Gunakan pencahayaan yang merata dari depan wajah.",
    "uneven_lighting": "Pencahayaan wajah belum merata. Arahkan wajah menghadap sumber cahaya yang merata.",
    "UNEQUAL_LIGHTING": "Pencahayaan wajah belum merata. Arahkan wajah menghadap sumber cahaya yang merata.",
    "extreme_shadow_fail": "Terdapat bayangan ekstrem pada sebagian wajah. Pindah ke tempat dengan pencahayaan merata.",
    "extreme_shadow": "Terdapat bayangan kuat pada area wajah yang dapat memengaruhi akurasi warna kulit.",
    "EXTREME_SHADOW": "Terdapat bayangan ekstrem pada area wajah. Pindah ke tempat dengan pencahayaan merata.",
    "color_cast_fail": "Warna pencahayaan terlalu dominan (kuning, biru, atau warna lampu ekstrem). Gunakan cahaya alami/netral.",
    "color_cast": "Warna pencahayaan kurang netral sehingga dapat mengubah warna kulit. Gunakan cahaya alami.",
    "COLOR_CAST": "Warna pencahayaan terlalu dominan. Gunakan pencahayaan alami yang netral.",
    # Sharpness & resolution
    "severe_blur": "Foto terlalu buram. Tahan kamera dengan stabil dan pastikan fokus pada wajah.",
    "blurry": "Foto kurang tajam/buram. Tahan kamera dengan stabil dan pastikan fokus pada wajah.",
    "BLURRY_IMAGE": "Foto terlalu buram. Tahan kamera dengan stabil dan pastikan fokus pada wajah.",
    "low_resolution_fail": "Resolusi foto terlalu rendah. Gunakan foto yang lebih tajam.",
    "low_resolution": "Resolusi foto agak rendah; hasil analisis mungkin kurang optimal.",
    # Artifacts & file errors
    "severe_black_border": "Foto memiliki bingkai hitam berlebihan.",
    "black_border": "Terdapat sedikit bingkai hitam pada tepi gambar.",
    "severe_watermark_artifact": "Terdapat teks atau watermark berat pada gambar.",
    "watermark_near_face": "Terdapat teks atau watermark yang menutupi area wajah.",
    "watermark_or_text_artifact": "Terdeteksi teks atau watermark pada sudut gambar.",
    "corrupt_or_unreadable": "File gambar rusak atau tidak dapat dibaca.",
    "skin_roi_invalid": "Area kulit wajah yang terlihat belum mencukupi untuk analisis warna kulit. Pastikan pencahayaan merata dan area wajah terlihat jelas.",
}

# REVIEW flags that compromise Skin Tone / Personal Color reliability and MUST block inference
BLOCKING_REVIEW_REASONS: frozenset[str] = frozenset(
    {
        "underexposed",
        "overexposed",
        "uneven_lighting",
        "extreme_shadow",
        "color_cast",
        "blurry",
        "face_partially_clipped",
        "extreme_tight_crop",
        "low_face_confidence",
        "watermark_near_face",
    }
)


def _translate_reason(reason_code: str) -> str:
    """Translate internal quality flag to user-friendly Indonesian message (never raw technical codes)."""
    return REASON_MESSAGES_ID.get(
        reason_code,
        "Kualitas foto belum memenuhi standar analisis. Pastikan wajah terlihat lengkap dengan pencahayaan merata.",
    )


def _decode_bytes_to_bgr(image_bytes: bytes) -> tuple[np.ndarray | None, bool, str]:
    """Decode raw image bytes in memory via PIL with lossless EXIF orientation handling."""
    if not image_bytes:
        return None, False, "Data gambar kosong."
    try:
        with Image.open(io.BytesIO(image_bytes)) as im_verify:
            im_verify.verify()
        with Image.open(io.BytesIO(image_bytes)) as im:
            exif = im.getexif()
            exif_tag = int(exif.get(274, 1)) if exif else 1
            exif_applied = exif_tag != 1
            if exif_applied:
                im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, exif_applied, ""
    except Exception as exc:
        return None, False, f"Gambar tidak valid atau rusak ({type(exc).__name__})."


def _build_skintone_feature_vector(
    roi_flat: dict[str, Any], feature_columns: list[str]
) -> np.ndarray:
    """Build exact 27-feature vector matching `src/training/train_skintone_baseline.py`."""
    r_val = float(roi_flat["R"])
    g_val = float(roi_flat["G"])
    b_val = float(roi_flat["B"])
    l_val = float(roi_flat["L"])
    a_val = float(roi_flat["a"])
    b_lab = float(roi_flat["b"])
    ita_val = float(roi_flat["ITA"])
    total_px = max(0.0, float(roi_flat["total_valid_skin_pixels"]))

    zone_ls = [roi_flat.get(f"{z}_L", np.nan) for z in ("forehead", "left_cheek", "right_cheek", "jaw")]
    zone_itas = [roi_flat.get(f"{z}_ITA", np.nan) for z in ("forehead", "left_cheek", "right_cheek", "jaw")]
    finite_ls = [float(v) for v in zone_ls if v is not None and math.isfinite(float(v))]
    finite_itas = [float(v) for v in zone_itas if v is not None and math.isfinite(float(v))]

    feat_map: dict[str, float] = {
        "R": r_val,
        "G": g_val,
        "B": b_val,
        "H": float(roi_flat["H"]),
        "S": float(roi_flat["S"]),
        "V": float(roi_flat["V"]),
        "L": l_val,
        "a": a_val,
        "b": b_lab,
        "ITA": ita_val,
        "mad_luma": float(roi_flat["mad_luma"]),
        "chroma_C": float(math.hypot(a_val, b_lab)),
        "hue_angle_hab": float(math.degrees(math.atan2(b_lab, a_val))),
        "r_over_g": r_val / max(g_val, 1.0),
        "b_over_r": b_val / max(r_val, 1.0),
        "valid_zone_count": float(roi_flat["valid_zone_count"]),
        "log_valid_pixels": float(math.log1p(total_px)),
        "forehead_L_filled": float(zone_ls[0]) if (zone_ls[0] is not None and math.isfinite(float(zone_ls[0]))) else l_val,
        "left_cheek_L_filled": float(zone_ls[1]) if (zone_ls[1] is not None and math.isfinite(float(zone_ls[1]))) else l_val,
        "right_cheek_L_filled": float(zone_ls[2]) if (zone_ls[2] is not None and math.isfinite(float(zone_ls[2]))) else l_val,
        "jaw_L_filled": float(zone_ls[3]) if (zone_ls[3] is not None and math.isfinite(float(zone_ls[3]))) else l_val,
        "forehead_ITA_filled": float(zone_itas[0]) if (zone_itas[0] is not None and math.isfinite(float(zone_itas[0]))) else ita_val,
        "left_cheek_ITA_filled": float(zone_itas[1]) if (zone_itas[1] is not None and math.isfinite(float(zone_itas[1]))) else ita_val,
        "right_cheek_ITA_filled": float(zone_itas[2]) if (zone_itas[2] is not None and math.isfinite(float(zone_itas[2]))) else ita_val,
        "jaw_ITA_filled": float(zone_itas[3]) if (zone_itas[3] is not None and math.isfinite(float(zone_itas[3]))) else ita_val,
        "zone_L_spread": (max(finite_ls) - min(finite_ls)) if finite_ls else 0.0,
        "zone_ITA_spread": (max(finite_itas) - min(finite_itas)) if finite_itas else 0.0,
    }

    vec = np.array([[feat_map[col] for col in feature_columns]], dtype=np.float64)
    if not np.isfinite(vec).all():
        raise ValueError("Extracted Skin ROI feature vector contains NaN or Inf.")
    return vec


class BYOUMVPInferenceEngine:
    """Single-image inference engine for BYOU-AI MVP (Face + Quality + Skin Tone + Personal Color)."""

    def __init__(
        self,
        skintone_model_path: Path = SKINTONE_MODEL_PATH,
        personal_color_model_path: Path = PERSONAL_COLOR_MODEL_PATH,
        undertone_service: GeminiUndertoneService | None = None,
        personal_color_service: GeminiPersonalColorService | None = None,
        combined_gemini_service: GeminiCombinedColorService | None = None,
    ) -> None:
        self.skintone_model_path = Path(skintone_model_path)
        self.personal_color_model_path = Path(personal_color_model_path)
        self._explicit_separate_gemini = (
            undertone_service is not None or personal_color_service is not None
        )
        self.undertone_service = undertone_service or GeminiUndertoneService()
        self.personal_color_service = (
            personal_color_service or GeminiPersonalColorService()
        )
        self._default_ut_service = self.undertone_service
        self._default_pc_service = self.personal_color_service
        self.combined_gemini_service = (
            combined_gemini_service
            if combined_gemini_service is not None
            else (None if self._explicit_separate_gemini else GeminiCombinedColorService())
        )
        self.use_combined_gemini_request: bool = self.combined_gemini_service is not None

        # Stage 2 preprocessing modules (unmodified)
        cfg = DEFAULT_PREPROCESSING_CONFIG
        self.face_detector = FaceDetector(cfg.face_detector)
        self.orientation = OrientationCanonicalizer(self.face_detector, cfg.orientation)
        self.quality_checker = QualityChecker(cfg.quality_gate)
        self.face_cropper = FaceCropper(cfg.face_crop)
        self.skin_roi_extractor = SkinROIExtractor(cfg.skin_roi)

        # Local experimental models are preserved on disk as archives and NOT loaded into RAM
        # or executed in production inference (all 3 analyses now use Google Gemini Vision API).
        self.skintone_estimator = None
        self.skintone_classes: list[str] = ["Light", "Medium", "Deep", "Uncertain"]
        self.skintone_feature_columns: list[str] = []
        self.skintone_experiment_id: str = f"gemini:{self.personal_color_service.model_name}"

        self.pc_classes: list[str] = ["Spring", "Summer", "Autumn", "Winter", "Uncertain"]
        self.pc_image_size: int = 256
        self.pc_norm: dict[str, list[float]] = {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
        self.pc_experiment_id: str = f"gemini:{self.personal_color_service.model_name}"
        self.pc_model = None
        self.pc_transform = None

    def _reject_response(
        self,
        status: str,
        message: str,
        face_info: dict[str, Any],
        orientation_info: dict[str, Any] | None = None,
        quality_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "success": False,
            "status": status,
            "model_status": MODEL_STATUS_TAG,
            "message": message,
            "face_detection": face_info,
            "orientation": orientation_info,
            "image_quality": quality_info or {"status": "fail", "reasons": [status], "warnings": []},
            "quality_warning": [],
            "skin_tone": None,
            "personal_color": None,
            "undertone": {
                "status": "unavailable",
                "label": None,
                "confidence": None,
                "explanation": None,
            },
        }

    def predict_from_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        bgr, exif_applied, err = _decode_bytes_to_bgr(image_bytes)
        if bgr is None:
            return self._reject_response(
                status="invalid_image",
                message=err or REASON_MESSAGES_ID["corrupt_or_unreadable"],
                face_info={"detected": False, "face_count": 0, "detection_status": "invalid_image"},
            )
        return self.predict_from_bgr(bgr, exif_transposed=exif_applied)

    def predict_from_path(self, image_path: str | Path) -> dict[str, Any]:
        p = Path(image_path)
        if not p.is_file():
            return self._reject_response(
                status="invalid_image",
                message=f"File tidak ditemukan: {p.name}",
                face_info={"detected": False, "face_count": 0, "detection_status": "invalid_image"},
            )
        return self.predict_from_bytes(p.read_bytes())

    def predict_from_bgr(
        self, image_bgr: np.ndarray, exif_transposed: bool = False
    ) -> dict[str, Any]:
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            return self._reject_response(
                status="invalid_image",
                message=REASON_MESSAGES_ID["corrupt_or_unreadable"],
                face_info={"detected": False, "face_count": 0, "detection_status": "invalid_image"},
            )

        try:
            # 1. Orientation Canonicalization & Face Detection (Stage 2)
            orient_res = self.orientation.canonicalize(image_bgr, exif_transposed=exif_transposed)
            det = orient_res.face_detection
            face_info = {
                "detected": det.face_count == 1 and det.primary_face is not None,
                "face_count": int(det.face_count),
                "confidence": round(float(det.confidence), 4),
                "detection_status": det.detection_status,
                "bbox": list(det.bbox) if det.bbox is not None else None,
            }
            orient_info = orient_res.to_dict()

            # 2. Quality Gate (Stage 2 enhanced: completeness, lighting, shadow, color cast, blur)
            q_rep = self.quality_checker.evaluate(orient_res, is_pre_cropped_dataset=False)
            blocking_reviews = [r for r in q_rep.review_reasons if r in BLOCKING_REVIEW_REASONS]
            is_blocking_review = q_rep.quality_status == "REVIEW" and (
                len(blocking_reviews) > 0 or len(q_rep.review_reasons) >= 2
            )

            fail_msgs = [_translate_reason(r) for r in q_rep.fail_reasons]
            blocking_review_msgs = [_translate_reason(r) for r in (blocking_reviews or q_rep.review_reasons)]
            warn_msgs = [_translate_reason(r) for r in q_rep.review_reasons]

            effective_reasons = (
                q_rep.fail_reasons
                if q_rep.quality_status == "FAIL"
                else (blocking_reviews if is_blocking_review else q_rep.review_reasons)
            )
            effective_msgs = (
                fail_msgs
                if q_rep.quality_status == "FAIL"
                else (blocking_review_msgs if is_blocking_review else warn_msgs)
            )

            quality_info = {
                "status": q_rep.quality_status.lower(),
                "reasons": effective_reasons,
                "reason_messages": effective_msgs,
                "warnings": warn_msgs,
                "blur_score": round(float(q_rep.blur_score), 2),
                "brightness": round(float(q_rep.brightness), 2),
                "face_area_ratio": round(float(q_rep.face_area_ratio), 4),
                "left_right_luma_diff": round(float(q_rep.left_right_luma_diff), 2),
                "shadow_side_ratio": round(float(q_rep.shadow_side_ratio), 4),
                "color_cast_a": round(float(q_rep.color_cast_a), 2),
                "color_cast_b": round(float(q_rep.color_cast_b), 2),
                "face_complete": bool(q_rep.face_complete),
                "face_clipped_ratio": round(float(q_rep.face_clipped_ratio), 4),
                "missing_face_parts": list(q_rep.missing_face_parts),
            }

            # Explicit stop conditions BEFORE calling ANY classification model
            if det.face_count == 0:
                return self._reject_response(
                    status="no_face",
                    message=REASON_MESSAGES_ID["no_face"],
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )
            if det.face_count > 1:
                return self._reject_response(
                    status="multi_face",
                    message=REASON_MESSAGES_ID["multi_face"],
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )
            if orient_res.orientation_status == "uncertain":
                return self._reject_response(
                    status="orientation_uncertain",
                    message=REASON_MESSAGES_ID["orientation_uncertain"],
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )
            if q_rep.quality_status == "FAIL" or is_blocking_review:
                primary_msg = (
                    effective_msgs[0]
                    if effective_msgs
                    else "Kualitas foto belum memenuhi syarat analisis."
                )
                return self._reject_response(
                    status="quality_failed",
                    message=primary_msg,
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )

            # 3. Pre-inference Extraction Gate: Skin ROI & Face Crop MUST BOTH succeed before calling models
            roi_res = self.skin_roi_extractor.extract(orient_res, build_tile=False)
            if not roi_res.is_usable:
                return self._reject_response(
                    status="skin_roi_invalid",
                    message=REASON_MESSAGES_ID["skin_roi_invalid"],
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )

            crop_res = self.face_cropper.extract(orient_res)
            if not crop_res.success or crop_res.crop_bgr is None:
                return self._reject_response(
                    status="face_crop_failed",
                    message="Area wajah tidak dapat diproses untuk analisis warna personal. Silakan ambil foto ulang.",
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )

            # 4, 5 & 6. Skin Tone + Undertone + Personal Color via Google Gemini Vision API
            # Production uses 1 combined structured multimodal request with independent validation
            # and limited exponential-backoff retry. Local models are NOT called in production.
            should_use_combined = (
                self.use_combined_gemini_request
                and self.combined_gemini_service is not None
                and self.undertone_service is self._default_ut_service
                and self.personal_color_service is self._default_pc_service
            )
            if should_use_combined:
                try:
                    st_res, undertone_res, pc_res = (
                        self.combined_gemini_service.analyze_face_bgr(crop_res.crop_bgr)
                    )
                except Exception:
                    model_name = self.combined_gemini_service.model_name
                    st_res = {
                        "status": "unavailable",
                        "label": None,
                        "confidence": None,
                        "confidence_level": None,
                        "probabilities": None,
                        "explanation": "Analisis Skin Tone sementara tidak tersedia.",
                        "quality_concern": [],
                        "recommendation": "",
                        "provider": "gemini",
                        "model": model_name,
                        "model_id": f"gemini:{model_name}",
                        "error_code": "unexpected_error",
                        "latency_ms": None,
                    }
                    undertone_res = {
                        "status": "unavailable",
                        "label": None,
                        "confidence": None,
                        "explanation": "Analisis Undertone sementara tidak tersedia.",
                        "quality_concern": [],
                        "recommendation": "",
                        "provider": "gemini",
                        "model": model_name,
                        "error_code": "unexpected_error",
                        "latency_ms": None,
                    }
                    pc_res = {
                        "status": "unavailable",
                        "label": None,
                        "confidence": None,
                        "confidence_level": None,
                        "probabilities": None,
                        "attributes": None,
                        "explanation": "Analisis Personal Color sementara tidak tersedia.",
                        "quality_concern": [],
                        "recommendation": "",
                        "provider": "gemini",
                        "model": model_name,
                        "model_id": f"gemini:{model_name}",
                        "error_code": "unexpected_error",
                        "latency_ms": None,
                    }
            else:
                model_name = self.personal_color_service.model_name
                st_res = {
                    "status": "unavailable",
                    "label": None,
                    "confidence": None,
                    "confidence_level": None,
                    "probabilities": None,
                    "explanation": "Analisis Skin Tone menggunakan layanan Gemini gabungan.",
                    "quality_concern": [],
                    "recommendation": "",
                    "provider": "gemini",
                    "model": model_name,
                    "model_id": f"gemini:{model_name}",
                    "error_code": "service_not_configured",
                    "latency_ms": None,
                }
                try:
                    undertone_res = self.undertone_service.analyze_face_bgr(crop_res.crop_bgr)
                except Exception:
                    undertone_res = {
                        "status": "unavailable",
                        "label": None,
                        "confidence": None,
                        "explanation": "Analisis Undertone sementara tidak tersedia.",
                        "quality_concern": [],
                        "recommendation": "",
                        "provider": "gemini",
                        "model": self.undertone_service.model_name,
                        "error_code": "unexpected_error",
                        "latency_ms": None,
                    }

                try:
                    pc_res = self.personal_color_service.analyze_face_bgr(crop_res.crop_bgr)
                except Exception:
                    pc_res = {
                        "status": "unavailable",
                        "label": None,
                        "confidence": None,
                        "confidence_level": None,
                        "probabilities": None,
                        "attributes": None,
                        "explanation": "Analisis Personal Color sementara tidak tersedia.",
                        "quality_concern": [],
                        "recommendation": "",
                        "provider": "gemini",
                        "model": self.personal_color_service.model_name,
                        "model_id": f"gemini:{self.personal_color_service.model_name}",
                        "error_code": "unexpected_error",
                        "latency_ms": None,
                    }

            # Attach visual Skin ROI swatch metadata (hex/roi_status/valid_zones) for Flutter UI
            # without altering the Gemini-produced Skin Tone classification label.
            st_res = {
                **st_res,
                "hex": roi_res.hex_str,
                "roi_status": roi_res.skin_roi_status,
                "valid_zones": int(roi_res.valid_zone_count),
            }

            all_unavailable = (
                st_res.get("status") == "unavailable"
                and undertone_res.get("status") == "unavailable"
                and pc_res.get("status") == "unavailable"
            )
            if all_unavailable:
                err_code = (
                    st_res.get("error_code")
                    or undertone_res.get("error_code")
                    or pc_res.get("error_code")
                    or "gemini_unavailable"
                )
                return {
                    "success": False,
                    "status": "gemini_unavailable",
                    "error_code": err_code,
                    "model_status": MODEL_STATUS_TAG,
                    "message": (
                        st_res.get("explanation")
                        or "Layanan analisis AI (Gemini) sementara tidak tersedia. Silakan coba lagi beberapa saat lagi."
                    ),
                    "face_detection": face_info,
                    "orientation": orient_info,
                    "image_quality": quality_info,
                    "quality_warning": warn_msgs,
                    "skin_tone": st_res,
                    "personal_color": pc_res,
                    "undertone": undertone_res,
                }

            return {
                "success": True,
                "status": "completed",
                "model_status": MODEL_STATUS_TAG,
                "message": "Analisis berhasil dilakukan.",
                "face_detection": face_info,
                "orientation": orient_info,
                "image_quality": quality_info,
                "quality_warning": warn_msgs,
                "skin_tone": st_res,
                "personal_color": pc_res,
                "undertone": undertone_res,
            }
        except Exception as exc:
            return self._reject_response(
                status="inference_error",
                message=f"Terjadi kegagalan saat menjalankan inference: {type(exc).__name__}: {exc}",
                face_info={"detected": False, "face_count": 0, "detection_status": "error"},
            )
