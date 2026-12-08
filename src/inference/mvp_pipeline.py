"""Single Image MVP Inference Engine (`src/inference/mvp_pipeline.py`).

Connects Stage 2 preprocessing modules (unmodified) with official checkpoints:
- Face Detection & Orientation: Stage 2 YuNet (`FaceDetector`, `OrientationCanonicalizer`)
- Quality Gate: Stage 2 (`QualityChecker`)
- Face Crop (256x256 contextual): Stage 2 (`FaceCropper`)
- Skin ROI (4-zone): Stage 2 (`SkinROIExtractor`)
- Skin Tone (Stage 3A official): `models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl`
- Personal Color (Stage 3B official): `models/baseline/personal_color/personal_color_mobilenet_baseline.pth`
- Undertone: STRICTLY DEFERRED (`{"status": "deferred", "label": None}`).

Governance guarantees:
- Zero fallback / dummy predictions when face detection, quality gate, or inference fails.
- Model status tagged as `EXPERIMENTAL MVP — PENDING FINAL VALIDATION`.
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
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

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

SKINTONE_MODEL_PATH = (
    MODELS_DIR / "baseline" / "skintone" / "skintone_hist_gradient_boosting_baseline.pkl"
)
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
    ) -> None:
        self.skintone_model_path = Path(skintone_model_path)
        self.personal_color_model_path = Path(personal_color_model_path)

        # Stage 2 preprocessing modules (unmodified)
        cfg = DEFAULT_PREPROCESSING_CONFIG
        self.face_detector = FaceDetector(cfg.face_detector)
        self.orientation = OrientationCanonicalizer(self.face_detector, cfg.orientation)
        self.quality_checker = QualityChecker(cfg.quality_gate)
        self.face_cropper = FaceCropper(cfg.face_crop)
        self.skin_roi_extractor = SkinROIExtractor(cfg.skin_roi)

        # Load official Stage 3A Skin Tone checkpoint
        if not self.skintone_model_path.is_file():
            raise FileNotFoundError(f"Official Stage 3A checkpoint not found: {self.skintone_model_path}")
        st_bundle = joblib.load(self.skintone_model_path)
        self.skintone_estimator = st_bundle["estimator"]
        self.skintone_classes: list[str] = list(st_bundle["classes"])
        self.skintone_feature_columns: list[str] = list(st_bundle["feature_columns"])
        self.skintone_experiment_id: str = str(st_bundle.get("experiment_id", "stage3a_hgb"))

        # Load official Stage 3B Personal Color checkpoint
        if not self.personal_color_model_path.is_file():
            raise FileNotFoundError(f"Official Stage 3B checkpoint not found: {self.personal_color_model_path}")
        pc_bundle = torch.load(self.personal_color_model_path, map_location="cpu", weights_only=False)
        self.pc_classes: list[str] = list(pc_bundle["classes"])
        self.pc_image_size: int = int(pc_bundle["image_size"])
        self.pc_norm: dict[str, list[float]] = pc_bundle["normalization"]
        self.pc_experiment_id: str = str(pc_bundle.get("experiment_id", "stage3b_mobilenet_v3_small"))

        net = models.mobilenet_v3_small(weights=None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(self.pc_classes))
        net.load_state_dict(pc_bundle["state_dict"], strict=True)
        net.eval()
        self.pc_model: nn.Module = net

        self.pc_transform = transforms.Compose(
            [
                transforms.Resize((self.pc_image_size, self.pc_image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.pc_norm["mean"], std=self.pc_norm["std"]),
            ]
        )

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
            "undertone": {"status": "deferred", "label": None},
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

            # 4. Stage 3A Skin Tone Inference (27 features)
            roi_flat = roi_res.flat_feature_dict()
            x_st = _build_skintone_feature_vector(roi_flat, self.skintone_feature_columns)
            st_probs_raw = self.skintone_estimator.predict_proba(x_st)[0]
            est_classes = [str(c) for c in self.skintone_estimator.classes_]
            st_prob_map = {
                cls_name: round(float(st_probs_raw[est_classes.index(cls_name)]), 4)
                for cls_name in self.skintone_classes
                if cls_name in est_classes
            }
            st_label = max(st_prob_map, key=st_prob_map.get)
            st_conf = st_prob_map[st_label]

            # 5. Stage 3B Personal Color Inference (256x256 contextual crop)
            crop_rgb = cv2.cvtColor(crop_res.crop_bgr, cv2.COLOR_BGR2RGB)
            crop_pil = Image.fromarray(crop_rgb, mode="RGB")
            x_pc = self.pc_transform(crop_pil).unsqueeze(0)
            with torch.no_grad():
                logits = self.pc_model(x_pc)
                pc_probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            if not np.isfinite(pc_probs).all():
                raise RuntimeError("Personal Color model returned non-finite probabilities.")

            pc_prob_map = {
                self.pc_classes[i]: round(float(pc_probs[i]), 4)
                for i in range(len(self.pc_classes))
            }
            pc_idx = int(np.argmax(pc_probs))
            pc_label = self.pc_classes[pc_idx]
            pc_conf = round(float(pc_probs[pc_idx]), 4)

            return {
                "success": True,
                "status": "completed",
                "model_status": MODEL_STATUS_TAG,
                "message": "Analisis berhasil dilakukan.",
                "face_detection": face_info,
                "orientation": orient_info,
                "image_quality": quality_info,
                "quality_warning": warn_msgs,
                "skin_tone": {
                    "label": st_label,
                    "confidence": st_conf,
                    "probabilities": st_prob_map,
                    "hex": roi_res.hex_str,
                    "roi_status": roi_res.skin_roi_status,
                    "valid_zones": int(roi_res.valid_zone_count),
                    "model_id": self.skintone_experiment_id,
                },
                "personal_color": {
                    "label": pc_label,
                    "confidence": pc_conf,
                    "probabilities": pc_prob_map,
                    "model_id": self.pc_experiment_id,
                },
                "undertone": {
                    "status": "deferred",
                    "label": None,
                },
            }
        except Exception as exc:
            return self._reject_response(
                status="inference_error",
                message=f"Terjadi kegagalan saat menjalankan inference: {type(exc).__name__}: {exc}",
                face_info={"detected": False, "face_count": 0, "detection_status": "error"},
            )
