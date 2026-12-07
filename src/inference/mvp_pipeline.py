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
    "no_face": "Wajah tidak terdeteksi. Pastikan satu wajah terlihat jelas menghadap kamera.",
    "multi_face": "Terdeteksi lebih dari satu wajah. Gunakan foto dengan satu wajah saja.",
    "low_face_confidence_fail": "Wajah tidak terdeteksi dengan jelas. Perbaiki posisi wajah dan pencahayaan.",
    "orientation_uncertain": "Orientasi wajah tidak dapat dipastikan. Pastikan posisi kepala tegak.",
    "low_resolution_fail": "Resolusi foto terlalu rendah. Gunakan foto yang lebih tajam.",
    "blur_fail": "Foto terlalu buram. Tahan kamera dengan stabil dan pastikan fokus pada wajah.",
    "too_dark_fail": "Foto terlalu gelap. Pindah ke area dengan pencahayaan lebih terang dan merata.",
    "too_bright_fail": "Foto terlalu terang (overexposed). Hindari cahaya langsung yang menyilaukan wajah.",
    "dark_clip_fail": "Area wajah terlalu gelap/tertutup bayangan berat.",
    "bright_clip_fail": "Area wajah terlalu terang sehingga warna kulit tidak terbaca.",
    "face_too_small_fail": "Wajah terlalu kecil di dalam foto. Dekatkan kamera ke wajah.",
    "black_border_fail": "Foto memiliki bingkai hitam berlebihan.",
    "watermark_on_face_fail": "Terdapat teks atau watermark menutupi area wajah.",
    "watermark_heavy_fail": "Terdapat watermark berat pada gambar.",
    "corrupt_or_unreadable": "File gambar rusak atau tidak dapat dibaca.",
    # Review warnings (non-blocking)
    "low_resolution": "Resolusi foto agak rendah; hasil mungkin kurang stabil.",
    "blur_review": "Foto sedikit buram; disarankan mengambil foto lebih tajam.",
    "too_dark_review": "Pencahayaan agak gelap.",
    "too_bright_review": "Pencahayaan agak terang.",
    "dark_clip_review": "Sebagian area wajah cukup gelap.",
    "bright_clip_review": "Sebagian area wajah cukup terang.",
    "face_too_small_review": "Ukuran wajah agak kecil pada frame.",
    "low_face_confidence_review": "Keyakinan deteksi wajah sedang.",
    "extreme_tight_crop": "Crop wajah terlalu ketat.",
    "black_border_review": "Terdapat sedikit bingkai hitam pada tepi gambar.",
    "watermark_review": "Terdeteksi potensi teks/watermark pada sudut gambar.",
    "residual_roll_review": "Posisi kepala sedikit miring.",
}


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

            # 2. Quality Gate (Stage 2)
            q_rep = self.quality_checker.evaluate(orient_res, is_pre_cropped_dataset=False)
            fail_msgs = [REASON_MESSAGES_ID.get(r, r) for r in q_rep.fail_reasons]
            warn_msgs = [REASON_MESSAGES_ID.get(r, r) for r in q_rep.review_reasons]
            quality_info = {
                "status": q_rep.quality_status.lower(),
                "reasons": q_rep.fail_reasons if q_rep.quality_status == "FAIL" else q_rep.review_reasons,
                "reason_messages": fail_msgs if q_rep.quality_status == "FAIL" else warn_msgs,
                "warnings": warn_msgs,
                "blur_score": round(float(q_rep.blur_score), 2),
                "brightness": round(float(q_rep.brightness), 2),
                "face_area_ratio": round(float(q_rep.face_area_ratio), 4),
            }

            # Explicit stop conditions (NO fallback, NO fabricated predictions)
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
            if q_rep.quality_status == "FAIL":
                primary_msg = fail_msgs[0] if fail_msgs else "Kualitas foto tidak memenuhi syarat analisis."
                return self._reject_response(
                    status="quality_failed",
                    message=primary_msg,
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )

            # 3. Skin ROI Extraction -> 27 Features -> Stage 3A Skin Tone Inference
            roi_res = self.skin_roi_extractor.extract(orient_res, build_tile=False)
            if not roi_res.is_usable:
                return self._reject_response(
                    status="skin_roi_invalid",
                    message="Area kulit wajah tidak cukup terlihat untuk analisis warna kulit. Pastikan pencahayaan merata dan wajah tidak tertutup.",
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )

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

            # 4. Contextual Face Crop (256x256) -> Stage 3B Personal Color Inference
            crop_res = self.face_cropper.extract(orient_res)
            if not crop_res.success or crop_res.crop_bgr is None:
                return self._reject_response(
                    status="face_crop_failed",
                    message=f"Gagal memotong area wajah ({crop_res.crop_status}).",
                    face_info=face_info,
                    orientation_info=orient_info,
                    quality_info=quality_info,
                )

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
