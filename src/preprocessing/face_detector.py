"""Face Detection Module for Stage 2 Preprocessing (`src/preprocessing/face_detector.py`).

Responsibilities:
- Detect human faces and 5-point landmarks using YuNet (`cv2.FaceDetectorYN`), with Haar fallback.
- Return bounding boxes, confidence scores, landmarks, and total valid face count.
- Select `primary_face` ONLY when there is unambiguously a single valid face (`face_count == 1`).
- Never silently pick one face when multiple valid faces are present (`detection_status = 'multi_face'`).
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..project_paths import PROJECT_ROOT
from .config import DEFAULT_PREPROCESSING_CONFIG, FaceDetectorConfig

cv2.setNumThreads(1)


@dataclass(frozen=True)
class DetectedFace:
    """Single detected face in original image pixel coordinates."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h) clamped to image bounds
    raw_bbox: tuple[float, float, float, float]
    confidence: float
    area_ratio: float
    landmarks: dict[str, tuple[float, float]]  # right_eye, left_eye, nose_tip, right_mouth, left_mouth
    roll_deg: float
    anatomical_upright: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 4),
            "area_ratio": round(self.area_ratio, 4),
            "roll_deg": round(self.roll_deg, 2),
            "anatomical_upright": self.anatomical_upright,
            "landmarks": {
                k: [round(pt[0], 2), round(pt[1], 2)]
                for k, pt in self.landmarks.items()
            },
        }


@dataclass
class FaceDetectionResult:
    """Structured output of `FaceDetector.detect()`."""

    face_count: int
    bbox: tuple[int, int, int, int] | None
    confidence: float
    face_area_ratio: float
    detection_status: str  # 'single_face' | 'no_face' | 'multi_face' | 'low_confidence' | 'invalid_image'
    primary_face: DetectedFace | None = None
    all_faces: list[DetectedFace] = field(default_factory=list)
    used_padded_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_count": self.face_count,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "confidence": round(self.confidence, 4),
            "face_area_ratio": round(self.face_area_ratio, 4),
            "detection_status": self.detection_status,
            "used_padded_fallback": self.used_padded_fallback,
            "all_faces": [f.to_dict() for f in self.all_faces],
        }


class FaceDetector:
    """Thread-safe face detector wrapper around OpenCV YuNet (`FaceDetectorYN`)."""

    def __init__(self, config: FaceDetectorConfig | None = None) -> None:
        self.config = config or DEFAULT_PREPROCESSING_CONFIG.face_detector
        self._local = threading.local()
        self._model_path = self._resolve_yunet_model_path()

    def _resolve_yunet_model_path(self) -> Path:
        """Resolve YuNet ONNX path portably for both local `.venv` and cloud containers."""
        env_override = os.getenv("YUNET_MODEL_PATH", "").strip()
        if env_override:
            env_path = Path(env_override)
            if env_path.is_file():
                return env_path

        portable_model_path = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
        if portable_model_path.is_file():
            return portable_model_path

        return PROJECT_ROOT / self.config.yunet_cache_relpath

    def _get_backend(self):
        if not hasattr(self._local, "ready"):
            if self._model_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
                self._local.yunet = cv2.FaceDetectorYN.create(
                    str(self._model_path),
                    "",
                    self.config.input_size,
                    self.config.raw_score_threshold,
                    self.config.nms_threshold,
                    self.config.top_k,
                )
            else:
                self._local.yunet = None

            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
                haar_xml = os.path.join(
                    cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
                )
                self._local.haar = cv2.CascadeClassifier(haar_xml)
            else:
                self._local.haar = None
            self._local.ready = True
        return self._local.yunet, self._local.haar

    def _run_raw_inference(
        self,
        bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ) -> list[DetectedFace]:
        yunet, haar = self._get_backend()
        proc_h, proc_w = bgr.shape[:2]
        in_w, in_h = self.config.input_size
        resized = cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        sx = float(proc_w) / float(in_w)
        sy = float(proc_h) / float(in_h)

        candidates: list[DetectedFace] = []
        img_area = float(max(1, orig_w * orig_h))

        if yunet is not None:
            yunet.setInputSize((in_w, in_h))
            _, dets = yunet.detect(resized)
            if dets is not None:
                for row in dets:
                    rx = float(row[0]) * sx - offset_x
                    ry = float(row[1]) * sy - offset_y
                    rw = float(row[2]) * sx
                    rh = float(row[3]) * sy
                    score = float(row[14])

                    x1 = int(round(max(0.0, min(float(orig_w - 1), rx))))
                    y1 = int(round(max(0.0, min(float(orig_h - 1), ry))))
                    x2 = int(round(max(0.0, min(float(orig_w), rx + rw))))
                    y2 = int(round(max(0.0, min(float(orig_h), ry + rh))))
                    cw = max(0, x2 - x1)
                    ch = max(0, y2 - y1)
                    if cw < 8 or ch < 8:
                        continue

                    re_pt = (float(row[4]) * sx - offset_x, float(row[5]) * sy - offset_y)
                    le_pt = (float(row[6]) * sx - offset_x, float(row[7]) * sy - offset_y)
                    nt_pt = (float(row[8]) * sx - offset_x, float(row[9]) * sy - offset_y)
                    rm_pt = (float(row[10]) * sx - offset_x, float(row[11]) * sy - offset_y)
                    lm_pt = (float(row[12]) * sx - offset_x, float(row[13]) * sy - offset_y)

                    eye_cx = 0.5 * (re_pt[0] + le_pt[0])
                    eye_cy = 0.5 * (re_pt[1] + le_pt[1])
                    mouth_cx = 0.5 * (rm_pt[0] + lm_pt[0])
                    mouth_cy = 0.5 * (rm_pt[1] + lm_pt[1])

                    ev_x, ev_y = (le_pt[0] - re_pt[0]), (le_pt[1] - re_pt[1])
                    mv_x, mv_y = (mouth_cx - eye_cx), (mouth_cy - eye_cy)
                    ev_norm = max(1e-4, math.hypot(ev_x, ev_y))
                    mv_norm = max(1e-4, math.hypot(mv_x, mv_y))
                    # Cosine between eye-line and eye-to-mouth axis (near 0 for true T-shaped upright face)
                    t_ortho_cos = abs((ev_x * mv_x + ev_y * mv_y) / (ev_norm * mv_norm))

                    roll_deg = math.degrees(math.atan2(ev_y, ev_x))
                    # Anatomically upright check: mouth downward from eyes, viewer-right eye > viewer-left eye,
                    # and T-axis approximately orthogonal (allows profile yaw up to cos <= 0.65).
                    anatomical_upright = (
                        (mouth_cy > eye_cy + 0.10 * ch)
                        and (nt_pt[1] > eye_cy - 0.04 * ch)
                        and (le_pt[0] > re_pt[0])
                        and (t_ortho_cos <= 0.65)
                    )

                    area_ratio = float(cw * ch) / img_area
                    candidates.append(
                        DetectedFace(
                            bbox=(x1, y1, cw, ch),
                            raw_bbox=(rx, ry, rw, rh),
                            confidence=score,
                            area_ratio=area_ratio,
                            landmarks={
                                "right_eye": re_pt,
                                "left_eye": le_pt,
                                "nose_tip": nt_pt,
                                "right_mouth": rm_pt,
                                "left_mouth": lm_pt,
                            },
                            roll_deg=roll_deg,
                            anatomical_upright=anatomical_upright,
                        )
                    )
        else:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            rects = haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32)
            )
            for hx, hy, hw, hh in rects:
                rx = float(hx) * sx - offset_x
                ry = float(hy) * sy - offset_y
                rw = float(hw) * sx
                rh = float(hh) * sy
                x1 = int(round(max(0.0, min(float(orig_w - 1), rx))))
                y1 = int(round(max(0.0, min(float(orig_h - 1), ry))))
                x2 = int(round(max(0.0, min(float(orig_w), rx + rw))))
                y2 = int(round(max(0.0, min(float(orig_h), ry + rh))))
                cw, ch = max(0, x2 - x1), max(0, y2 - y1)
                if cw < 8 or ch < 8:
                    continue
                landmarks = {
                    "right_eye": (x1 + 0.32 * cw, y1 + 0.36 * ch),
                    "left_eye": (x1 + 0.68 * cw, y1 + 0.36 * ch),
                    "nose_tip": (x1 + 0.50 * cw, y1 + 0.56 * ch),
                    "right_mouth": (x1 + 0.36 * cw, y1 + 0.76 * ch),
                    "left_mouth": (x1 + 0.64 * cw, y1 + 0.76 * ch),
                }
                candidates.append(
                    DetectedFace(
                        bbox=(x1, y1, cw, ch),
                        raw_bbox=(rx, ry, rw, rh),
                        confidence=0.78,
                        area_ratio=float(cw * ch) / img_area,
                        landmarks=landmarks,
                        roll_deg=0.0,
                        anatomical_upright=True,
                    )
                )

        candidates.sort(key=lambda f: (f.confidence, f.area_ratio), reverse=True)
        return candidates

    def detect(self, image_bgr: np.ndarray, allow_padding_fallback: bool = True) -> FaceDetectionResult:
        """Detect faces on a BGR numpy image.

        Never silently selects one face when multiple valid faces are detected.
        """
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[0] < 8 or image_bgr.shape[1] < 8:
            return FaceDetectionResult(
                face_count=0,
                bbox=None,
                confidence=0.0,
                face_area_ratio=0.0,
                detection_status="invalid_image",
            )

        h, w = image_bgr.shape[:2]
        raw_candidates = self._run_raw_inference(image_bgr, w, h)
        used_padded = False

        valid = self._filter_valid_faces(raw_candidates)

        # Fallback for pre-cropped tight faces (e.g., faces touching all 4 image edges)
        if (
            not valid
            and allow_padding_fallback
            and self.config.enable_tight_crop_padding_fallback
        ):
            pad_x = int(round(w * self.config.tight_crop_pad_ratio))
            pad_y = int(round(h * self.config.tight_crop_pad_ratio))
            padded = cv2.copyMakeBorder(
                image_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
            )
            padded_candidates = self._run_raw_inference(
                padded, w, h, offset_x=float(pad_x), offset_y=float(pad_y)
            )
            valid_padded = self._filter_valid_faces(padded_candidates)
            if valid_padded:
                raw_candidates = padded_candidates
                valid = valid_padded
                used_padded = True

        if not valid:
            best_raw_conf = raw_candidates[0].confidence if raw_candidates else 0.0
            status = "low_confidence" if best_raw_conf >= self.config.raw_score_threshold else "no_face"
            return FaceDetectionResult(
                face_count=0,
                bbox=None,
                confidence=best_raw_conf,
                face_area_ratio=0.0,
                detection_status=status,
                primary_face=None,
                all_faces=raw_candidates,
                used_padded_fallback=used_padded,
            )

        if len(valid) == 1:
            main = valid[0]
            return FaceDetectionResult(
                face_count=1,
                bbox=main.bbox,
                confidence=main.confidence,
                face_area_ratio=main.area_ratio,
                detection_status="single_face",
                primary_face=main,
                all_faces=valid,
                used_padded_fallback=used_padded,
            )

        # Multiple valid faces detected: record all of them, do NOT silently pick one!
        top_conf = max(f.confidence for f in valid)
        top_area = max(f.area_ratio for f in valid)
        return FaceDetectionResult(
            face_count=len(valid),
            bbox=None,
            confidence=top_conf,
            face_area_ratio=top_area,
            detection_status="multi_face",
            primary_face=None,
            all_faces=valid,
            used_padded_fallback=used_padded,
        )

    def _filter_valid_faces(self, candidates: list[DetectedFace]) -> list[DetectedFace]:
        strong = [
            f
            for f in candidates
            if f.confidence >= self.config.valid_face_min_confidence
            and f.area_ratio >= self.config.min_face_area_ratio
        ]
        if len(strong) <= 1:
            return strong

        # Sort by area * confidence to check whether secondary detections are genuine faces
        # vs tiny background false positives (<12% of main face area)
        strong_sorted = sorted(
            strong, key=lambda f: f.area_ratio * f.confidence, reverse=True
        )
        lead_area = strong_sorted[0].area_ratio
        filtered = [strong_sorted[0]]
        for cand in strong_sorted[1:]:
            if (
                cand.area_ratio >= lead_area * self.config.secondary_face_min_rel_area
                and cand.confidence >= self.config.secondary_face_min_confidence
            ):
                filtered.append(cand)
        return filtered
