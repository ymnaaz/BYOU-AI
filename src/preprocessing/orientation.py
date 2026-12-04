"""Orientation Canonicalization Module (`src/preprocessing/orientation.py`).

Uses multi-angle face and landmark detection (not EXIF alone) to normalize rotated
and upside-down images into canonical upright orientation:
- upright (`none`)
- rotate 90° CW (`rotate_90_cw`)
- rotate 90° CCW (`rotate_90_ccw`)
- rotate 180° (`rotate_180`)

If no cardinal angle yields a confident anatomically upright face (or if two angles
tie within the ambiguity margin), marks `orientation_status = 'uncertain'` and makes
zero assumptions (returns the unrotated image untouched).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import DEFAULT_PREPROCESSING_CONFIG, OrientationConfig
from .face_detector import DetectedFace, FaceDetectionResult, FaceDetector


@dataclass
class OrientationResult:
    """Output of `OrientationCanonicalizer.canonicalize()`."""

    corrected_bgr: np.ndarray
    face_detection: FaceDetectionResult
    original_orientation: str      # 'upright' | 'rotated_90_ccw' | 'rotated_90_cw' | 'upside_down' | 'uncertain'
    corrected_orientation: str     # 'upright' | 'uncertain'
    correction_applied: str        # 'none' | 'rotate_90_cw' | 'rotate_90_ccw' | 'rotate_180' | 'exif_transpose+...'
    orientation_status: str        # 'upright' | 'corrected' | 'uncertain'
    exif_transposed: bool = False
    winner_score: float = 0.0
    runner_up_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_orientation": self.original_orientation,
            "corrected_orientation": self.corrected_orientation,
            "correction_applied": self.correction_applied,
            "orientation_status": self.orientation_status,
            "exif_transposed": self.exif_transposed,
            "winner_score": round(self.winner_score, 4),
            "runner_up_score": round(self.runner_up_score, 4),
        }


def load_bgr_with_exif_check(image_path: str) -> tuple[np.ndarray | None, bool, str]:
    """Read image via PIL, apply lossless EXIF orientation if present, and return BGR array."""
    try:
        with Image.open(image_path) as im_verify:
            im_verify.verify()
        with Image.open(image_path) as im:
            exif = im.getexif()
            exif_tag = int(exif.get(274, 1)) if exif else 1
            exif_applied = exif_tag != 1
            if exif_applied:
                im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, exif_applied, ""
    except Exception as exc:
        return None, False, f"{type(exc).__name__}: {exc}"


class OrientationCanonicalizer:
    """Evaluates cardinal rotations using FaceDetector + anatomical landmark geometry."""

    CARDINAL_CANDIDATES = (
        # (correction_name, cv2_rotate_code_or_None, inferred_original_orientation)
        ("none", None, "upright"),
        ("rotate_90_cw", cv2.ROTATE_90_CLOCKWISE, "rotated_90_ccw"),
        ("rotate_180", cv2.ROTATE_180, "upside_down"),
        ("rotate_90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE, "rotated_90_cw"),
    )

    def __init__(
        self,
        detector: FaceDetector,
        config: OrientationConfig | None = None,
    ) -> None:
        self.detector = detector
        self.config = config or DEFAULT_PREPROCESSING_CONFIG.orientation

    def _lead_face(self, det: FaceDetectionResult) -> DetectedFace | None:
        if det.primary_face is not None:
            return det.primary_face
        if det.all_faces:
            return det.all_faces[0]
        return None

    def _score_candidate(self, det: FaceDetectionResult) -> float:
        lead = self._lead_face(det)
        if lead is None or det.face_count == 0:
            return 0.0
        if not lead.anatomical_upright:
            return 0.0
        if abs(lead.roll_deg) > self.config.max_uncertain_abs_roll_deg:
            return 0.0
        # Slight preference for smaller roll angle among anatomically upright views
        roll_penalty = min(0.05, (abs(lead.roll_deg) / 90.0) * 0.05)
        return max(0.0, lead.confidence - roll_penalty)

    def canonicalize(
        self, image_bgr: np.ndarray, exif_transposed: bool = False
    ) -> OrientationResult:
        """Determine true face orientation and rotate into upright frame when confident."""
        det_0 = self.detector.detect(image_bgr, allow_padding_fallback=True)
        lead_0 = self._lead_face(det_0)

        # Fast-path: unambiguously upright with strong confidence and normal roll
        if (
            det_0.face_count >= 1
            and lead_0 is not None
            and lead_0.anatomical_upright
            and lead_0.confidence >= self.config.probe_trigger_confidence
            and abs(lead_0.roll_deg) <= self.config.probe_trigger_abs_roll_deg
        ):
            corr_label = "exif_transpose" if exif_transposed else "none"
            status_label = "corrected" if exif_transposed else "upright"
            orig_label = "exif_rotated" if exif_transposed else "upright"
            return OrientationResult(
                corrected_bgr=image_bgr,
                face_detection=det_0,
                original_orientation=orig_label,
                corrected_orientation="upright",
                correction_applied=corr_label,
                orientation_status=status_label,
                exif_transposed=exif_transposed,
                winner_score=lead_0.confidence,
                runner_up_score=0.0,
            )

        # Full 4-cardinal probe
        evaluated: list[tuple[float, str, np.ndarray, FaceDetectionResult, str]] = []
        score_0 = self._score_candidate(det_0)
        evaluated.append((score_0, "none", image_bgr, det_0, "upright"))

        for corr_name, rot_code, orig_orient in self.CARDINAL_CANDIDATES[1:]:
            rot_img = cv2.rotate(image_bgr, rot_code)
            det_r = self.detector.detect(rot_img, allow_padding_fallback=False)
            sc_r = self._score_candidate(det_r)
            evaluated.append((sc_r, corr_name, rot_img, det_r, orig_orient))

        evaluated.sort(key=lambda item: item[0], reverse=True)
        win_score, win_corr, win_bgr, win_det, win_orig = evaluated[0]
        runner_score = evaluated[1][0]

        # Uncertain if best view fails confidence threshold or ties closely with another angle
        if win_score < self.config.min_confident_score or (
            runner_score >= self.config.min_confident_score
            and (win_score - runner_score) < self.config.min_winner_margin
        ):
            return OrientationResult(
                corrected_bgr=image_bgr,
                face_detection=det_0,
                original_orientation="uncertain",
                corrected_orientation="uncertain",
                correction_applied="none",
                orientation_status="uncertain",
                exif_transposed=exif_transposed,
                winner_score=win_score,
                runner_up_score=runner_score,
            )

        if win_corr == "none":
            corr_applied = "exif_transpose" if exif_transposed else "none"
            status = "corrected" if exif_transposed else "upright"
            orig_o = "exif_rotated" if exif_transposed else "upright"
        else:
            corr_applied = (
                f"exif_transpose+{win_corr}" if exif_transposed else win_corr
            )
            status = "corrected"
            orig_o = win_orig

        return OrientationResult(
            corrected_bgr=win_bgr,
            face_detection=win_det,
            original_orientation=orig_o,
            corrected_orientation="upright",
            correction_applied=corr_applied,
            orientation_status=status,
            exif_transposed=exif_transposed,
            winner_score=win_score,
            runner_up_score=runner_score,
        )
