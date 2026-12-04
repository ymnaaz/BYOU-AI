"""Contextual Face Crop & Alignment Module for Personal Color (`src/preprocessing/face_crop.py`).

Designed specifically for Personal Color Analysis:
- Preserves facial skin, eyes, eyebrows, hairline, and surrounding hair context
  (never crops tightly to bare skin only).
- Applies gentle eye-line roll alignment when head roll is moderate.
- Refuses to fabricate crops when `no_face`, `multi_face`, or `orientation_uncertain`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_PREPROCESSING_CONFIG, FaceCropConfig
from .face_detector import DetectedFace
from .orientation import OrientationResult


@dataclass
class FaceCropResult:
    """Result of contextual Personal Color face cropping."""

    success: bool
    crop_status: str  # 'ok' | 'failed_no_face' | 'failed_multi_face' | 'failed_orientation_uncertain' | 'failed_invalid_box'
    crop_bgr: np.ndarray | None
    crop_box_xywh: tuple[int, int, int, int] | None
    roll_aligned_deg: float = 0.0
    eyes_and_brows_preserved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "crop_status": self.crop_status,
            "crop_box_xywh": list(self.crop_box_xywh) if self.crop_box_xywh else None,
            "roll_aligned_deg": round(self.roll_aligned_deg, 2),
            "eyes_and_brows_preserved": self.eyes_and_brows_preserved,
        }


def align_image_and_face(
    bgr: np.ndarray, face: DetectedFace, max_align_deg: float
) -> tuple[np.ndarray, tuple[int, int, int, int], dict[str, tuple[float, float]], float]:
    """Rotate image gently around eye midpoint so eye line is horizontal."""
    roll = face.roll_deg
    if abs(roll) < 1.5 or abs(roll) > max_align_deg:
        return bgr, face.bbox, dict(face.landmarks), 0.0

    h, w = bgr.shape[:2]
    re_pt = face.landmarks["right_eye"]
    le_pt = face.landmarks["left_eye"]
    center = (0.5 * (re_pt[0] + le_pt[0]), 0.5 * (re_pt[1] + le_pt[1]))

    # In OpenCV getRotationMatrix2D, positive angle rotates counter-clockwise,
    # which cancels positive clockwise roll (dy > 0 when left_eye is lower than right_eye).
    rot_mat = cv2.getRotationMatrix2D(center, roll, 1.0)
    aligned = cv2.warpAffine(
        bgr,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    def _transform_pt(pt: tuple[float, float]) -> tuple[float, float]:
        nx = rot_mat[0, 0] * pt[0] + rot_mat[0, 1] * pt[1] + rot_mat[0, 2]
        ny = rot_mat[1, 0] * pt[0] + rot_mat[1, 1] * pt[1] + rot_mat[1, 2]
        return (float(nx), float(ny))

    new_lms = {k: _transform_pt(pt) for k, pt in face.landmarks.items()}

    fx, fy, fw, fh = face.bbox
    corners = [
        _transform_pt((float(fx), float(fy))),
        _transform_pt((float(fx + fw), float(fy))),
        _transform_pt((float(fx), float(fy + fh))),
        _transform_pt((float(fx + fw), float(fy + fh))),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    nx1 = int(round(max(0.0, min(float(w - 2), min(xs)))))
    ny1 = int(round(max(0.0, min(float(h - 2), min(ys)))))
    nx2 = int(round(max(float(nx1 + 1), min(float(w), max(xs)))))
    ny2 = int(round(max(float(ny1 + 1), min(float(h), max(ys)))))
    return aligned, (nx1, ny1, nx2 - nx1, ny2 - ny1), new_lms, roll


class FaceCropper:
    """Extracts square aspect-preserving contextual face+hair+eyes+brows crops."""

    def __init__(self, config: FaceCropConfig | None = None) -> None:
        self.config = config or DEFAULT_PREPROCESSING_CONFIG.face_crop

    def extract(self, orientation_result: OrientationResult) -> FaceCropResult:
        if orientation_result.orientation_status == "uncertain":
            return FaceCropResult(
                success=False,
                crop_status="failed_orientation_uncertain",
                crop_bgr=None,
                crop_box_xywh=None,
            )

        det = orientation_result.face_detection
        if det.face_count == 0:
            return FaceCropResult(
                success=False,
                crop_status="failed_no_face",
                crop_bgr=None,
                crop_box_xywh=None,
            )
        if det.face_count > 1 or det.primary_face is None:
            return FaceCropResult(
                success=False,
                crop_status="failed_multi_face",
                crop_bgr=None,
                crop_box_xywh=None,
            )

        bgr = orientation_result.corrected_bgr
        face = det.primary_face

        if self.config.enable_roll_alignment:
            work_bgr, (fx, fy, fw, fh), lms, applied_roll = align_image_and_face(
                bgr, face, self.config.max_alignment_deg
            )
        else:
            work_bgr = bgr
            fx, fy, fw, fh = face.bbox
            lms = face.landmarks
            applied_roll = 0.0

        h, w = work_bgr.shape[:2]
        if fw < 12 or fh < 12:
            return FaceCropResult(
                success=False,
                crop_status="failed_invalid_box",
                crop_bgr=None,
                crop_box_xywh=None,
            )

        # Expand asymmetrically to include forehead + eyebrows + upper/side hair + chin/neck context
        x1_des = fx - self.config.expand_left * fw
        x2_des = fx + fw + self.config.expand_right * fw
        y1_des = fy - self.config.expand_top * fh
        y2_des = fy + fh + self.config.expand_bottom * fh

        cx = 0.5 * (x1_des + x2_des)
        cy = 0.5 * (y1_des + y2_des)
        side = int(round(max(x2_des - x1_des, y2_des - y1_des)))
        side = min(side, w, h)
        if side < 16:
            return FaceCropResult(
                success=False,
                crop_status="failed_invalid_box",
                crop_bgr=None,
                crop_box_xywh=None,
            )

        # Shift-clamp square window inside canvas so aspect ratio remains 1:1 (zero distortion)
        sq_x1 = int(round(cx - 0.5 * side))
        sq_y1 = int(round(cy - 0.5 * side))
        sq_x1 = max(0, min(w - side, sq_x1))
        sq_y1 = max(0, min(h - side, sq_y1))
        sq_x2 = sq_x1 + side
        sq_y2 = sq_y1 + side

        patch = work_bgr[sq_y1:sq_y2, sq_x1:sq_x2]
        out_w, out_h = self.config.output_size
        interp = cv2.INTER_AREA if side >= out_w else cv2.INTER_LINEAR
        resized = cv2.resize(patch, (out_w, out_h), interpolation=interp)

        # Verify both eyes and eyebrow zone above eyes lie inside the crop window
        re_x, re_y = lms["right_eye"]
        le_x, le_y = lms["left_eye"]
        inter_eye = max(8.0, float(np.hypot(le_x - re_x, le_y - re_y)))
        brow_top_y = min(re_y, le_y) - 0.35 * inter_eye
        eyes_brows_in = (
            sq_x1 <= re_x <= sq_x2
            and sq_x1 <= le_x <= sq_x2
            and sq_y1 <= brow_top_y
            and max(re_y, le_y) <= sq_y2
        )

        return FaceCropResult(
            success=True,
            crop_status="ok",
            crop_bgr=resized,
            crop_box_xywh=(sq_x1, sq_y1, side, side),
            roll_aligned_deg=applied_roll,
            eyes_and_brows_preserved=bool(eyes_brows_in),
        )

    def save_crop(self, crop_bgr: np.ndarray, dest_path: Path) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(
            ".jpg",
            crop_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)],
        )
        if not ok:
            raise RuntimeError(f"Failed to encode JPEG for {dest_path}")
        dest_path.write_bytes(buf.tobytes())
