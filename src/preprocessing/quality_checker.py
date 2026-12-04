"""Quality Gate Module (`src/preprocessing/quality_checker.py`).

Evaluates canonically oriented images across three pillars without deleting files:
1. Image quality: resolution, blur/sharpness, brightness, exposure clipping, relative face size, face confidence.
2. Face validity: no_face, single_face, multi_face.
3. Dataset artifacts: black borders, corner/face watermarks or text overlays, extreme crops, orientation uncertainty.

Outputs configurable `PASS` / `REVIEW` / `FAIL` status plus explicit `quality_flags`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_PREPROCESSING_CONFIG, QualityGateConfig
from .face_detector import FaceDetectionResult
from .orientation import OrientationResult


@dataclass
class QualityReport:
    """Structured result of `QualityChecker.evaluate()`."""

    quality_status: str  # 'PASS' | 'REVIEW' | 'FAIL'
    quality_flags: list[str] = field(default_factory=list)
    fail_reasons: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    width: int = 0
    height: int = 0
    blur_score: float = 0.0
    brightness: float = 0.0
    dark_clip_ratio: float = 0.0
    bright_clip_ratio: float = 0.0
    face_area_ratio: float = 0.0
    black_border_ratio: float = 0.0
    watermark_score: float = 0.0
    watermark_on_face: bool = False
    extreme_crop: bool = False

    @property
    def flags_str(self) -> str:
        return "|".join(self.quality_flags) if self.quality_flags else "clean"

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality_status": self.quality_status,
            "quality_flags": self.quality_flags,
            "fail_reasons": self.fail_reasons,
            "review_reasons": self.review_reasons,
            "width": self.width,
            "height": self.height,
            "blur_score": round(self.blur_score, 2),
            "brightness": round(self.brightness, 2),
            "dark_clip_ratio": round(self.dark_clip_ratio, 4),
            "bright_clip_ratio": round(self.bright_clip_ratio, 4),
            "face_area_ratio": round(self.face_area_ratio, 4),
            "black_border_ratio": round(self.black_border_ratio, 4),
            "watermark_score": round(self.watermark_score, 3),
            "watermark_on_face": self.watermark_on_face,
            "extreme_crop": self.extreme_crop,
        }


class QualityChecker:
    """Configurable image and face quality gate."""

    def __init__(self, config: QualityGateConfig | None = None) -> None:
        self.config = config or DEFAULT_PREPROCESSING_CONFIG.quality_gate
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    def _compute_black_border_ratio(self, bgr: np.ndarray) -> tuple[float, np.ndarray]:
        h, w = bgr.shape[:2]
        pad_y = max(2, int(round(h * self.config.black_border_frame_fraction)))
        pad_x = max(2, int(round(w * self.config.black_border_frame_fraction)))

        frame_mask = np.zeros((h, w), dtype=bool)
        frame_mask[:pad_y, :] = True
        frame_mask[-pad_y:, :] = True
        frame_mask[:, :pad_x] = True
        frame_mask[:, -pad_x:] = True

        thr = self.config.black_border_pixel_max
        near_black = (bgr[:, :, 0] < thr) & (bgr[:, :, 1] < thr) & (bgr[:, :, 2] < thr)
        ratio = float(np.count_nonzero(near_black & frame_mask)) / float(
            max(1, np.count_nonzero(frame_mask))
        )
        return ratio, near_black

    def _compute_watermark_metrics(
        self,
        gray: np.ndarray,
        near_black: np.ndarray,
        face_bbox: tuple[int, int, int, int] | None,
    ) -> tuple[float, bool]:
        h, w = gray.shape[:2]
        ch, cw = max(24, int(h * 0.22)), max(24, int(w * 0.22))
        corners = [
            (0, ch, 0, cw),
            (0, ch, w - cw, w),
            (h - ch, h, 0, cw),
            (h - ch, h, w - cw, w),
        ]

        max_score = 0.0
        wm_overlaps_face = False

        for y1, y2, x1, x2 in corners:
            patch_g = gray[y1:y2, x1:x2]
            patch_nb = ~near_black[y1:y2, x1:x2]
            valid_mask = (
                cv2.erode(patch_nb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            )
            valid_cnt = int(np.count_nonzero(valid_mask))
            if valid_cnt < 180:
                continue

            tophat = cv2.morphologyEx(patch_g, cv2.MORPH_TOPHAT, self._morph_kernel)
            blackhat = cv2.morphologyEx(patch_g, cv2.MORPH_BLACKHAT, self._morph_kernel)
            stroke_resp = np.maximum(tophat, blackhat)
            strong_strokes = (
                (stroke_resp > 48)
                & ((patch_g > 215) | (patch_g < 35))
                & valid_mask
            )
            stroke_ratio = float(np.count_nonzero(strong_strokes)) / float(valid_cnt)
            if 0.008 <= stroke_ratio <= 0.22:
                num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                    strong_strokes.astype(np.uint8), connectivity=8
                )
                glyph_cnt = 0
                for lbl in range(1, num_labels):
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    if 6 <= area <= 1800 and bw_c < cw * 0.85 and bh_c < ch * 0.85:
                        glyph_cnt += 1
                if glyph_cnt >= 5:
                    score = stroke_ratio * 100.0 + min(glyph_cnt, 30) * 0.35
                    if score > max_score:
                        max_score = score
                    if score >= self.config.watermark_review_score and face_bbox is not None:
                        fx, fy, fw, fh = face_bbox
                        # Check intersection with inner 80% core of face bbox
                        ix1 = max(x1, int(fx + 0.10 * fw))
                        iy1 = max(y1, int(fy + 0.10 * fh))
                        ix2 = min(x2, int(fx + 0.90 * fw))
                        iy2 = min(y2, int(fy + 0.90 * fh))
                        if ix2 > ix1 and iy2 > iy1:
                            inter_area = float((ix2 - ix1) * (iy2 - iy1))
                            if inter_area / float(max(1, fw * fh)) >= 0.08:
                                wm_overlaps_face = True

        return max_score, wm_overlaps_face

    def evaluate(
        self,
        orientation_result: OrientationResult,
        is_pre_cropped_dataset: bool = False,
    ) -> QualityReport:
        """Run full quality gate on the canonicalized BGR image and face detection output."""
        bgr = orientation_result.corrected_bgr
        det: FaceDetectionResult = orientation_result.face_detection

        if bgr is None or bgr.ndim != 3:
            return QualityReport(
                quality_status="FAIL",
                quality_flags=["corrupt_or_unreadable"],
                fail_reasons=["corrupt_or_unreadable"],
            )

        h, w = bgr.shape[:2]
        short_side = min(h, w)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        fail_reasons: list[str] = []
        review_reasons: list[str] = []

        # 1. Resolution check
        if short_side < self.config.min_short_side_fail:
            fail_reasons.append("low_resolution_fail")
        elif short_side < self.config.min_short_side_review:
            review_reasons.append("low_resolution")

        # 2. Orientation & Face validity check
        if orientation_result.orientation_status == "uncertain":
            fail_reasons.append("orientation_uncertain")

        if det.face_count == 0:
            fail_reasons.append(
                "low_face_confidence_fail"
                if det.detection_status == "low_confidence"
                else "no_face"
            )
        elif det.face_count > 1:
            fail_reasons.append("multi_face")
        else:
            if det.confidence < self.config.min_confidence_fail:
                fail_reasons.append("low_face_confidence_fail")
            elif det.confidence < self.config.min_confidence_review:
                review_reasons.append("low_face_confidence")

        # 3. Region of interest for sharpness & exposure (primary face if single, else central 70%)
        primary = det.primary_face
        if primary is not None:
            fx, fy, fw, fh = primary.bbox
            roi_gray = gray[fy : fy + fh, fx : fx + fw]
            face_area_ratio = primary.area_ratio
            if abs(primary.roll_deg) > 28.0:
                review_reasons.append("high_head_roll")
        else:
            cy1, cy2 = int(h * 0.15), int(h * 0.85)
            cx1, cx2 = int(w * 0.15), int(w * 0.85)
            roi_gray = gray[cy1:cy2, cx1:cx2]
            face_area_ratio = det.face_area_ratio

        if roi_gray.size < 64:
            roi_gray = gray

        # Normalize ROI to 128x128 before Laplacian variance so sharpness is scale-consistent across 300px..640px
        norm_roi = cv2.resize(roi_gray, (128, 128), interpolation=cv2.INTER_AREA)
        blur_score = float(cv2.Laplacian(norm_roi, cv2.CV_64F).var())
        brightness = float(roi_gray.mean())
        p95_luma = float(np.percentile(roi_gray, 95.0))
        dark_clip = float(np.mean(roi_gray < self.config.dark_clip_pixel_value))
        bright_clip = float(np.mean(roi_gray > self.config.bright_clip_pixel_value))

        if blur_score < self.config.blur_fail_threshold:
            fail_reasons.append("severe_blur")
        elif blur_score < self.config.blur_review_threshold:
            review_reasons.append("blurry")

        if (
            brightness < self.config.brightness_dark_fail
            or dark_clip >= self.config.dark_clip_fail_ratio
        ):
            fail_reasons.append("underexposed_fail")
        elif (
            brightness < self.config.brightness_dark_review and p95_luma < 75.0
        ) or dark_clip >= self.config.dark_clip_review_ratio:
            review_reasons.append("underexposed")

        if (
            brightness > self.config.brightness_bright_fail
            or bright_clip >= self.config.bright_clip_fail_ratio
        ):
            fail_reasons.append("overexposed_fail")
        elif (
            brightness > self.config.brightness_bright_review
            or bright_clip >= self.config.bright_clip_review_ratio
        ):
            review_reasons.append("overexposed")

        # 4. Relative face size & extreme crop check
        extreme_crop = False
        if primary is not None:
            if face_area_ratio < self.config.min_face_area_fail:
                fail_reasons.append("tiny_face_fail")
            elif face_area_ratio < self.config.min_face_area_review:
                review_reasons.append("small_face")

            # Check if essential facial landmarks fall outside image canvas (truncated face)
            lms = primary.landmarks
            out_of_bounds_lms = sum(
                1
                for (lx, ly) in lms.values()
                if lx < 2.0 or lx > (w - 3.0) or ly < 2.0 or ly > (h - 3.0)
            )
            if out_of_bounds_lms >= 2:
                extreme_crop = True
                fail_reasons.append("extreme_crop_truncated_landmarks")
            elif out_of_bounds_lms == 1 or (
                not is_pre_cropped_dataset
                and face_area_ratio >= self.config.extreme_crop_area_review
            ):
                extreme_crop = True
                review_reasons.append("extreme_tight_crop")

        # 5. Dataset artifacts: black borders & watermarks
        black_border_ratio, near_black = self._compute_black_border_ratio(bgr)
        if black_border_ratio >= self.config.black_border_fail_ratio:
            fail_reasons.append("severe_black_border")
        elif black_border_ratio >= self.config.black_border_review_ratio:
            review_reasons.append("black_border")

        wm_score, wm_on_face = self._compute_watermark_metrics(
            gray, near_black, primary.bbox if primary is not None else None
        )
        if wm_score >= self.config.watermark_fail_score:
            fail_reasons.append("severe_watermark_artifact")
        elif wm_on_face and not is_pre_cropped_dataset:
            review_reasons.append("watermark_near_face")
        elif wm_score >= self.config.watermark_review_score and not is_pre_cropped_dataset:
            review_reasons.append("watermark_or_text_artifact")

        # Record orientation correction as an informational audit tag if applied (does not fail image)
        info_flags: list[str] = []
        if orientation_result.orientation_status == "corrected":
            info_flags.append(f"orientation_corrected:{orientation_result.correction_applied}")

        all_flags = fail_reasons + review_reasons + info_flags

        if fail_reasons:
            status = "FAIL"
        elif review_reasons:
            status = "REVIEW"
        else:
            status = "PASS"

        return QualityReport(
            quality_status=status,
            quality_flags=all_flags,
            fail_reasons=fail_reasons,
            review_reasons=review_reasons,
            width=w,
            height=h,
            blur_score=blur_score,
            brightness=brightness,
            dark_clip_ratio=dark_clip,
            bright_clip_ratio=bright_clip,
            face_area_ratio=face_area_ratio,
            black_border_ratio=black_border_ratio,
            watermark_score=wm_score,
            watermark_on_face=wm_on_face,
            extreme_crop=extreme_crop,
        )
