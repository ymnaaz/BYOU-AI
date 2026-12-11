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
    # Extended lighting, color cast, and face completeness diagnostics
    left_right_luma_diff: float = 0.0
    left_right_luma_ratio: float = 0.0
    shadow_side_ratio: float = 0.0
    color_cast_a: float = 0.0
    color_cast_b: float = 0.0
    face_clipped_ratio: float = 0.0
    face_complete: bool = True
    missing_face_parts: list[str] = field(default_factory=list)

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
            "left_right_luma_diff": round(self.left_right_luma_diff, 2),
            "left_right_luma_ratio": round(self.left_right_luma_ratio, 4),
            "shadow_side_ratio": round(self.shadow_side_ratio, 4),
            "color_cast_a": round(self.color_cast_a, 2),
            "color_cast_b": round(self.color_cast_b, 2),
            "face_clipped_ratio": round(self.face_clipped_ratio, 4),
            "face_complete": self.face_complete,
            "missing_face_parts": self.missing_face_parts,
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

    def _evaluate_face_completeness(
        self,
        primary,
        img_w: int,
        img_h: int,
        is_pre_cropped_dataset: bool,
    ) -> tuple[bool, float, list[str], list[str], list[str], bool]:
        """Evaluate completeness of required facial regions (forehead, eyes, nose, cheeks, mouth, chin).

        Hijab-friendly: does NOT require hair or ears to be visible, and allows mild head tilt/yaw.
        Returns: (is_complete, clipped_area_ratio, missing_parts, fail_flags, review_flags, extreme_crop)
        """
        fx, fy, fw, fh = primary.bbox
        rx, ry, rw, rh = primary.raw_bbox
        lms = primary.landmarks

        fail_flags: list[str] = []
        review_flags: list[str] = []
        missing_parts: list[str] = []
        extreme_crop = False

        # 1. Check raw_bbox overflow outside image boundaries
        safe_rw = max(1.0, float(rw))
        safe_rh = max(1.0, float(rh))
        out_left = max(0.0, -rx) / safe_rw
        out_right = max(0.0, (rx + rw) - float(img_w)) / safe_rw
        out_top = max(0.0, -ry) / safe_rh
        out_bottom = max(0.0, (ry + rh) - float(img_h)) / safe_rh
        clipped_area_ratio = max(0.0, 1.0 - (float(fw * fh) / (safe_rw * safe_rh)))
        max_side_clip = max(out_left, out_right, out_top, out_bottom)

        if out_top >= self.config.face_clip_side_fail:
            missing_parts.append("forehead")
        if out_bottom >= self.config.face_clip_side_fail:
            missing_parts.append("chin")
        if out_left >= self.config.face_clip_side_fail:
            missing_parts.append("right_cheek")
        if out_right >= self.config.face_clip_side_fail:
            missing_parts.append("left_cheek")

        # 2. Check all 5 essential landmarks are cleanly inside canvas
        margin_x = max(2.0, 0.015 * float(img_w))
        margin_y = max(2.0, 0.015 * float(img_h))
        oob_landmark_names: list[str] = []
        for lm_name, (lx, ly) in lms.items():
            if (
                lx < margin_x
                or lx > (float(img_w) - margin_x)
                or ly < margin_y
                or ly > (float(img_h) - margin_y)
            ):
                oob_landmark_names.append(lm_name)
        if oob_landmark_names:
            missing_parts.extend(oob_landmark_names)

        # 3. Check anatomical presence of forehead, both cheeks, mouth, chin
        re_x, re_y = lms["right_eye"]
        le_x, le_y = lms["left_eye"]
        nt_x, nt_y = lms["nose_tip"]
        rm_x, rm_y = lms["right_mouth"]
        lm_x, lm_y = lms["left_mouth"]

        eye_cy = 0.5 * (re_y + le_y)
        mouth_cy = 0.5 * (rm_y + lm_y)

        # Forehead visibility (center forehead above eyes; hijab covering hairline is fine)
        if eye_cy < max(8.0, self.config.min_forehead_eye_ratio * float(fh)):
            if "forehead" not in missing_parts:
                missing_parts.append("forehead")

        # Chin visibility below mouth
        if (float(img_h) - mouth_cy) < max(8.0, self.config.min_chin_mouth_ratio * float(fh)):
            if "chin" not in missing_parts:
                missing_parts.append("chin")

        # Both cheek areas inside horizontal frame (allows mild yaw & hijab framing)
        min_cheek_px = max(6.0, self.config.min_cheek_side_ratio * float(fw))
        if re_x < min_cheek_px and "right_cheek" not in missing_parts:
            missing_parts.append("right_cheek")
        if (float(img_w) - le_x) < min_cheek_px and "left_cheek" not in missing_parts:
            missing_parts.append("left_cheek")

        # Nose & mouth vertical ordering and plausible aspect ratio
        aspect_ratio = float(fw) / float(max(1, fh))
        bad_geometry = (
            not primary.anatomical_upright
            or nt_y >= mouth_cy
            or aspect_ratio < self.config.min_face_aspect_ratio
            or aspect_ratio > self.config.max_face_aspect_ratio
        )
        if bad_geometry:
            missing_parts.append("face_geometry")

        # Deduplicate preserving order
        missing_unique = list(dict.fromkeys(missing_parts))

        if (
            oob_landmark_names
            or bad_geometry
            or clipped_area_ratio >= self.config.face_clip_area_fail
            or max_side_clip >= self.config.face_clip_side_fail
            or len(missing_unique) >= 2
        ):
            extreme_crop = True
            fail_flags.append("incomplete_face")
        elif (
            clipped_area_ratio >= self.config.face_clip_area_review
            or max_side_clip >= self.config.face_clip_side_review
            or len(missing_unique) == 1
        ):
            extreme_crop = True
            review_flags.append("face_partially_clipped")
        elif (
            not is_pre_cropped_dataset
            and primary.area_ratio >= self.config.extreme_crop_area_review
        ):
            extreme_crop = True
            review_flags.append("extreme_tight_crop")

        is_complete = len(fail_flags) == 0 and len(missing_unique) == 0
        return is_complete, clipped_area_ratio, missing_unique, fail_flags, review_flags, extreme_crop

    def _evaluate_lighting_and_color_cast(
        self,
        bgr: np.ndarray,
        gray: np.ndarray,
        face_bbox: tuple[int, int, int, int] | None,
    ) -> tuple[float, float, float, float, float, float, float, float, list[str], list[str]]:
        """Evaluate brightness, clipping, uneven lighting, extreme shadow, and color cast on face ROI."""
        h, w = gray.shape[:2]
        if face_bbox is not None:
            fx, fy, fw, fh = face_bbox
            roi_bgr = bgr[fy : fy + fh, fx : fx + fw]
            roi_gray = gray[fy : fy + fh, fx : fx + fw]
        else:
            cy1, cy2 = int(h * 0.15), int(h * 0.85)
            cx1, cx2 = int(w * 0.15), int(w * 0.85)
            roi_bgr = bgr[cy1:cy2, cx1:cx2]
            roi_gray = gray[cy1:cy2, cx1:cx2]

        if roi_gray.size < 64:
            roi_bgr = bgr
            roi_gray = gray

        brightness = float(roi_gray.mean())
        p10_luma = float(np.percentile(roi_gray, 10.0))
        p95_luma = float(np.percentile(roi_gray, 95.0))
        dynamic_range = p95_luma - p10_luma
        dark_clip = float(np.mean(roi_gray < self.config.dark_clip_pixel_value))
        bright_clip = float(np.mean(roi_gray > self.config.bright_clip_pixel_value))

        fail_flags: list[str] = []
        review_flags: list[str] = []

        # 1. Skin-tone-fair Underexposure detection:
        # Separates low skin reflectance (Deep skin MST 8-10) from true underexposure by checking
        # true sensor black clipping (<12), facial highlight (p95), and facial dynamic range (p95 - p10).
        if (
            brightness < self.config.brightness_dark_fail
            or dark_clip >= self.config.dark_clip_fail_ratio
            or (
                brightness < self.config.brightness_low_exposure_fail
                and (
                    p95_luma < self.config.face_p95_dark_fail
                    or dynamic_range < self.config.face_dynamic_range_dark_fail
                )
            )
        ):
            fail_flags.append("underexposed_fail")
        elif (
            dark_clip >= self.config.dark_clip_review_ratio
            or (
                brightness < self.config.brightness_dark_review
                and p95_luma < self.config.face_p95_dark_review
                and dynamic_range < self.config.face_dynamic_range_dark_review
            )
        ):
            review_flags.append("underexposed")

        # 2. Overexposure
        if (
            brightness > self.config.brightness_bright_fail
            or bright_clip >= self.config.bright_clip_fail_ratio
        ):
            fail_flags.append("overexposed_fail")
        elif (
            brightness > self.config.brightness_bright_review
            or bright_clip >= self.config.bright_clip_review_ratio
        ):
            review_flags.append("overexposed")

        # 3. Uneven lighting & extreme shadow (left vs right inner face band)
        rh, rw = roi_gray.shape[:2]
        iy1, iy2 = int(rh * 0.20), max(int(rh * 0.20) + 2, int(rh * 0.82))
        mid_x = max(1, rw // 2)
        lx1 = int(rw * 0.10)
        rx2 = max(mid_x + 1, int(rw * 0.90))
        left_half = roi_gray[iy1:iy2, lx1:mid_x]
        right_half = roi_gray[iy1:iy2, mid_x:rx2]

        lr_diff = 0.0
        lr_ratio = 0.0
        shadow_side_ratio = 0.0
        if left_half.size >= 16 and right_half.size >= 16:
            l_mean = float(left_half.mean())
            r_mean = float(right_half.mean())
            lr_diff = abs(l_mean - r_mean)
            lr_ratio = lr_diff / max(20.0, brightness)

            l_dark = float(np.mean(left_half < self.config.shadow_pixel_value))
            r_dark = float(np.mean(right_half < self.config.shadow_pixel_value))
            # Extreme shadow is asymmetric heavy shadow (one side dark, other side noticeably brighter)
            darker_side_ratio = max(l_dark, r_dark)
            brighter_side_ratio = min(l_dark, r_dark)
            shadow_side_ratio = max(0.0, darker_side_ratio - brighter_side_ratio)

            if (
                darker_side_ratio >= self.config.extreme_shadow_side_dark_fail
                and lr_diff >= 52.0
            ):
                fail_flags.append("extreme_shadow_fail")
            elif (
                darker_side_ratio >= self.config.extreme_shadow_side_dark_review
                and lr_diff >= 35.0
            ):
                review_flags.append("extreme_shadow")

            if (
                lr_diff >= self.config.uneven_lighting_fail_diff
                and lr_ratio >= self.config.uneven_lighting_fail_ratio
            ):
                fail_flags.append("uneven_lighting_fail")
            elif (
                lr_diff >= self.config.uneven_lighting_review_diff
                and lr_ratio >= self.config.uneven_lighting_review_ratio
            ):
                review_flags.append("uneven_lighting")

        # 4. Color cast on inner face region (CIE-Lab centered a*, b*)
        inner_bgr = roi_bgr[iy1:iy2, int(rw * 0.15) : max(int(rw * 0.15) + 2, int(rw * 0.85))]
        a_mean = 0.0
        b_mean = 0.0
        if inner_bgr.size >= 48:
            lab = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            a_mean = float(lab[:, :, 1].mean()) - 128.0
            b_mean = float(lab[:, :, 2].mean()) - 128.0

            if (
                b_mean < self.config.color_cast_b_blue_fail
                or b_mean > self.config.color_cast_b_yellow_fail
                or a_mean < self.config.color_cast_a_green_fail
                or a_mean > self.config.color_cast_a_red_fail
            ):
                fail_flags.append("color_cast_fail")
            elif (
                b_mean < self.config.color_cast_b_blue_review
                or b_mean > self.config.color_cast_b_yellow_review
                or a_mean < self.config.color_cast_a_green_review
                or a_mean > self.config.color_cast_a_red_review
            ):
                review_flags.append("color_cast")

        return (
            brightness,
            dark_clip,
            bright_clip,
            lr_diff,
            lr_ratio,
            shadow_side_ratio,
            a_mean,
            b_mean,
            fail_flags,
            review_flags,
        )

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

        if blur_score < self.config.blur_fail_threshold:
            fail_reasons.append("severe_blur")
        elif blur_score < self.config.blur_review_threshold:
            review_reasons.append("blurry")

        # 3b. Comprehensive lighting, shadow, and color cast assessment on face ROI
        (
            brightness,
            dark_clip,
            bright_clip,
            lr_diff,
            lr_ratio,
            shadow_side_ratio,
            color_cast_a,
            color_cast_b,
            light_fail_flags,
            light_review_flags,
        ) = self._evaluate_lighting_and_color_cast(
            bgr, gray, primary.bbox if primary is not None else None
        )
        fail_reasons.extend(light_fail_flags)
        review_reasons.extend(light_review_flags)

        # 4. Relative face size & Face Completeness check
        extreme_crop = False
        face_complete = primary is not None
        face_clipped_ratio = 0.0
        missing_face_parts: list[str] = []
        if primary is not None:
            if face_area_ratio < self.config.min_face_area_fail:
                fail_reasons.append("tiny_face_fail")
            elif face_area_ratio < self.config.min_face_area_review:
                review_reasons.append("small_face")

            (
                face_complete,
                face_clipped_ratio,
                missing_face_parts,
                comp_fail,
                comp_review,
                extreme_crop,
            ) = self._evaluate_face_completeness(
                primary, w, h, is_pre_cropped_dataset=is_pre_cropped_dataset
            )
            fail_reasons.extend(comp_fail)
            review_reasons.extend(comp_review)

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
            left_right_luma_diff=lr_diff,
            left_right_luma_ratio=lr_ratio,
            shadow_side_ratio=shadow_side_ratio,
            color_cast_a=color_cast_a,
            color_cast_b=color_cast_b,
            face_clipped_ratio=face_clipped_ratio,
            face_complete=face_complete,
            missing_face_parts=missing_face_parts,
        )
