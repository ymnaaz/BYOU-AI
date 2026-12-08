"""Skin ROI Extraction & Robust Color Feature Module (`src/preprocessing/skin_roi.py`).

Designed specifically for Skin Tone Analysis:
- Extracts 4 distinct anatomical skin zones:
  1. `forehead`
  2. `left_cheek`  (subject's left cheek = viewer's right side)
  3. `right_cheek` (subject's right cheek = viewer's left side)
  4. `jaw`         (lower jawline & chin beneath/beside lips)
- Explicitly excludes eyes, eyebrows, nose tip/nostrils, lips, hair fringes, shadows,
  specular glare, and background pixels.
- Computes robust MEDIAN (and MAD) statistics across RGB, HSV, CIE-L*a*b* (D65), and ITA.
- Produces auditable 2x2 masked ROI tiles and diagnostic overlays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..skintone_undertone_engine import rgb_to_lab
from .config import DEFAULT_PREPROCESSING_CONFIG, SkinROIConfig
from .face_crop import align_image_and_face
from .orientation import OrientationResult

ROI_ZONE_NAMES = ("forehead", "left_cheek", "right_cheek", "jaw")


@dataclass
class ZoneMetrics:
    """Audit and color statistics for one anatomical skin zone."""

    zone_name: str
    valid: bool
    reason: str
    bbox_xywh: tuple[int, int, int, int]
    total_pixels: int
    valid_skin_pixels: int
    valid_fraction: float
    median_rgb: tuple[float, float, float] | None = None
    mad_luma: float = 0.0
    lab: tuple[float, float, float] | None = None
    ita: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_name": self.zone_name,
            "valid": self.valid,
            "reason": self.reason,
            "bbox_xywh": list(self.bbox_xywh),
            "total_pixels": self.total_pixels,
            "valid_skin_pixels": self.valid_skin_pixels,
            "valid_fraction": round(self.valid_fraction, 4),
            "median_rgb": [round(c, 2) for c in self.median_rgb] if self.median_rgb else None,
            "mad_luma": round(self.mad_luma, 2),
            "lab": [round(c, 2) for c in self.lab] if self.lab else None,
            "ita": round(self.ita, 2) if self.ita is not None else None,
        }


@dataclass
class SkinROIResult:
    """Structured result of 4-zone Skin ROI extraction."""

    skin_roi_status: str  # 'VALID' | 'PARTIAL' | 'INVALID_NO_FACE' | 'INVALID_MULTI_FACE' | 'INVALID_ORIENTATION' | 'INVALID_NO_SKIN_PIXELS'
    valid_zone_count: int
    total_valid_skin_pixels: int
    zones: dict[str, ZoneMetrics] = field(default_factory=dict)
    median_rgb: tuple[float, float, float] | None = None
    hsv: tuple[float, float, float] | None = None
    lab: tuple[float, float, float] | None = None
    ita: float | None = None
    hex_str: str = ""
    mad_luma: float = 0.0
    audit_tile_bgr: np.ndarray | None = None

    @property
    def is_usable(self) -> bool:
        return self.skin_roi_status == "VALID"

    def flat_feature_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "skin_roi_status": self.skin_roi_status,
            "valid_zone_count": self.valid_zone_count,
            "total_valid_skin_pixels": self.total_valid_skin_pixels,
            "hex_str": self.hex_str,
            "mad_luma": round(self.mad_luma, 2),
        }
        if self.median_rgb and self.hsv and self.lab and self.ita is not None:
            out.update(
                {
                    "R": round(self.median_rgb[0], 2),
                    "G": round(self.median_rgb[1], 2),
                    "B": round(self.median_rgb[2], 2),
                    "H": round(self.hsv[0], 2),
                    "S": round(self.hsv[1], 2),
                    "V": round(self.hsv[2], 2),
                    "L": round(self.lab[0], 2),
                    "a": round(self.lab[1], 2),
                    "b": round(self.lab[2], 2),
                    "ITA": round(self.ita, 2),
                }
            )
        else:
            for col in ("R", "G", "B", "H", "S", "V", "L", "a", "b", "ITA"):
                out[col] = np.nan

        for zname in ROI_ZONE_NAMES:
            zm = self.zones.get(zname)
            if zm is not None:
                out[f"{zname}_valid"] = zm.valid
                out[f"{zname}_pixels"] = zm.valid_skin_pixels
                out[f"{zname}_L"] = round(zm.lab[0], 2) if zm.lab else np.nan
                out[f"{zname}_ITA"] = round(zm.ita, 2) if zm.ita is not None else np.nan
            else:
                out[f"{zname}_valid"] = False
                out[f"{zname}_pixels"] = 0
                out[f"{zname}_L"] = np.nan
                out[f"{zname}_ITA"] = np.nan
        return out


def _rgb_to_hsv_deg(rgb_255: tuple[float, float, float]) -> tuple[float, float, float]:
    rn = np.clip(np.asarray(rgb_255, dtype=np.float64) / 255.0, 0.0, 1.0)
    max_c = float(np.max(rn))
    min_c = float(np.min(rn))
    delta = max_c - min_c
    v = max_c * 255.0
    s = (delta / max_c * 255.0) if max_c > 0.0 else 0.0
    if delta == 0.0:
        h = 0.0
    elif max_c == rn[0]:
        h = float((60.0 * ((rn[1] - rn[2]) / delta) + 360.0) % 360.0)
    elif max_c == rn[1]:
        h = float((60.0 * ((rn[2] - rn[0]) / delta) + 120.0) % 360.0)
    else:
        h = float((60.0 * ((rn[0] - rn[1]) / delta) + 240.0) % 360.0)
    return (h, s, v)


class SkinROIExtractor:
    """Extracts forehead, left_cheek, right_cheek, and jaw skin ROIs using robust medians."""

    def __init__(self, config: SkinROIConfig | None = None) -> None:
        self.config = config or DEFAULT_PREPROCESSING_CONFIG.skin_roi

    def _build_non_skin_exclusion_mask(
        self,
        rgb: np.ndarray,
        lms: dict[str, tuple[float, float]],
        face_bbox: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
        """Construct boolean `skin_allowed_mask` (True = candidate clean skin pixel)
        and compute pixel bounding boxes for the 4 anatomical zones.
        """
        h, w = rgb.shape[:2]
        fx, fy, fw, fh = face_bbox

        re_x, re_y = lms["right_eye"]
        le_x, le_y = lms["left_eye"]
        nt_x, nt_y = lms["nose_tip"]
        rm_x, rm_y = lms["right_mouth"]
        lm_x, lm_y = lms["left_mouth"]

        eye_cx = 0.5 * (re_x + le_x)
        eye_cy = 0.5 * (re_y + le_y)
        mouth_cx = 0.5 * (rm_x + lm_x)
        mouth_cy = 0.5 * (rm_y + lm_y)

        inter_eye = max(12.0, float(math.hypot(le_x - re_x, le_y - re_y)))
        eye_mouth_dy = max(16.0, float(mouth_cy - eye_cy))
        mouth_w = max(12.0, float(abs(lm_x - rm_x)))

        # 1. Anatomical exclusion mask (eyes + eyebrows + nose tip/nostrils + lips)
        excl = np.zeros((h, w), dtype=np.uint8)

        # Protect both eyes AND eyebrows above them
        eye_rx = int(round(max(8.0, 0.38 * inter_eye)))
        eye_ry_down = int(round(max(6.0, 0.20 * eye_mouth_dy)))
        brow_ry_up = int(round(max(10.0, 0.44 * eye_mouth_dy)))
        for ex, ey in ((re_x, re_y), (le_x, le_y)):
            bx1 = max(0, int(round(ex - eye_rx)))
            bx2 = min(w, int(round(ex + eye_rx)))
            by1 = max(0, int(round(ey - brow_ry_up)))
            by2 = min(h, int(round(ey + eye_ry_down)))
            excl[by1:by2, bx1:bx2] = 255

        # Protect nose tip & nostrils
        nose_rx = int(round(max(6.0, 0.24 * inter_eye)))
        nose_ry = int(round(max(6.0, 0.20 * eye_mouth_dy)))
        cv2.ellipse(
            excl,
            (int(round(nt_x)), int(round(nt_y))),
            (nose_rx, nose_ry),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )

        # Protect lips & mouth corners generously
        lip_rx = int(round(max(10.0, 0.68 * mouth_w)))
        lip_ry = int(round(max(8.0, 0.28 * eye_mouth_dy)))
        cv2.ellipse(
            excl,
            (int(round(mouth_cx)), int(round(mouth_cy))),
            (lip_rx, lip_ry),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )

        # 2. Chromatic & hair-texture gate
        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)

        y_val = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

        chroma_ok = (
            (y_val >= self.config.y_min)
            & (y_val <= self.config.y_max)
            & (cb >= self.config.cb_min)
            & (cb <= self.config.cb_max)
            & (cr >= self.config.cr_min)
            & (cr <= self.config.cr_max)
            & (r >= b - 4.0)
        )

        # High-frequency hair-strand / eyelash edge rejection via Sobel gradient magnitude
        gray_u8 = y_val.astype(np.uint8)
        gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)
        smooth_skin = grad_mag < 95.0

        skin_allowed = (excl == 0) & chroma_ok & smooth_skin

        # 3. Compute the 4 zone bounding boxes (clamped within face & image bounds)
        def _clamp_box(x1f: float, y1f: float, x2f: float, y2f: float) -> tuple[int, int, int, int]:
            ix1 = int(round(max(float(fx), min(float(w - 2), x1f))))
            iy1 = int(round(max(float(fy), min(float(h - 2), y1f))))
            ix2 = int(round(max(float(ix1 + 1), min(float(min(w, fx + fw)), x2f))))
            iy2 = int(round(max(float(iy1 + 1), min(float(min(h, fy + fh)), y2f))))
            return (ix1, iy1, max(1, ix2 - ix1), max(1, iy2 - iy1))

        # Forehead: centered above eyebrow exclusion band, below upper hairline
        fh_y2 = min(re_y, le_y) - 0.44 * eye_mouth_dy
        fh_y1 = max(float(fy) + 0.06 * fh, fh_y2 - 0.36 * eye_mouth_dy)
        if fh_y2 <= fh_y1 + 4.0:
            fh_y1 = float(fy) + 0.05 * fh
            fh_y2 = max(fh_y1 + 6.0, min(re_y, le_y) - 0.30 * eye_mouth_dy)
        fh_x1 = eye_cx - 0.42 * inter_eye
        fh_x2 = eye_cx + 0.42 * inter_eye

        # Right cheek (viewer's left): below right_eye, left of nose exclusion, above mouth line
        rc_x1 = min(re_x - 0.32 * inter_eye, float(fx) + 0.12 * fw)
        rc_x2 = nt_x - 0.24 * inter_eye
        rc_y1 = re_y + 0.22 * eye_mouth_dy
        rc_y2 = mouth_cy - 0.04 * eye_mouth_dy

        # Left cheek (viewer's right): below left_eye, right of nose exclusion, above mouth line
        lc_x1 = nt_x + 0.24 * inter_eye
        lc_x2 = max(le_x + 0.32 * inter_eye, float(fx) + 0.88 * fw)
        lc_y1 = le_y + 0.22 * eye_mouth_dy
        lc_y2 = mouth_cy - 0.04 * eye_mouth_dy

        # Jaw / chin: lower jaw strip from mouth level to chin bottom (lip ellipse is already excluded!)
        jw_x1 = mouth_cx - 0.62 * inter_eye
        jw_x2 = mouth_cx + 0.62 * inter_eye
        jw_y1 = mouth_cy + 0.14 * eye_mouth_dy
        jw_y2 = float(fy) + 0.95 * fh

        zone_boxes = {
            "forehead": _clamp_box(fh_x1, fh_y1, fh_x2, fh_y2),
            "right_cheek": _clamp_box(rc_x1, rc_y1, rc_x2, rc_y2),
            "left_cheek": _clamp_box(lc_x1, lc_y1, lc_x2, lc_y2),
            "jaw": _clamp_box(jw_x1, jw_y1, jw_x2, jw_y2),
        }
        return skin_allowed, zone_boxes

    def _trim_and_summarize_pixels(
        self, pixels_rgb: np.ndarray
    ) -> tuple[np.ndarray, tuple[float, float, float], float, tuple[float, float, float], float]:
        """Trim shadow/specular luma tails and return robust median RGB, MAD, Lab, and ITA."""
        luma = (
            0.299 * pixels_rgb[:, 0]
            + 0.587 * pixels_rgb[:, 1]
            + 0.114 * pixels_rgb[:, 2]
        )
        lo = float(np.percentile(luma, self.config.luma_low_trim_percentile))
        hi = float(np.percentile(luma, self.config.luma_high_trim_percentile))
        keep = (luma >= lo) & (luma <= hi)
        trimmed = pixels_rgb[keep] if int(np.count_nonzero(keep)) >= 12 else pixels_rgb

        med = np.median(trimmed, axis=0)
        med_rgb = (float(med[0]), float(med[1]), float(med[2]))

        trimmed_luma = (
            0.299 * trimmed[:, 0] + 0.587 * trimmed[:, 1] + 0.114 * trimmed[:, 2]
        )
        mad_luma = float(np.median(np.abs(trimmed_luma - np.median(trimmed_luma))))

        lab = rgb_to_lab(np.clip(med / 255.0, 0.0, 1.0))
        ita = float(math.atan2(lab[0] - 50.0, lab[2]) * (180.0 / math.pi))
        return trimmed, med_rgb, mad_luma, lab, ita

    def extract(
        self, orientation_result: OrientationResult, build_tile: bool = True
    ) -> SkinROIResult:
        """Extract 4-zone Skin ROIs and robust color features from an oriented image."""
        if orientation_result.orientation_status == "uncertain":
            return SkinROIResult(
                skin_roi_status="INVALID_ORIENTATION",
                valid_zone_count=0,
                total_valid_skin_pixels=0,
            )

        det = orientation_result.face_detection
        if det.face_count == 0:
            return SkinROIResult(
                skin_roi_status="INVALID_NO_FACE",
                valid_zone_count=0,
                total_valid_skin_pixels=0,
            )
        if det.face_count > 1 or det.primary_face is None:
            return SkinROIResult(
                skin_roi_status="INVALID_MULTI_FACE",
                valid_zone_count=0,
                total_valid_skin_pixels=0,
            )

        work_bgr, aligned_bbox, aligned_lms, _ = align_image_and_face(
            orientation_result.corrected_bgr, det.primary_face, max_align_deg=24.0
        )
        rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        skin_mask, zone_boxes = self._build_non_skin_exclusion_mask(
            rgb, aligned_lms, aligned_bbox
        )

        zones_out: dict[str, ZoneMetrics] = {}
        pooled_trimmed_chunks: list[np.ndarray] = []
        zone_tiles: dict[str, np.ndarray] = {}
        ts = self.config.tile_size

        for zname in ROI_ZONE_NAMES:
            zx, zy, zw, zh = zone_boxes[zname]
            patch_rgb = rgb[zy : zy + zh, zx : zx + zw]
            patch_mask = skin_mask[zy : zy + zh, zx : zx + zw]
            tot_px = int(zw * zh)
            val_px = int(np.count_nonzero(patch_mask))
            val_frac = float(val_px) / float(max(1, tot_px))

            if (
                val_px >= self.config.min_zone_valid_pixels
                and val_frac >= self.config.min_zone_valid_fraction
            ):
                raw_skin_px = patch_rgb[patch_mask].astype(np.float32)
                trimmed, med_rgb, mad_l, lab, ita = self._trim_and_summarize_pixels(
                    raw_skin_px
                )
                if mad_l > self.config.max_zone_mad_luma:
                    zones_out[zname] = ZoneMetrics(
                        zone_name=zname,
                        valid=False,
                        reason="high_luma_variance_or_shadow",
                        bbox_xywh=(zx, zy, zw, zh),
                        total_pixels=tot_px,
                        valid_skin_pixels=val_px,
                        valid_fraction=val_frac,
                        median_rgb=med_rgb,
                        mad_luma=mad_l,
                        lab=lab,
                        ita=ita,
                    )
                else:
                    pooled_trimmed_chunks.append(trimmed)
                    zones_out[zname] = ZoneMetrics(
                        zone_name=zname,
                        valid=True,
                        reason="ok",
                        bbox_xywh=(zx, zy, zw, zh),
                        total_pixels=tot_px,
                        valid_skin_pixels=val_px,
                        valid_fraction=val_frac,
                        median_rgb=med_rgb,
                        mad_luma=mad_l,
                        lab=lab,
                        ita=ita,
                    )
            else:
                reason = (
                    "tiny_box_or_profile_occluded"
                    if tot_px < self.config.min_zone_valid_pixels
                    else "occluded_by_hair_shadow_or_non_skin"
                )
                zones_out[zname] = ZoneMetrics(
                    zone_name=zname,
                    valid=False,
                    reason=reason,
                    bbox_xywh=(zx, zy, zw, zh),
                    total_pixels=tot_px,
                    valid_skin_pixels=val_px,
                    valid_fraction=val_frac,
                )

            if build_tile:
                masked_bgr = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR).copy()
                masked_bgr[~patch_mask] = 0
                tile = cv2.resize(masked_bgr, (ts, ts), interpolation=cv2.INTER_NEAREST)
                border_col = (60, 200, 60) if zones_out[zname].valid else (50, 50, 210)
                cv2.rectangle(tile, (0, 0), (ts - 1, ts - 1), border_col, 1)
                zone_tiles[zname] = tile

        audit_tile = None
        if build_tile and len(zone_tiles) == 4:
            top_row = np.hstack([zone_tiles["forehead"], zone_tiles["right_cheek"]])
            bot_row = np.hstack([zone_tiles["left_cheek"], zone_tiles["jaw"]])
            audit_tile = np.vstack([top_row, bot_row])

        valid_cnt = sum(1 for zm in zones_out.values() if zm.valid)
        total_valid_px = sum(zm.valid_skin_pixels for zm in zones_out.values() if zm.valid)

        if not pooled_trimmed_chunks or total_valid_px < 25:
            return SkinROIResult(
                skin_roi_status="INVALID_NO_SKIN_PIXELS",
                valid_zone_count=valid_cnt,
                total_valid_skin_pixels=total_valid_px,
                zones=zones_out,
                audit_tile_bgr=audit_tile,
            )

        pooled = np.vstack(pooled_trimmed_chunks)
        _, overall_rgb, overall_mad, overall_lab, overall_ita = (
            self._trim_and_summarize_pixels(pooled)
        )
        overall_hsv = _rgb_to_hsv_deg(overall_rgb)

        ri = int(np.clip(round(overall_rgb[0]), 0, 255))
        gi = int(np.clip(round(overall_rgb[1]), 0, 255))
        bi = int(np.clip(round(overall_rgb[2]), 0, 255))
        hex_str = f"#{ri:02x}{gi:02x}{bi:02x}"

        has_cheek_zone = (
            (zones_out.get("left_cheek") is not None and zones_out["left_cheek"].valid)
            or (zones_out.get("right_cheek") is not None and zones_out["right_cheek"].valid)
        )
        zone_distribution_ok = (
            (not self.config.require_at_least_one_cheek)
            or has_cheek_zone
            or valid_cnt >= 3
        )

        if (
            valid_cnt >= self.config.min_valid_zones_for_pass
            and total_valid_px >= self.config.min_total_valid_pixels
            and zone_distribution_ok
        ):
            roi_status = "VALID"
        elif valid_cnt >= 1:
            roi_status = "INSUFFICIENT_SKIN_ZONES"
        else:
            roi_status = "INVALID_NO_SKIN_PIXELS"

        return SkinROIResult(
            skin_roi_status=roi_status,
            valid_zone_count=valid_cnt,
            total_valid_skin_pixels=total_valid_px,
            zones=zones_out,
            median_rgb=overall_rgb,
            hsv=overall_hsv,
            lab=overall_lab,
            ita=overall_ita,
            hex_str=hex_str,
            mad_luma=overall_mad,
            audit_tile_bgr=audit_tile,
        )

    def save_tile(self, tile_bgr: np.ndarray, dest_path: Path) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(
            ".jpg",
            tile_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)],
        )
        if not ok:
            raise RuntimeError(f"Failed to encode ROI tile {dest_path}")
        dest_path.write_bytes(buf.tobytes())

    def render_annotated_face(
        self, orientation_result: OrientationResult, roi_result: SkinROIResult
    ) -> np.ndarray:
        """Render an inspection image showing the 4 zone boxes, validity status, and median swatch."""
        det = orientation_result.face_detection
        if det.primary_face is None:
            return orientation_result.corrected_bgr.copy()

        work_bgr, _, _, _ = align_image_and_face(
            orientation_result.corrected_bgr, det.primary_face, max_align_deg=24.0
        )
        canvas = work_bgr.copy()
        short_labels = {
            "forehead": "FH",
            "right_cheek": "RC",
            "left_cheek": "LC",
            "jaw": "JW",
        }
        for zname, zm in roi_result.zones.items():
            zx, zy, zw, zh = zm.bbox_xywh
            color = (40, 220, 40) if zm.valid else (40, 60, 230)
            cv2.rectangle(canvas, (zx, zy), (zx + zw, zy + zh), color, 2)
            cv2.putText(
                canvas,
                short_labels.get(zname, zname[:2]),
                (zx, max(12, zy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

        if roi_result.median_rgb is not None:
            r_i, g_i, b_i = (
                int(round(roi_result.median_rgb[0])),
                int(round(roi_result.median_rgb[1])),
                int(round(roi_result.median_rgb[2])),
            )
            cv2.rectangle(canvas, (6, 6), (46, 46), (b_i, g_i, r_i), -1)
            cv2.rectangle(canvas, (6, 6), (46, 46), (255, 255, 255), 1)
        return canvas
