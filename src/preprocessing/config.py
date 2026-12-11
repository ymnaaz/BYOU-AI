"""Centralized configuration and thresholds for Stage 2 Preprocessing Pipeline.

All thresholds for face detection, orientation canonicalization, quality gating,
Personal Color contextual face cropping, and Skin Tone ROI extraction are defined
here rather than scattered across modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..project_paths import DATASET_DIR, MANIFEST_DIR, PROJECT_ROOT, REPORTS_DIR


@dataclass(frozen=True)
class FaceDetectorConfig:
    """Configuration for YuNet / fallback face detection."""

    input_size: tuple[int, int] = (320, 320)
    raw_score_threshold: float = 0.50
    valid_face_min_confidence: float = 0.70
    nms_threshold: float = 0.30
    top_k: int = 5000
    min_face_area_ratio: float = 0.012
    # Secondary multi-face suppression: ignore tiny background false-positives < 12% of main face area
    secondary_face_min_rel_area: float = 0.12
    secondary_face_min_confidence: float = 0.74
    enable_tight_crop_padding_fallback: bool = True
    tight_crop_pad_ratio: float = 0.25
    yunet_cache_relpath: str = ".venv/cache/face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class OrientationConfig:
    """Configuration for 4-angle orientation canonicalization."""

    # Trigger 90/180/270 rotation probing when 0-deg detection is below this confidence or rolled
    probe_trigger_confidence: float = 0.90
    probe_trigger_abs_roll_deg: float = 26.0
    # Minimum confidence required in the winning orientation to accept it as valid
    min_confident_score: float = 0.75
    # Minimum score margin over the runner-up cardinal orientation when runner-up also detects a face
    min_winner_margin: float = 0.015
    # Maximum residual roll allowed after cardinal correction before flagging residual tilt
    max_normal_abs_roll_deg: float = 28.0
    max_uncertain_abs_roll_deg: float = 50.0


@dataclass(frozen=True)
class QualityGateConfig:
    """Configurable thresholds for PASS / REVIEW / FAIL quality gating."""

    # Resolution checks (shortest side in pixels)
    min_short_side_fail: int = 96
    min_short_side_review: int = 180

    # Sharpness (Laplacian variance computed on 128x128 canonical face/central region)
    # Empirically calibrated on 120 real PASS samples (min PASS = 38.80)
    blur_fail_threshold: float = 24.0
    blur_review_threshold: float = 40.0

    # Brightness & skin-tone-fair exposure (separates skin reflectance from scene illumination/exposure)
    # Uses true sensor black clipping (<12), facial highlight (p95), and dynamic range (p95 - p10)
    # so well-lit Deep skin (MST 8-10, mean luma ~27-55, p95 >= 68, DR >= 50) is NOT falsely rejected.
    brightness_dark_fail: float = 22.0
    brightness_low_exposure_fail: float = 45.0
    brightness_dark_review: float = 55.0
    face_p95_dark_fail: float = 58.0
    face_p95_dark_review: float = 68.0
    face_dynamic_range_dark_fail: float = 38.0
    face_dynamic_range_dark_review: float = 48.0
    brightness_dark_review_p95_max: float = 68.0
    brightness_bright_review: float = 205.0
    brightness_bright_fail: float = 225.0

    # Exposure clipping ratios on face/central region
    # True black clipping uses pixel < 12 (sensor crushed blacks) rather than < 28 (which overlaps Deep skin)
    dark_clip_pixel_value: int = 12
    bright_clip_pixel_value: int = 238
    dark_clip_review_ratio: float = 0.35
    dark_clip_fail_ratio: float = 0.50
    bright_clip_review_ratio: float = 0.18
    bright_clip_fail_ratio: float = 0.35

    # Uneven lighting & extreme shadow on face (left vs right half luma asymmetry)
    # Empirically calibrated: real PASS p90 lr_diff=35.79, p95=56.04
    uneven_lighting_review_diff: float = 38.0
    uneven_lighting_fail_diff: float = 62.0
    uneven_lighting_review_ratio: float = 0.32
    uneven_lighting_fail_ratio: float = 0.45
    shadow_pixel_value: int = 35
    extreme_shadow_side_dark_review: float = 0.40
    extreme_shadow_side_dark_fail: float = 0.60

    # Color cast bounds on inner face region in OpenCV CIE-Lab (centered a*, b*)
    # Empirically calibrated: real PASS a* in [5.0, 23.4], b* in [-2.0, 29.9]
    color_cast_b_blue_review: float = -5.0
    color_cast_b_blue_fail: float = -10.0
    color_cast_b_yellow_review: float = 31.0
    color_cast_b_yellow_fail: float = 38.0
    color_cast_a_green_review: float = 0.0
    color_cast_a_green_fail: float = -4.0
    color_cast_a_red_review: float = 27.0
    color_cast_a_red_fail: float = 34.0

    # Face completeness (raw_bbox clipping & anatomical margins; hijab-friendly, no hair/ear requirement)
    # Empirically calibrated: real PASS clipped_area_frac max=0.03
    face_clip_area_review: float = 0.08
    face_clip_area_fail: float = 0.18
    face_clip_side_review: float = 0.08
    face_clip_side_fail: float = 0.16
    min_forehead_eye_ratio: float = 0.18
    min_chin_mouth_ratio: float = 0.14
    min_cheek_side_ratio: float = 0.10
    min_face_aspect_ratio: float = 0.45
    max_face_aspect_ratio: float = 1.45

    # Relative face bounding box area (bbox_area / image_area)
    min_face_area_fail: float = 0.020
    min_face_area_review: float = 0.050
    # Extreme tight crop (face bbox touches >=3 image borders or exceeds ratio with truncated landmarks)
    extreme_crop_area_review: float = 0.88

    # Face detection confidence
    min_confidence_fail: float = 0.70
    min_confidence_review: float = 0.82

    # Dataset artifacts
    black_border_pixel_max: int = 10
    black_border_frame_fraction: float = 0.06
    black_border_review_ratio: float = 0.03
    black_border_fail_ratio: float = 0.25

    watermark_review_score: float = 4.2
    watermark_fail_score: float = 11.5


@dataclass(frozen=True)
class FaceCropConfig:
    """Contextual face crop settings for Personal Color (preserves face, eyes, brows, and hair)."""

    output_size: tuple[int, int] = (256, 256)
    jpeg_quality: int = 94
    # Asymmetric expansion ratios around detected face width/height
    expand_top: float = 0.42
    expand_bottom: float = 0.18
    expand_left: float = 0.28
    expand_right: float = 0.28
    # Gentle eye-line roll alignment prior to cropping
    enable_roll_alignment: bool = True
    max_alignment_deg: float = 24.0


@dataclass(frozen=True)
class SkinROIConfig:
    """Multi-zone facial Skin ROI extraction settings for Skin Tone."""

    tile_size: int = 64  # Each of the 4 zones rendered as 64x64 in a 128x128 2x2 audit tile
    jpeg_quality: int = 94
    min_zone_valid_pixels: int = 30
    min_zone_valid_fraction: float = 0.20
    min_valid_zones_for_pass: int = 2
    min_total_valid_pixels: int = 120
    max_zone_mad_luma: float = 32.0
    require_at_least_one_cheek: bool = True

    # Broadband human skin chromatic bounds (inclusive across MST 1..10 Light to Deep)
    y_min: float = 16.0
    y_max: float = 244.0
    cb_min: float = 72.0
    cb_max: float = 142.0
    cr_min: float = 126.0
    cr_max: float = 186.0

    # Trim extreme shadow/hair & specular highlight percentiles inside each candidate ROI before median
    luma_low_trim_percentile: float = 15.0
    luma_high_trim_percentile: float = 90.0


@dataclass(frozen=True)
class PreprocessingConfig:
    """Top-level Stage 2 preprocessing configuration."""

    face_detector: FaceDetectorConfig = field(default_factory=FaceDetectorConfig)
    orientation: OrientationConfig = field(default_factory=OrientationConfig)
    quality_gate: QualityGateConfig = field(default_factory=QualityGateConfig)
    face_crop: FaceCropConfig = field(default_factory=FaceCropConfig)
    skin_roi: SkinROIConfig = field(default_factory=SkinROIConfig)

    processed_root: Path = DATASET_DIR / "processed"
    pc_crops_dir: Path = DATASET_DIR / "processed" / "personal_color" / "face_crops"
    pc_skin_features_csv: Path = DATASET_DIR / "processed" / "personal_color" / "skin_roi_audit_features.csv"
    st_tiles_dir: Path = DATASET_DIR / "processed" / "skintone" / "roi_tiles"
    st_skin_features_csv: Path = DATASET_DIR / "processed" / "skintone" / "skin_roi_features.csv"

    pc_source_manifest: Path = MANIFEST_DIR / "personal_color_manifest.csv"
    st_source_manifest: Path = MANIFEST_DIR / "skintone_manifest.csv"

    pc_output_manifest: Path = MANIFEST_DIR / "personal_color_preprocessing_manifest.csv"
    st_output_manifest: Path = MANIFEST_DIR / "skintone_preprocessing_manifest.csv"
    unified_output_manifest: Path = MANIFEST_DIR / "preprocessing_manifest.csv"

    samples_dir: Path = REPORTS_DIR / "preprocessing_samples"
    summary_json: Path = REPORTS_DIR / "stage2_preprocessing_summary.json"

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        return {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in raw.items()
        }


DEFAULT_PREPROCESSING_CONFIG = PreprocessingConfig()
