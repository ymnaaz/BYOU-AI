"""Visual Validation Sample Generator (`src/preprocessing/visual_validation.py`).

Generates human-inspectable comparison boards in `reports/preprocessing_samples/`
covering all required Stage 2 scenarios:
1. `01_normal_image_pipeline.jpg`
2. `02_rotated_before_after.jpg`
3. `03_personal_color_face_crops_grid.jpg`
4. `04_skintone_4zone_roi_extraction.jpg`
5. `05_watermark_detected_samples.jpg`
6. `06_black_border_samples.jpg`
7. `07_multi_face_rejected_samples.jpg`
8. `08_low_quality_blur_exposure_samples.jpg`
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

if __package__:
    from ..project_paths import PROJECT_ROOT, to_posix_relpath
    from .config import DEFAULT_PREPROCESSING_CONFIG, PreprocessingConfig
    from .face_crop import FaceCropper
    from .face_detector import FaceDetector
    from .orientation import OrientationCanonicalizer, load_bgr_with_exif_check
    from .skin_roi import SkinROIExtractor
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.project_paths import PROJECT_ROOT, to_posix_relpath
    from src.preprocessing.config import DEFAULT_PREPROCESSING_CONFIG, PreprocessingConfig
    from src.preprocessing.face_crop import FaceCropper
    from src.preprocessing.face_detector import FaceDetector
    from src.preprocessing.orientation import OrientationCanonicalizer, load_bgr_with_exif_check
    from src.preprocessing.skin_roi import SkinROIExtractor


PANEL_SIZE = 260
HEADER_H = 44


def _make_labeled_card(bgr: np.ndarray, title: str, subtitle: str = "", border_bgr=(70, 70, 70)) -> np.ndarray:
    resized = cv2.resize(bgr, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_AREA)
    header = np.full((HEADER_H, PANEL_SIZE, 3), (28, 28, 32), dtype=np.uint8)
    cv2.putText(
        header,
        title[:34],
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            header,
            subtitle[:38],
            (8, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
    card = np.vstack([header, resized])
    cv2.rectangle(card, (0, 0), (card.shape[1] - 1, card.shape[0] - 1), border_bgr, 2)
    return card


def _draw_detection_overlay(bgr: np.ndarray, det) -> np.ndarray:
    vis = bgr.copy()
    for idx, f in enumerate(det.all_faces):
        x, y, w, h = f.bbox
        col = (40, 220, 40) if det.face_count == 1 else (30, 80, 245)
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
        cv2.putText(
            vis,
            f"#{idx+1} {f.confidence:.2f}",
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            col,
            2,
            cv2.LINE_AA,
        )
        for pt in f.landmarks.values():
            cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 255, 255), -1)
    return vis


def _save_jpg(img: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if not ok:
        raise RuntimeError(f"Failed encoding {path}")
    path.write_bytes(buf.tobytes())
    return to_posix_relpath(path)


def generate_visual_samples(config: PreprocessingConfig | None = None) -> list[str]:
    cfg = config or DEFAULT_PREPROCESSING_CONFIG
    out_dir = cfg.samples_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pc_df = pd.read_csv(cfg.pc_output_manifest)
    st_df = pd.read_csv(cfg.st_output_manifest)
    st_feat = pd.read_csv(cfg.st_skin_features_csv).set_index("image_path")

    detector = FaceDetector(cfg.face_detector)
    canonicalizer = OrientationCanonicalizer(detector, cfg.orientation)
    cropper = FaceCropper(cfg.face_crop)
    roi_extractor = SkinROIExtractor(cfg.skin_roi)

    saved_paths: list[str] = []

    # 1. Normal image end-to-end pipeline
    normal_cand = pc_df[
        (pc_df["quality_status"] == "PASS")
        & (pc_df["orientation_status"] == "upright")
        & (pc_df["skin_roi_status"] == "VALID")
        & (pc_df["processed_path"] != "")
    ].iloc[0]
    raw_bgr, ex, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / normal_cand["image_path"]))
    or_res = canonicalizer.canonicalize(raw_bgr, ex)
    crop_res = cropper.extract(or_res)
    roi_res = roi_extractor.extract(or_res, build_tile=True)
    roi_vis = roi_extractor.render_annotated_face(or_res, roi_res)

    board_1 = np.hstack(
        [
            _make_labeled_card(raw_bgr, "1. Original Upright", f"{normal_cand['dataset_source']} ({normal_cand['class']})"),
            _make_labeled_card(_draw_detection_overlay(or_res.corrected_bgr, or_res.face_detection), "2. Face & 5 Landmarks", f"conf={normal_cand['face_confidence']:.3f} PASS", (40, 200, 40)),
            _make_labeled_card(crop_res.crop_bgr, "3. PC Face+Hair+Brows Crop", "256x256 contextual crop", (220, 180, 40)),
            _make_labeled_card(roi_vis, "4. Skin ROI 4-Zone Audit", f"zones={roi_res.valid_zone_count}/4 hex={roi_res.hex_str}", (40, 200, 120)),
        ]
    )
    saved_paths.append(_save_jpg(board_1, out_dir / "01_normal_image_pipeline.jpg"))

    # 2. Rotated images Before -> After -> Face Crop (90 CW, 90 CCW, 180 upside-down)
    rot_rows = []
    for corr_type in ("rotate_90_cw", "rotate_90_ccw", "rotate_180"):
        sub = pc_df[
            (pc_df["orientation_correction"] == corr_type)
            & (pc_df["processed_path"] != "")
        ]
        if not sub.empty:
            rot_rows.append(sub.iloc[0])

    rot_strips = []
    for r in rot_rows:
        orig_bgr, ex, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["image_path"]))
        o_res = canonicalizer.canonicalize(orig_bgr, ex)
        c_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["processed_path"]))
        strip = np.hstack(
            [
                _make_labeled_card(orig_bgr, f"Before ({r['original_orientation']})", r["dataset_source"], (40, 80, 220)),
                _make_labeled_card(_draw_detection_overlay(o_res.corrected_bgr, o_res.face_detection), f"Canonicalized ({r['orientation_correction']})", f"conf={r['face_confidence']:.3f}", (40, 200, 40)),
                _make_labeled_card(c_bgr, "Resulting PC Face Crop", f"class={r['class']} status={r['quality_status']}", (220, 180, 40)),
            ]
        )
        rot_strips.append(strip)
    if rot_strips:
        saved_paths.append(_save_jpg(np.vstack(rot_strips), out_dir / "02_rotated_before_after.jpg"))

    # 3. Personal Color Contextual Face Crops across 4 Seasons (Spring, Summer, Autumn, Winter)
    season_cards = []
    for season in ("Spring", "Summer", "Autumn", "Winter"):
        sub = pc_df[
            (pc_df["class"] == season)
            & (pc_df["quality_status"] == "PASS")
            & (pc_df["processed_path"] != "")
        ].head(2)
        for _, r in sub.iterrows():
            c_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["processed_path"]))
            season_cards.append(
                _make_labeled_card(
                    c_bgr,
                    f"PC Crop: {season}",
                    f"{r['dataset_source']} | split={r['split']}",
                    (200, 170, 50),
                )
            )
    if len(season_cards) >= 4:
        half = len(season_cards) // 2
        grid_3 = np.vstack([np.hstack(season_cards[:half]), np.hstack(season_cards[half : 2 * half])])
        saved_paths.append(_save_jpg(grid_3, out_dir / "03_personal_color_face_crops_grid.jpg"))

    # 4. Skin Tone 4-Zone ROI Extraction across Light, Medium, Deep
    st_strips = []
    for tone in ("Light", "Medium", "Deep"):
        sub = st_df[
            (st_df["class"] == tone)
            & (st_df["skin_roi_status"] == "VALID")
            & (st_df["processed_path"] != "")
        ]
        if sub.empty:
            continue
        r = sub.iloc[0]
        orig_bgr, ex, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["image_path"]))
        o_res = canonicalizer.canonicalize(orig_bgr, ex)
        roi_r = roi_extractor.extract(o_res, build_tile=True)
        vis_face = roi_extractor.render_annotated_face(o_res, roi_r)
        tile_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["processed_path"]))
        frow = st_feat.loc[r["image_path"]]
        st_strips.append(
            np.hstack(
                [
                    _make_labeled_card(orig_bgr, f"SkinTone Input ({tone})", f"{r['source_group']}"),
                    _make_labeled_card(vis_face, "4-Zone ROI Overlay", f"valid={roi_r.valid_zone_count}/4 px={roi_r.total_valid_skin_pixels}", (40, 200, 40)),
                    _make_labeled_card(tile_bgr, "2x2 Masked Skin Tile", f"L*={frow['L']:.1f} ITA={frow['ITA']:.1f} {frow['hex_str']}", (80, 190, 240)),
                ]
            )
        )
    if st_strips:
        saved_paths.append(_save_jpg(np.vstack(st_strips), out_dir / "04_skintone_4zone_roi_extraction.jpg"))

    # 5. Watermark detected samples
    wm_sub = pc_df[
        pc_df["quality_flags"].astype(str).str.contains("watermark")
        & (pc_df["processed_path"] != "")
    ].sort_values("watermark_score", ascending=False).head(3)
    wm_strips = []
    for _, r in wm_sub.iterrows():
        orig_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["image_path"]))
        c_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["processed_path"]))
        wm_strips.append(
            np.hstack(
                [
                    _make_labeled_card(orig_bgr, f"Watermark Input (score={r['watermark_score']:.1f})", f"status={r['quality_status']}", (30, 160, 240)),
                    _make_labeled_card(c_bgr, "Face Crop (Corner WM Excluded)", f"{r['dataset_source']} ({r['class']})", (40, 200, 40)),
                ]
            )
        )
    if wm_strips:
        saved_paths.append(_save_jpg(np.vstack(wm_strips), out_dir / "05_watermark_detected_samples.jpg"))

    # 6. Black border samples
    bb_sub = pc_df[
        (pc_df["black_border_ratio"] >= 0.06) & (pc_df["processed_path"] != "")
    ].sort_values("black_border_ratio", ascending=False).head(3)
    bb_strips = []
    for _, r in bb_sub.iterrows():
        orig_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["image_path"]))
        c_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["processed_path"]))
        bb_strips.append(
            np.hstack(
                [
                    _make_labeled_card(orig_bgr, f"Black Border ({r['black_border_ratio']*100:.1f}%)", f"status={r['quality_status']}", (30, 160, 240)),
                    _make_labeled_card(c_bgr, "Face Crop Centered on Subject", f"corr={r['orientation_correction']}", (40, 200, 40)),
                ]
            )
        )
    if bb_strips:
        saved_paths.append(_save_jpg(np.vstack(bb_strips), out_dir / "06_black_border_samples.jpg"))

    # 7. Multi-face rejected samples (never silently chosen)
    mf_sub = pc_df[pc_df["face_count"] > 1].head(4)
    mf_cards = []
    for _, r in mf_sub.iterrows():
        orig_bgr, ex, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["image_path"]))
        o_res = canonicalizer.canonicalize(orig_bgr, ex)
        vis_mf = _draw_detection_overlay(o_res.corrected_bgr, o_res.face_detection)
        mf_cards.append(
            _make_labeled_card(
                vis_mf,
                f"Multi-Face ({r['face_count']} faces) -> FAIL",
                "Not cropped (ambiguous subject)",
                (30, 50, 235),
            )
        )
    if mf_cards:
        saved_paths.append(_save_jpg(np.hstack(mf_cards), out_dir / "07_multi_face_rejected_samples.jpg"))

    # 8. Low-quality (severe blur / dark / overexposed) samples
    blur_sub = pc_df.sort_values("blur_score", ascending=True).head(2)
    dark_sub = pc_df.sort_values("brightness", ascending=True).head(1)
    bright_sub = pc_df.sort_values("brightness", ascending=False).head(1)
    lq_df = pd.concat([blur_sub, dark_sub, bright_sub], ignore_index=True)
    lq_cards = []
    for _, r in lq_df.iterrows():
        orig_bgr, _, _ = load_bgr_with_exif_check(str(PROJECT_ROOT / r["image_path"]))
        lq_cards.append(
            _make_labeled_card(
                orig_bgr,
                f"Low Quality -> {r['quality_status']}",
                f"blur={r['blur_score']:.1f} luma={r['brightness']:.1f}",
                (30, 120, 240),
            )
        )
    if lq_cards:
        saved_paths.append(_save_jpg(np.hstack(lq_cards), out_dir / "08_low_quality_blur_exposure_samples.jpg"))

    return saved_paths


if __name__ == "__main__":
    paths = generate_visual_samples()
    print("Generated visual validation boards:")
    for p in paths:
        print(" -", p)
