"""Stage 1 Dataset Audit & Cross-Dataset Leakage Analysis Tool for BYOU-AI.

Performs non-destructive auditing across:
- Personal Color Dataset 1 (dataset/personal color_dataset 1)
- Personal Color Dataset 2 (dataset/personal color_dataset 2)
- Personal Color Dataset 3 (dataset/personal color_dataset 3)
- Undertone Dataset 1      (dataset/undertone_dataset 1)
- Skin Tone Dataset 1      (dataset/skintone_dataset 1 - summary inventory check)

Outputs structured CSV/JSON artifacts and Markdown audit reports into reports/.
Never deletes or modifies any dataset image or model file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import ExifTags, Image

cv2.setNumThreads(1)

if __package__:
    from .project_paths import DATASET_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_paths import DATASET_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SEASON_CANONICAL_MAP = {
    # Dataset 1
    "spring": "Spring",
    "summer": "Summer",
    "fall": "Autumn",
    "winter": "Winter",
    # Dataset 2
    "springwarm": "Spring",
    "summercool": "Summer",
    "fallwarm": "Autumn",
    "wintercool": "Winter",
    # Dataset 3 (Spanish)
    "primavera": "Spring",
    "verano": "Summer",
    "otono": "Autumn",
    "invierno": "Winter",
}

D4_TRANSFORM_NAMES = (
    "orig",
    "rot90_cw",
    "rot180",
    "rot270_cw",
    "flip_h",
    "flip_v",
    "transpose",
    "transverse",
)

_THREAD_LOCAL = threading.local()

EXIF_ORIENTATION_TAG = next(
    (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), 274
)


def _get_yunet_model_path() -> Path | None:
    candidates = [
        PROJECT_ROOT / ".venv" / "cache" / "face_detection_yunet_2023mar.onnx",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _get_thread_detectors():
    if not hasattr(_THREAD_LOCAL, "initialized"):
        yunet_path = _get_yunet_model_path()
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            _THREAD_LOCAL.yunet = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), 0.55, 0.3, 5000
            )
        else:
            _THREAD_LOCAL.yunet = None

        haar_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        _THREAD_LOCAL.haar = cv2.CascadeClassifier(haar_path)
        _THREAD_LOCAL.initialized = True
    return _THREAD_LOCAL.yunet, _THREAD_LOCAL.haar


def compute_dhash_256_hex(gray_arr: np.ndarray) -> str:
    pil_gray = Image.fromarray(gray_arr).resize((17, 16), Image.Resampling.BILINEAR)
    px = np.asarray(pil_gray, dtype=np.float32)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    packed = np.packbits(bits.astype(np.uint8))
    return packed.tobytes().hex()


def hex_hamming_distance(hex_a: str, hex_b: str) -> int:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return 999
    xor_val = int(hex_a, 16) ^ int(hex_b, 16)
    return xor_val.bit_count()


def compute_d4_phashes(pil_rgb: Image.Image) -> dict[str, str]:
    """Compute 64-bit pHash across all 8 dihedral (rotation + flip) symmetries."""
    small = pil_rgb.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small)
    variants = {
        "orig": arr,
        "rot90_cw": np.rot90(arr, k=3),
        "rot180": np.rot90(arr, k=2),
        "rot270_cw": np.rot90(arr, k=1),
        "flip_h": np.fliplr(arr),
        "flip_v": np.flipud(arr),
        "transpose": arr.T,
        "transverse": np.rot90(np.fliplr(arr), k=1),
    }
    return {
        name: str(imagehash.phash(Image.fromarray(v)))
        for name, v in variants.items()
    }


def _detect_faces_single_view(bgr_320: np.ndarray) -> list[dict[str, float]]:
    yunet, haar = _get_thread_detectors()
    faces_out: list[dict[str, float]] = []
    if yunet is not None:
        yunet.setInputSize((320, 320))
        _, raw_faces = yunet.detect(bgr_320)
        if raw_faces is not None:
            for f in raw_faces:
                x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                re_x, re_y = float(f[4]), float(f[5])
                le_x, le_y = float(f[6]), float(f[7])
                nt_x, nt_y = float(f[8]), float(f[9])
                rm_x, rm_y = float(f[10]), float(f[11])
                lm_x, lm_y = float(f[12]), float(f[13])
                score = float(f[14])

                eye_cx, eye_cy = (re_x + le_x) * 0.5, (re_y + le_y) * 0.5
                mouth_cx, mouth_cy = (rm_x + lm_x) * 0.5, (rm_y + lm_y) * 0.5
                # In image coordinates (+y downward), upright face has mouth below eyes (dy > 0)
                # and left_eye (subject's left = viewer's right) has le_x > re_x (dx > 0).
                dx_eye = le_x - re_x
                dy_eye = le_y - re_y
                roll_deg = math.degrees(math.atan2(dy_eye, dx_eye))
                eye_to_mouth_dy = mouth_cy - eye_cy

                area_ratio = max(0.0, w * h) / float(320 * 320)
                faces_out.append(
                    {
                        "score": score,
                        "area_ratio": area_ratio,
                        "roll_deg": roll_deg,
                        "eye_to_mouth_dy": eye_to_mouth_dy,
                        "nose_rel_y": nt_y - eye_cy,
                    }
                )
    else:
        gray = cv2.cvtColor(bgr_320, cv2.COLOR_BGR2GRAY)
        rects = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
        for (x, y, w, h) in rects:
            faces_out.append(
                {
                    "score": 0.75,
                    "area_ratio": float(w * h) / float(320 * 320),
                    "roll_deg": 0.0,
                    "eye_to_mouth_dy": float(h) * 0.35,
                    "nose_rel_y": float(h) * 0.18,
                }
            )
    faces_out.sort(key=lambda d: (d["score"], d["area_ratio"]), reverse=True)
    return faces_out


def analyze_face_and_orientation(
    bgr: np.ndarray, thorough_rotations: bool = True
) -> dict[str, Any]:
    """Detect faces and infer upright vs rotated (90 CW/CCW) vs upside-down orientation."""
    bgr_0 = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR)
    faces_0 = _detect_faces_single_view(bgr_0)
    strong_0 = [f for f in faces_0 if f["score"] >= 0.68 and f["area_ratio"] >= 0.012]

    best_rot = 0
    best_faces = strong_0 if strong_0 else faces_0
    best_top_score = best_faces[0]["score"] if best_faces else 0.0

    # Check 90/180/270 rotations when requested (Dataset 2) or when upright score < 0.90 / tilted
    # (Sideways 90-deg faces often score 0.78-0.88 on 0-deg view vs 0.94+ when rotated upright)
    need_rot_probe = thorough_rotations or (best_top_score < 0.90) or (
        bool(best_faces) and abs(best_faces[0]["roll_deg"]) > 28.0
    )

    if need_rot_probe:
        rot_codes = [
            (90, cv2.ROTATE_90_CLOCKWISE),
            (180, cv2.ROTATE_180),
            (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]
        for deg_applied, code in rot_codes:
            rotated = cv2.rotate(bgr_0, code)
            cand = _detect_faces_single_view(rotated)
            if cand and cand[0]["score"] > best_top_score + 0.06:
                best_top_score = cand[0]["score"]
                best_rot = deg_applied
                best_faces = cand

    valid_faces = [f for f in best_faces if f["score"] >= 0.65 and f["area_ratio"] >= 0.010]
    face_count = len(valid_faces)

    if face_count == 0:
        return {
            "face_count": 0,
            "face_confidence": round(best_top_score, 4),
            "face_area_ratio": 0.0,
            "head_roll_deg": 0.0,
            "upright_after_cw_rot": -1,
            "orientation_status": "unknown_no_face",
        }

    primary = valid_faces[0]
    roll_in_best = primary["roll_deg"]

    # Map back from the rotation needed to make the image upright:
    # - If image became upright after 180 deg rotation -> original image is upside_down (180 deg)
    # - If image became upright after 90 CW rotation   -> original image was rotated 90 CCW (270 CW)
    # - If image became upright after 270 CW rotation  -> original image was rotated 90 CW
    if best_rot == 180:
        orientation_status = "upside_down"
    elif best_rot == 90:
        orientation_status = "rotated_90_ccw"
    elif best_rot == 270:
        orientation_status = "rotated_90_cw"
    else:
        if abs(roll_in_best) > 135.0 or primary["eye_to_mouth_dy"] < -5.0:
            orientation_status = "upside_down"
        elif roll_in_best > 55.0:
            orientation_status = "rotated_90_cw"
        elif roll_in_best < -55.0:
            orientation_status = "rotated_90_ccw"
        elif abs(roll_in_best) > 22.0:
            orientation_status = "tilted"
        else:
            orientation_status = "upright"

    return {
        "face_count": face_count,
        "face_confidence": round(float(primary["score"]), 4),
        "face_area_ratio": round(float(primary["area_ratio"]), 4),
        "head_roll_deg": round(float(roll_in_best), 2),
        "upright_after_cw_rot": int(best_rot),
        "orientation_status": orientation_status,
    }


def analyze_quality_watermark_background(rgb: np.ndarray) -> dict[str, Any]:
    """Compute blur, exposure, black rotation border, corner watermark score, and background color."""
    h, w, _ = rgb.shape
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1. Black border ratio along outer 6% frame (detects Roboflow rotation/shear black triangles)
    pad_y = max(2, int(h * 0.06))
    pad_x = max(2, int(w * 0.06))
    frame_mask = np.zeros((h, w), dtype=bool)
    frame_mask[:pad_y, :] = True
    frame_mask[-pad_y:, :] = True
    frame_mask[:, :pad_x] = True
    frame_mask[:, -pad_x:] = True

    near_black = (rgb[:, :, 0] < 10) & (rgb[:, :, 1] < 10) & (rgb[:, :, 2] < 10)
    black_border_ratio = float(np.count_nonzero(near_black & frame_mask)) / float(
        np.count_nonzero(frame_mask)
    )

    # 2. Sharpness (Laplacian variance on central non-border area) & exposure
    cy1, cy2 = int(h * 0.12), int(h * 0.88)
    cx1, cx2 = int(w * 0.12), int(w * 0.88)
    center_gray = gray[cy1:cy2, cx1:cx2]
    lap_var = float(cv2.Laplacian(center_gray, cv2.CV_64F).var())
    brightness_mean = float(center_gray.mean())
    dark_ratio = float(np.mean(center_gray < 25))
    overexposed_ratio = float(np.mean(center_gray > 245))

    # 3. Corner watermark / press logo text-stroke heuristic
    # Press watermarks (Dispatch, STAR, Newsen, OSEN, blog tags) sit in one of the 4 corners
    # with sharp high-contrast thin strokes (high morphological top-hat/black-hat + Sobel energy).
    ch, cw = max(24, int(h * 0.22)), max(24, int(w * 0.22))
    corners = [
        (0, ch, 0, cw),
        (0, ch, w - cw, w),
        (h - ch, h, 0, cw),
        (h - ch, h, w - cw, w),
    ]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    max_wm_score = 0.0
    for y1, y2, x1, x2 in corners:
        patch_g = gray[y1:y2, x1:x2]
        patch_nb = ~near_black[y1:y2, x1:x2]
        # Erode non-black mask slightly so black-border seam does not trigger false strokes
        valid_mask = cv2.erode(patch_nb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        valid_cnt = int(np.count_nonzero(valid_mask))
        if valid_cnt < 200:
            continue
        tophat = cv2.morphologyEx(patch_g, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(patch_g, cv2.MORPH_BLACKHAT, kernel)
        stroke_resp = np.maximum(tophat, blackhat)
        # Sharp bright/dark glyph pixels with strong local stroke contrast
        strong_strokes = (stroke_resp > 48) & (
            (patch_g > 215) | (patch_g < 35)
        ) & valid_mask
        stroke_ratio = float(np.count_nonzero(strong_strokes)) / float(valid_cnt)

        # Connected-component check: text/logos form multiple compact glyph blobs
        if 0.008 <= stroke_ratio <= 0.22:
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                strong_strokes.astype(np.uint8), connectivity=8
            )
            glyph_like = 0
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                if 6 <= area <= 1800 and bw_c < cw * 0.85 and bh_c < ch * 0.85:
                    glyph_like += 1
            score = stroke_ratio * 100.0 + min(glyph_like, 30) * 0.35
            if glyph_like >= 5 and score > max_wm_score:
                max_wm_score = score

    watermark_suspect = bool(max_wm_score >= 4.2)

    # 4. Upper-corner background uniformity & mean color (detects solid Pantone/studio backdrops in PC3
    # while avoiding shoulders/hair in the lower half and black rotation triangles at the outer rim)
    uc_h = max(8, int(h * 0.24))
    uc_w = max(8, int(w * 0.22))
    bg_mask = np.zeros((h, w), dtype=bool)
    bg_mask[:uc_h, :uc_w] = True
    bg_mask[:uc_h, w - uc_w :] = True
    bg_valid = bg_mask & (~near_black)

    if np.count_nonzero(bg_valid) >= 60:
        bg_pixels = rgb[bg_valid].astype(np.float32)
        bg_med = np.median(bg_pixels, axis=0)
        dist_to_med = np.linalg.norm(bg_pixels - bg_med, axis=1)
        bg_uniform_ratio = float(np.mean(dist_to_med < 14.0))
        bg_r, bg_g, bg_b = float(bg_med[0]), float(bg_med[1]), float(bg_med[2])
    else:
        bg_uniform_ratio = 0.0
        bg_r, bg_g, bg_b = 0.0, 0.0, 0.0

    return {
        "sharpness_laplacian": round(lap_var, 2),
        "brightness_mean": round(brightness_mean, 2),
        "dark_ratio": round(dark_ratio, 4),
        "overexposed_ratio": round(overexposed_ratio, 4),
        "black_border_ratio": round(black_border_ratio, 4),
        "watermark_score": round(max_wm_score, 3),
        "watermark_suspect": watermark_suspect,
        "bg_uniform_ratio": round(bg_uniform_ratio, 4),
        "bg_solid_backdrop": bool(bg_uniform_ratio >= 0.65),
        "bg_r": round(bg_r, 1),
        "bg_g": round(bg_g, 1),
        "bg_b": round(bg_b, 1),
    }


def collect_dataset_entries() -> list[dict[str, Any]]:
    """Enumerate all image records and raw labels from PC Datasets 1, 2, 3 and Undertone Dataset 1."""
    entries: list[dict[str, Any]] = []

    # 1. Personal Color Dataset 1 (CSV-annotated)
    pc1_root = DATASET_DIR / "personal color_dataset 1"
    for sp in ("train", "valid", "test"):
        csv_file = pc1_root / sp / "_classes.csv"
        label_lookup: dict[str, list[str]] = {}
        if csv_file.is_file():
            df = pd.read_csv(csv_file)
            df.columns = [c.strip() for c in df.columns]
            season_cols = ["fall", "spring", "summer", "winter"]
            for _, row in df.iterrows():
                fn = str(row["filename"]).strip()
                labs = [c for c in season_cols if int(row[c]) == 1]
                label_lookup[fn] = labs

        sp_dir = pc1_root / sp
        if not sp_dir.is_dir():
            continue
        for f in sorted(sp_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                labs = label_lookup.get(f.name, [])
                raw_label = labs[0] if len(labs) == 1 else ("MULTI:" + "|".join(labs) if labs else "UNLABELED")
                entries.append(
                    {
                        "abs_path": f,
                        "image_path": to_posix_relpath(f),
                        "filename": f.name,
                        "dataset_source": "personal_color_dataset_1",
                        "orig_split": sp,
                        "raw_label": raw_label,
                        "canonical_class": SEASON_CANONICAL_MAP.get(raw_label.lower(), ""),
                        "base_prefix": f.name.split(".rf.")[0],
                        "thorough_rotations": False,
                    }
                )

    # 2. Personal Color Dataset 2 (CSV-annotated)
    pc2_root = DATASET_DIR / "personal color_dataset 2"
    for sp in ("train", "valid", "test"):
        sp_dir = pc2_root / sp
        if not sp_dir.is_dir():
            continue
        csv_file = sp_dir / "_classes.csv"
        label_lookup = {}
        if csv_file.is_file():
            df = pd.read_csv(csv_file)
            df.columns = [c.strip() for c in df.columns]
            season_cols = ["fallWarm", "springWarm", "summerCool", "winterCool"]
            for _, row in df.iterrows():
                fn = str(row["filename"]).strip()
                labs = [c for c in season_cols if int(row[c]) == 1]
                label_lookup[fn] = labs

        for f in sorted(sp_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                labs = label_lookup.get(f.name, [])
                raw_label = labs[0] if len(labs) == 1 else ("MULTI:" + "|".join(labs) if labs else "UNLABELED")
                entries.append(
                    {
                        "abs_path": f,
                        "image_path": to_posix_relpath(f),
                        "filename": f.name,
                        "dataset_source": "personal_color_dataset_2",
                        "orig_split": sp,
                        "raw_label": raw_label,
                        "canonical_class": SEASON_CANONICAL_MAP.get(raw_label.lower(), ""),
                        "base_prefix": f.name.split(".rf.")[0],
                        "thorough_rotations": True,
                    }
                )

    # 3. Personal Color Dataset 3 (Folder-annotated)
    pc3_root = DATASET_DIR / "personal color_dataset 3"
    for sp in ("train", "valid", "test"):
        sp_dir = pc3_root / sp
        if not sp_dir.is_dir():
            continue
        for cls_dir in sorted(sp_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            raw_label = cls_dir.name
            for f in sorted(cls_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    entries.append(
                        {
                            "abs_path": f,
                            "image_path": to_posix_relpath(f),
                            "filename": f.name,
                            "dataset_source": "personal_color_dataset_3",
                            "orig_split": sp,
                            "raw_label": raw_label,
                            "canonical_class": SEASON_CANONICAL_MAP.get(raw_label.lower(), ""),
                            "base_prefix": f.name.split(".rf.")[0],
                            "thorough_rotations": False,
                        }
                    )

    # 4. Undertone Dataset 1 (Folder-annotated, audit-only)
    ut_root = DATASET_DIR / "undertone_dataset 1"
    if ut_root.is_dir():
        for cls_dir in sorted(ut_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            raw_label = cls_dir.name
            for f in sorted(cls_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    entries.append(
                        {
                            "abs_path": f,
                            "image_path": to_posix_relpath(f),
                            "filename": f.name,
                            "dataset_source": "undertone_dataset_1",
                            "orig_split": "unsplit",
                            "raw_label": raw_label,
                            "canonical_class": raw_label.capitalize(),
                            "base_prefix": f.stem,
                            "thorough_rotations": True,
                        }
                    )

    return entries


def audit_single_entry(entry: dict[str, Any]) -> dict[str, Any]:
    path: Path = entry["abs_path"]
    rec: dict[str, Any] = {
        "image_path": entry["image_path"],
        "filename": entry["filename"],
        "dataset_source": entry["dataset_source"],
        "orig_split": entry["orig_split"],
        "raw_label": entry["raw_label"],
        "canonical_class": entry["canonical_class"],
        "base_prefix": entry["base_prefix"],
        "file_size_bytes": 0,
        "readable": False,
        "corrupt_reason": "",
        "img_format": "",
        "color_mode": "",
        "width": 0,
        "height": 0,
        "exif_orientation": 1,
        "sha256": "",
        "pixel_md5": "",
        "phash_orig": "",
        "dhash_orig": "",
        "ahash_orig": "",
        "whash_orig": "",
        "dhash_256": "",
    }
    for tname in D4_TRANSFORM_NAMES:
        rec[f"phash_{tname}"] = ""

    try:
        raw_bytes = path.read_bytes()
        rec["file_size_bytes"] = len(raw_bytes)
        rec["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

        with Image.open(path) as img_verify:
            img_verify.verify()

        with Image.open(path) as img:
            rec["img_format"] = str(img.format or "")
            rec["color_mode"] = str(img.mode or "")
            rec["width"], rec["height"] = img.size
            exif = img.getexif()
            if exif and EXIF_ORIENTATION_TAG in exif:
                rec["exif_orientation"] = int(exif[EXIF_ORIENTATION_TAG])

            pil_rgb = img.convert("RGB")
            rgb = np.asarray(pil_rgb, dtype=np.uint8)

        rec["readable"] = True
        rec["pixel_md5"] = hashlib.md5(rgb.tobytes()).hexdigest()

        rec["phash_orig"] = str(imagehash.phash(pil_rgb))
        rec["dhash_orig"] = str(imagehash.dhash(pil_rgb))
        rec["ahash_orig"] = str(imagehash.average_hash(pil_rgb))
        rec["whash_orig"] = str(imagehash.whash(pil_rgb))

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rec["dhash_256"] = compute_dhash_256_hex(gray)

        d4_map = compute_d4_phashes(pil_rgb)
        for tname, hval in d4_map.items():
            rec[f"phash_{tname}"] = hval

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        face_info = analyze_face_and_orientation(
            bgr, thorough_rotations=bool(entry["thorough_rotations"])
        )
        qual_info = analyze_quality_watermark_background(rgb)

        rec.update(face_info)
        rec.update(qual_info)

    except Exception as exc:
        rec["readable"] = False
        rec["corrupt_reason"] = f"{type(exc).__name__}: {exc}"
        rec.update(
            {
                "face_count": 0,
                "face_confidence": 0.0,
                "face_area_ratio": 0.0,
                "head_roll_deg": 0.0,
                "upright_after_cw_rot": -1,
                "orientation_status": "corrupt",
                "sharpness_laplacian": 0.0,
                "brightness_mean": 0.0,
                "dark_ratio": 0.0,
                "overexposed_ratio": 0.0,
                "black_border_ratio": 0.0,
                "watermark_score": 0.0,
                "watermark_suspect": False,
                "bg_uniform_ratio": 0.0,
                "bg_solid_backdrop": False,
                "bg_r": 0.0,
                "bg_g": 0.0,
                "bg_b": 0.0,
            }
        )
    return rec


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def best_d4_distance(row_a: dict[str, Any], row_b: dict[str, Any]) -> tuple[int, str]:
    """Minimum 64-bit pHash Hamming distance between row_a(orig) and all 8 D4 symmetries of row_b."""
    ha = row_a["phash_orig"]
    if not ha or not row_b["phash_orig"]:
        return 999, "none"
    ha_int = int(ha, 16)
    best_d = 999
    best_t = "orig"
    for tname in D4_TRANSFORM_NAMES:
        hb = row_b[f"phash_{tname}"]
        if not hb:
            continue
        d = (ha_int ^ int(hb, 16)).bit_count()
        if d < best_d:
            best_d = d
            best_t = tname
    return best_d, best_t


def assign_source_groups_and_detect_flips(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign dataset-internal source_group and detect intra-group flips/rotations & PC3 hierarchy."""
    df = df.copy().reset_index(drop=True)
    n = len(df)
    source_groups = [""] * n
    sibling_transform = ["self_or_singleton"] * n
    sibling_hamming = [0] * n
    flip_suspect = [False] * n

    # --- Dataset 1: base_prefix is reused across classes (e.g., img13_jpg in 4 classes).
    # Cluster within each base_prefix using 256-bit dHash <= 22 or 64-bit pHash <= 10.
    pc1_idx = df.index[df["dataset_source"] == "personal_color_dataset_1"].tolist()
    uf_pc1 = UnionFind(len(pc1_idx))
    by_pref_pc1: dict[str, list[int]] = defaultdict(list)
    for local_i, global_i in enumerate(pc1_idx):
        by_pref_pc1[str(df.at[global_i, "base_prefix"])].append(local_i)

    for _, loc_list in by_pref_pc1.items():
        for i in range(len(loc_list)):
            gi = pc1_idx[loc_list[i]]
            for j in range(i + 1, len(loc_list)):
                gj = pc1_idx[loc_list[j]]
                d256 = hex_hamming_distance(str(df.at[gi, "dhash_256"]), str(df.at[gj, "dhash_256"]))
                d64 = hex_hamming_distance(str(df.at[gi, "phash_orig"]), str(df.at[gj, "phash_orig"]))
                if d256 <= 22 or d64 <= 10:
                    uf_pc1.union(loc_list[i], loc_list[j])

    pc1_clusters: dict[int, list[int]] = defaultdict(list)
    for local_i, global_i in enumerate(pc1_idx):
        pc1_clusters[uf_pc1.find(local_i)].append(global_i)
    for cid, g_indices in enumerate(sorted(pc1_clusters.values(), key=lambda x: x[0]), start=1):
        sg_id = f"PC1_SRC_{cid:04d}"
        for gi in g_indices:
            source_groups[gi] = sg_id

    # --- Dataset 2: base_prefix uniquely identifies the 241 Roboflow source images!
    pc2_idx = df.index[df["dataset_source"] == "personal_color_dataset_2"].tolist()
    by_pref_pc2: dict[str, list[int]] = defaultdict(list)
    for gi in pc2_idx:
        by_pref_pc2[str(df.at[gi, "base_prefix"])].append(gi)

    for cid, (pref, g_indices) in enumerate(sorted(by_pref_pc2.items()), start=1):
        sg_id = f"PC2_SRC_{cid:04d}"
        # Pick upright reference image if available to diagnose flips/rotations among the 3 versions
        upright_candidates = [
            gi for gi in g_indices if df.at[gi, "orientation_status"] == "upright"
        ]
        ref_gi = upright_candidates[0] if upright_candidates else g_indices[0]
        ref_row = df.loc[ref_gi].to_dict()

        for gi in g_indices:
            source_groups[gi] = sg_id
            orient = str(df.at[gi, "orientation_status"])
            if gi == ref_gi:
                sibling_transform[gi] = "reference"
                sibling_hamming[gi] = 0
                if orient == "upside_down":
                    flip_suspect[gi] = True
            else:
                row_d = df.loc[gi].to_dict()
                dist, tname = best_d4_distance(row_d, ref_row)
                sibling_transform[gi] = tname
                sibling_hamming[gi] = int(dist)
                # Reflections in D4 are flip_h, flip_v, transpose, transverse
                if tname in ("flip_v", "transpose", "transverse") or orient == "upside_down":
                    flip_suspect[gi] = True
                elif tname == "flip_h" and dist <= 22:
                    # Horizontal mirror detected relative to reference sibling
                    flip_suspect[gi] = True

    # --- Dataset 3: Analyze BOTH Stage-2 crop clusters (~2,256-2,460 intermediate images)
    # AND True Root Source Prefixes (1,020 Captura/IMG root sources from double export _png_jpg.rf.)!
    pc3_idx = df.index[df["dataset_source"] == "personal_color_dataset_3"].tolist()
    by_pref_pc3: dict[str, list[int]] = defaultdict(list)
    for gi in pc3_idx:
        by_pref_pc3[str(df.at[gi, "base_prefix"])].append(gi)

    pc3_intermediate_crop_clusters = 0
    for cid, (pref, g_indices) in enumerate(sorted(by_pref_pc3.items()), start=1):
        sg_id = f"PC3_SRC_{cid:04d}"
        # Also count Stage-2 crop subclusters inside each prefix (same orientation, random crop 0-16%)
        uf_sub = UnionFind(len(g_indices))
        for i in range(len(g_indices)):
            gi = g_indices[i]
            for j in range(i + 1, len(g_indices)):
                gj = g_indices[j]
                # Same-orientation random 0-16% crop keeps phash_orig close (<= 16), whereas 90-deg rotation > 22
                d_orig = hex_hamming_distance(
                    str(df.at[gi, "phash_orig"]), str(df.at[gj, "phash_orig"])
                )
                if d_orig <= 16:
                    uf_sub.union(i, j)
        pc3_intermediate_crop_clusters += len({uf_sub.find(i) for i in range(len(g_indices))})

        upright_candidates = [
            gi for gi in g_indices if df.at[gi, "orientation_status"] == "upright"
        ]
        ref_gi = upright_candidates[0] if upright_candidates else g_indices[0]
        ref_row = df.loc[ref_gi].to_dict()

        for gi in g_indices:
            source_groups[gi] = sg_id
            if gi == ref_gi:
                sibling_transform[gi] = "reference"
                sibling_hamming[gi] = 0
            else:
                dist, tname = best_d4_distance(df.loc[gi].to_dict(), ref_row)
                sibling_transform[gi] = tname
                sibling_hamming[gi] = int(dist)
                if tname in ("flip_v", "transpose", "transverse") or str(df.at[gi, "orientation_status"]) == "upside_down":
                    flip_suspect[gi] = True

    # --- Undertone Dataset 1
    ut_idx = df.index[df["dataset_source"] == "undertone_dataset_1"].tolist()
    for cid, gi in enumerate(ut_idx, start=1):
        source_groups[gi] = f"UT1_SRC_{cid:04d}"

    df["source_group"] = source_groups
    df["sibling_d4_transform"] = sibling_transform
    df["sibling_d4_hamming"] = sibling_hamming
    df["flip_suspect"] = flip_suspect

    pc3_stats = {
        "total_images": len(pc3_idx),
        "naive_div3_estimate": round(len(pc3_idx) / 3.0, 2),
        "train_images": int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "train"))),
        "train_div3_sources": int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "train"))) // 3,
        "valid_images": int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "valid"))),
        "test_images": int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "test"))),
        "stage2_pre_crop_sources_exact": (
            int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "train"))) // 3
            + int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "valid")))
            + int(np.sum((df["dataset_source"] == "personal_color_dataset_3") & (df["orig_split"] == "test")))
        ),
        "stage2_phash_subclusters": pc3_intermediate_crop_clusters,
        "root_unique_prefixes": len(by_pref_pc3),
    }
    return df, pc3_stats


def detect_duplicates_and_person_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare all Personal Color images (PC1, PC2, PC3) to find exact & D4-perceptual duplicates
    both across datasets and across different source_groups within the same dataset.
    """
    df = df.copy().reset_index(drop=True)
    pc_mask = df["dataset_source"].isin(
        ["personal_color_dataset_1", "personal_color_dataset_2", "personal_color_dataset_3"]
    ) & df["readable"]
    pc_df = df[pc_mask].copy()

    # Build integer arrays for vectorized 64-bit D4 pHash comparison across all 7,914 PC images!
    idxs = pc_df.index.to_numpy()
    m = len(idxs)
    orig_u64 = np.array([int(df.at[i, "phash_orig"], 16) for i in idxs], dtype=np.uint64)
    d4_u64 = np.zeros((m, 8), dtype=np.uint64)
    for t_i, tname in enumerate(D4_TRANSFORM_NAMES):
        d4_u64[:, t_i] = np.array([int(df.at[i, f"phash_{tname}"], 16) for i in idxs], dtype=np.uint64)

    # Popcount lookup table for bytes
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # Map source_group -> unique integer for UnionFind to build person_group
    unique_sgs = sorted(set(df.loc[idxs, "source_group"]))
    sg_to_id = {sg: k for k, sg in enumerate(unique_sgs)}
    uf_sg = UnionFind(len(unique_sgs))

    dup_records: list[dict[str, Any]] = []

    # 1. Exact SHA256 & Pixel MD5 duplicates across different images
    for col_name, dup_kind in [("sha256", "exact_sha256"), ("pixel_md5", "exact_pixel_md5")]:
        by_hash: dict[str, list[int]] = defaultdict(list)
        for gi in idxs:
            h = str(df.at[gi, col_name])
            if h:
                by_hash[h].append(int(gi))
        for h, group in by_hash.items():
            if len(group) > 1:
                for a_pos in range(len(group)):
                    for b_pos in range(a_pos + 1, len(group)):
                        ga, gb = group[a_pos], group[b_pos]
                        sga, sgb = str(df.at[ga, "source_group"]), str(df.at[gb, "source_group"])
                        uf_sg.union(sg_to_id[sga], sg_to_id[sgb])
                        dup_records.append(
                            {
                                "match_type": dup_kind,
                                "d4_transform": "orig",
                                "phash_distance": 0,
                                "cross_dataset": df.at[ga, "dataset_source"] != df.at[gb, "dataset_source"],
                                "same_source_group": sga == sgb,
                                "class_conflict": df.at[ga, "canonical_class"] != df.at[gb, "canonical_class"],
                                "dataset_a": df.at[ga, "dataset_source"],
                                "dataset_b": df.at[gb, "dataset_source"],
                                "class_a": df.at[ga, "canonical_class"],
                                "class_b": df.at[gb, "canonical_class"],
                                "split_orig_a": df.at[ga, "orig_split"],
                                "split_orig_b": df.at[gb, "orig_split"],
                                "source_group_a": sga,
                                "source_group_b": sgb,
                                "image_a": df.at[ga, "image_path"],
                                "image_b": df.at[gb, "image_path"],
                            }
                        )

    # 2. Vectorized D4 perceptual hash comparison across all pairs from DIFFERENT source_groups,
    # followed by D4 central RGB + Sobel gradient correlation verification to separate true same-photo
    # / consecutive-frame duplicates from studio pose/silhouette similarities!
    sgs_arr = np.array([sg_to_id[str(df.at[i, "source_group"])] for i in idxs], dtype=np.int32)
    raw_sg_candidates: dict[tuple[int, int], tuple[int, int, int, int]] = {}

    for i in range(m - 1):
        xor_mat = orig_u64[i] ^ d4_u64[i + 1 :, :]
        bytes_view = xor_mat.view(np.uint8).reshape(-1, 8, 8)
        dists = lut[bytes_view].sum(axis=2)
        min_dists = dists.min(axis=1)

        hits = np.nonzero(min_dists <= 10)[0]
        if len(hits) == 0:
            continue
        ga = int(idxs[i])
        sga_idx = int(sgs_arr[i])
        for rel_j in hits:
            j = i + 1 + int(rel_j)
            sgb_idx = int(sgs_arr[j])
            if sga_idx == sgb_idx:
                continue
            d_val = int(min_dists[rel_j])
            t_idx = int(dists[rel_j].argmin())
            gb = int(idxs[j])
            pair_key = (min(sga_idx, sgb_idx), max(sga_idx, sgb_idx))
            prev = raw_sg_candidates.get(pair_key)
            if prev is None or d_val < prev[0]:
                raw_sg_candidates[pair_key] = (d_val, t_idx, ga, gb)

    patch_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _load_central_patch(gi: int) -> tuple[np.ndarray, np.ndarray]:
        if gi not in patch_cache:
            abs_p = PROJECT_ROOT / str(df.at[gi, "image_path"])
            with Image.open(abs_p) as im:
                rgb96 = np.asarray(
                    im.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            c_rgb = rgb96[16:80, 16:80]
            gray64 = cv2.cvtColor(c_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray64, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray64, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)
            patch_cache[gi] = (c_rgb, gmag)
        return patch_cache[gi]

    def _d4_list(arr: np.ndarray) -> list[np.ndarray]:
        return [
            arr,
            np.rot90(arr, k=3),
            np.rot90(arr, k=2),
            np.rot90(arr, k=1),
            np.fliplr(arr),
            np.flipud(arr),
            np.swapaxes(arr, 0, 1),
            np.rot90(np.fliplr(arr), k=1),
        ]

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a.ravel() - a.mean()
        b0 = b.ravel() - b.mean()
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        return float(np.dot(a0, b0) / denom) if denom > 1e-6 else 0.0

    verified_candidates: list[dict[str, Any]] = []
    for (sga_idx, sgb_idx), (d_val, t_idx, ga, gb) in raw_sg_candidates.items():
        rgb_a, gm_a = _load_central_patch(ga)
        rgb_b, gm_b = _load_central_patch(gb)
        best_sc, best_rc, best_gc, best_tname = -1.0, -1.0, -1.0, D4_TRANSFORM_NAMES[t_idx]
        for tname_cand, vb_rgb, vb_gm in zip(D4_TRANSFORM_NAMES, _d4_list(rgb_b), _d4_list(gm_b)):
            rc = _pearson(rgb_a, vb_rgb)
            gc = _pearson(gm_a, vb_gm)
            sc = 0.5 * rc + 0.5 * gc
            if sc > best_sc:
                best_sc, best_rc, best_gc, best_tname = sc, rc, gc, tname_cand

        # Verified same source / consecutive video frame requires strong color + structure alignment
        is_verified_same = (best_rc >= 0.90 and best_sc >= 0.695) or (
            d_val <= 2 and best_rc >= 0.88 and best_gc >= 0.50
        )
        if is_verified_same:
            uf_sg.union(sga_idx, sgb_idx)

        verified_candidates.append(
            {
                "match_type": (
                    "perceptual_d4_verified_same_source"
                    if is_verified_same
                    else "perceptual_d4_pose_or_studio_candidate"
                ),
                "d4_transform": best_tname,
                "phash_distance": d_val,
                "rgb_corr": round(best_rc, 4),
                "grad_corr": round(best_gc, 4),
                "combined_corr": round(best_sc, 4),
                "cross_dataset": df.at[ga, "dataset_source"] != df.at[gb, "dataset_source"],
                "same_source_group": False,
                "class_conflict": df.at[ga, "canonical_class"] != df.at[gb, "canonical_class"],
                "dataset_a": df.at[ga, "dataset_source"],
                "dataset_b": df.at[gb, "dataset_source"],
                "class_a": df.at[ga, "canonical_class"],
                "class_b": df.at[gb, "canonical_class"],
                "split_orig_a": df.at[ga, "orig_split"],
                "split_orig_b": df.at[gb, "orig_split"],
                "source_group_a": str(df.at[ga, "source_group"]),
                "source_group_b": str(df.at[gb, "source_group"]),
                "image_a": df.at[ga, "image_path"],
                "image_b": df.at[gb, "image_path"],
            }
        )

    dup_records.extend(
        sorted(
            verified_candidates,
            key=lambda r: (
                r["match_type"] != "perceptual_d4_verified_same_source",
                not r["cross_dataset"],
                -r["combined_corr"],
            ),
        )
    )

    # Assign person_group IDs from connected components of source_groups
    root_to_pg: dict[int, str] = {}
    pg_counter = 1
    person_groups = [""] * len(df)
    for gi in range(len(df)):
        sg = str(df.at[gi, "source_group"])
        if sg in sg_to_id:
            r = uf_sg.find(sg_to_id[sg])
            if r not in root_to_pg:
                root_to_pg[r] = f"PC_PGROUP_{pg_counter:04d}"
                pg_counter += 1
            person_groups[gi] = root_to_pg[r]
        else:
            person_groups[gi] = f"UT_PGROUP_{gi + 1:04d}"

    df["person_group"] = person_groups

    # Determine per-image quality_status (non-destructive diagnostic status)
    pg_class_counts = (
        df[df["dataset_source"].str.startswith("personal_color_")]
        .groupby("person_group")["canonical_class"]
        .nunique()
    )
    conflicted_pgs = set(pg_class_counts[pg_class_counts > 1].index)

    quality_statuses: list[str] = []
    quality_flags_detail: list[str] = []
    for gi in range(len(df)):
        flags: list[str] = []
        if not bool(df.at[gi, "readable"]):
            flags.append("corrupt")
        else:
            if str(df.at[gi, "person_group"]) in conflicted_pgs:
                flags.append("label_conflict")
            fc = int(df.at[gi, "face_count"])
            if fc == 0:
                flags.append("no_face")
            elif fc > 1:
                flags.append("multi_face")

            orient = str(df.at[gi, "orientation_status"])
            if orient == "upside_down":
                flags.append("upside_down")
            elif orient in ("rotated_90_cw", "rotated_90_ccw"):
                flags.append("rotated_90")

            if bool(df.at[gi, "flip_suspect"]) and "upside_down" not in flags:
                flags.append("flip_suspect")
            if bool(df.at[gi, "watermark_suspect"]):
                flags.append("watermark_suspect")
            if float(df.at[gi, "sharpness_laplacian"]) < 22.0:
                flags.append("blurry_low_sharpness")
            if float(df.at[gi, "brightness_mean"]) < 40.0 or float(df.at[gi, "dark_ratio"]) > 0.55:
                flags.append("underexposed_dark")
            if float(df.at[gi, "brightness_mean"]) > 228.0 or float(df.at[gi, "overexposed_ratio"]) > 0.45:
                flags.append("overexposed_bright")

        quality_flags_detail.append("|".join(flags) if flags else "ok")
        if not flags:
            quality_statuses.append("ok")
        elif "corrupt" in flags:
            quality_statuses.append("corrupt")
        elif "label_conflict" in flags:
            quality_statuses.append("flagged_label_conflict")
        elif "no_face" in flags:
            quality_statuses.append("flagged_no_face")
        elif "multi_face" in flags:
            quality_statuses.append("flagged_multi_face")
        elif "upside_down" in flags:
            quality_statuses.append("flagged_upside_down")
        elif "rotated_90" in flags:
            quality_statuses.append("flagged_rotated_90")
        elif "flip_suspect" in flags:
            quality_statuses.append("flagged_flip_suspect")
        elif "watermark_suspect" in flags:
            quality_statuses.append("flagged_watermark_suspect")
        else:
            quality_statuses.append("flagged_low_quality")

    df["quality_status"] = quality_statuses
    df["quality_flags"] = quality_flags_detail

    dup_df = pd.DataFrame(dup_records)
    return df, dup_df


def analyze_pc3_background_shortcut(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify whether PC Dataset 3 outer background RGB correlates with season class."""
    pc3 = df[(df["dataset_source"] == "personal_color_dataset_3") & df["readable"]].copy()
    if pc3.empty:
        return {}

    solid_ratio_overall = float(pc3["bg_solid_backdrop"].mean())
    per_class_bg: dict[str, Any] = {}
    for cls_name, grp in pc3.groupby("canonical_class"):
        per_class_bg[str(cls_name)] = {
            "count": int(len(grp)),
            "solid_backdrop_pct": round(float(grp["bg_solid_backdrop"].mean() * 100.0), 2),
            "mean_bg_rgb": [
                round(float(grp["bg_r"].mean()), 1),
                round(float(grp["bg_g"].mean()), 1),
                round(float(grp["bg_b"].mean()), 1),
            ],
            "std_bg_rgb": [
                round(float(grp["bg_r"].std()), 1),
                round(float(grp["bg_g"].std()), 1),
                round(float(grp["bg_b"].std()), 1),
            ],
        }

    # Diagnostic check (not a production model): how predictive is ONLY the 3-value outer-frame median RGB?
    # Evaluated with 5-fold group cross-validation on source_group using a shallow decision tree / logistic probe.
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    X_bg = pc3[["bg_r", "bg_g", "bg_b", "bg_uniform_ratio"]].to_numpy(dtype=np.float32)
    y_bg = pc3["canonical_class"].to_numpy()
    g_bg = pc3["source_group"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs: list[float] = []
    from sklearn.ensemble import RandomForestClassifier

    for tr_i, va_i in sgkf.split(X_bg, y_bg, g_bg):
        probe = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
        probe.fit(X_bg[tr_i], y_bg[tr_i])
        preds = probe.predict(X_bg[va_i])
        fold_accs.append(float(np.mean(preds == y_bg[va_i])))

    majority_baseline = float(pc3["canonical_class"].value_counts(normalize=True).iloc[0])
    return {
        "solid_backdrop_pct_overall": round(solid_ratio_overall * 100.0, 2),
        "majority_class_baseline_pct": round(majority_baseline * 100.0, 2),
        "bg_only_probe_accuracy_pct": round(float(np.mean(fold_accs) * 100.0), 2),
        "per_class_background": per_class_bg,
    }


def summarize_skintone_inventory() -> dict[str, Any]:
    st_root = DATASET_DIR / "skintone_dataset 1"
    face_dir = st_root / "all_cropped_images_by_class"
    skin_dir = st_root / "all_cropped_skin_only_images"
    face_cnt = sum(1 for f in face_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS) if face_dir.is_dir() else 0
    skin_cnt = sum(1 for f in skin_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS) if skin_dir.is_dir() else 0
    return {"face_cropped_images": face_cnt, "skin_only_images": skin_cnt}


def run_full_audit() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    os.makedirs(REPORTS_DIR, exist_ok=True)

    entries = collect_dataset_entries()
    print(f"[Audit] Collected {len(entries)} target image entries across PC1, PC2, PC3, and Undertone.")

    max_workers = min(8, (os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(audit_single_entry, entries))

    df = pd.DataFrame(results)
    print(f"[Audit] Per-image inspection completed in {time.time() - t0:.1f}s. Grouping & duplicate analysis...")

    df, pc3_hierarchy = assign_source_groups_and_detect_flips(df)
    df, dup_df = detect_duplicates_and_person_groups(df)
    bg_shortcut = analyze_pc3_background_shortcut(df)
    st_inventory = summarize_skintone_inventory()

    # Check exact SHA256 duplicates WITHIN the same source_group as well (for per-dataset stats)
    within_exact_sha = int(df["sha256"].duplicated().sum())
    within_exact_px = int(df["pixel_md5"].duplicated().sum())

    summary: dict[str, Any] = {
        "generated_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "skintone_inventory": st_inventory,
        "overall_exact_sha256_extra_copies": within_exact_sha,
        "overall_exact_pixel_extra_copies": within_exact_px,
        "datasets": {},
        "pc3_source_hierarchy": pc3_hierarchy,
        "pc3_background_shortcut": bg_shortcut,
        "cross_dataset_summary": {},
    }

    for ds_name, grp in df.groupby("dataset_source"):
        res_counts = Counter(zip(grp["width"], grp["height"]))
        top_res = [f"{w}x{h} ({cnt})" for (w, h), cnt in res_counts.most_common(5)]
        summary["datasets"][str(ds_name)] = {
            "total_files": int(len(grp)),
            "readable_files": int(grp["readable"].sum()),
            "corrupt_files": int((~grp["readable"]).sum()),
            "formats": {str(k): int(v) for k, v in grp["img_format"].value_counts().items()},
            "color_modes": {str(k): int(v) for k, v in grp["color_mode"].value_counts().items()},
            "top_resolutions": top_res,
            "exif_non_default": int((grp["exif_orientation"] != 1).sum()),
            "exact_sha256_duplicates_within": int(grp["sha256"].duplicated().sum()),
            "exact_pixel_duplicates_within": int(grp["pixel_md5"].duplicated().sum()),
            "unique_base_prefixes": int(grp["base_prefix"].nunique()),
            "unique_source_groups": int(grp["source_group"].nunique()),
            "unique_person_groups": int(grp["person_group"].nunique()),
            "class_distribution": {str(k): int(v) for k, v in grp["canonical_class"].value_counts().items()},
            "raw_label_distribution": {str(k): int(v) for k, v in grp["raw_label"].value_counts().items()},
            "orig_split_distribution": {str(k): int(v) for k, v in grp["orig_split"].value_counts().items()},
            "orientation_distribution": {str(k): int(v) for k, v in grp["orientation_status"].value_counts().items()},
            "face_count_distribution": {
                "no_face_0": int((grp["face_count"] == 0).sum()),
                "single_face_1": int((grp["face_count"] == 1).sum()),
                "multi_face_2plus": int((grp["face_count"] >= 2).sum()),
            },
            "flip_suspect_count": int(grp["flip_suspect"].sum()),
            "sibling_d4_transforms": {str(k): int(v) for k, v in grp["sibling_d4_transform"].value_counts().items()},
            "watermark_suspect_count": int(grp["watermark_suspect"].sum()),
            "black_border_gt_2pct_count": int((grp["black_border_ratio"] > 0.02).sum()),
            "solid_backdrop_count": int(grp["bg_solid_backdrop"].sum()),
            "blurry_count": int((grp["sharpness_laplacian"] < 22.0).sum()),
            "underexposed_count": int(((grp["brightness_mean"] < 40.0) | (grp["dark_ratio"] > 0.55)).sum()),
            "overexposed_count": int(((grp["brightness_mean"] > 228.0) | (grp["overexposed_ratio"] > 0.45)).sum()),
            "quality_status_distribution": {str(k): int(v) for k, v in grp["quality_status"].value_counts().items()},
        }

    if not dup_df.empty:
        cross_only = dup_df[dup_df["cross_dataset"]]
        intra_diff_sg = dup_df[~dup_df["cross_dataset"] & ~dup_df["same_source_group"]]
        summary["cross_dataset_summary"] = {
            "total_flagged_pairs": int(len(dup_df)),
            "cross_dataset_pairs_total": int(len(cross_only)),
            "cross_dataset_exact_sha256": int((cross_only["match_type"] == "exact_sha256").sum()),
            "cross_dataset_exact_pixel": int((cross_only["match_type"] == "exact_pixel_md5").sum()),
            "cross_dataset_perceptual_verified": int((cross_only["match_type"] == "perceptual_d4_verified_same_source").sum()),
            "cross_dataset_perceptual_candidate": int((cross_only["match_type"] == "perceptual_d4_pose_or_studio_candidate").sum()),
            "cross_dataset_class_conflicts_among_candidates": int(cross_only["class_conflict"].sum()),
            "intra_dataset_cross_prefix_pairs": int(len(intra_diff_sg)),
            "intra_dataset_cross_prefix_verified": int((intra_diff_sg["match_type"] == "perceptual_d4_verified_same_source").sum()),
            "intra_dataset_verified_class_conflicts": int(
                (
                    (intra_diff_sg["match_type"] == "perceptual_d4_verified_same_source")
                    & intra_diff_sg["class_conflict"]
                ).sum()
            ) if not intra_diff_sg.empty else 0,
        }
    else:
        summary["cross_dataset_summary"] = {
            "total_flagged_pairs": 0,
            "cross_dataset_pairs_total": 0,
            "cross_dataset_exact_sha256": 0,
            "cross_dataset_exact_pixel": 0,
            "cross_dataset_perceptual_strong": 0,
            "cross_dataset_perceptual_candidate": 0,
            "cross_dataset_class_conflicts": 0,
            "intra_dataset_cross_prefix_pairs": 0,
            "intra_dataset_cross_prefix_strong": 0,
        }

    # Save CSV & JSON outputs
    audit_csv_path = REPORTS_DIR / "stage1_image_audit_details.csv"
    dup_csv_path = REPORTS_DIR / "cross_dataset_duplicates.csv"
    summary_json_path = REPORTS_DIR / "audit_summary_metrics.json"

    # Drop intermediate D4 columns except orig to keep CSV compact & clean while preserving all key hashes
    drop_cols = [f"phash_{t}" for t in D4_TRANSFORM_NAMES if t != "orig"]
    df.drop(columns=drop_cols).to_csv(audit_csv_path, index=False)
    dup_df.to_csv(dup_csv_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[Audit] Saved detailed per-image CSV -> {to_posix_relpath(audit_csv_path)}")
    print(f"[Audit] Saved duplicate pairs CSV    -> {to_posix_relpath(dup_csv_path)}")
    print(f"[Audit] Saved summary JSON           -> {to_posix_relpath(summary_json_path)}")
    return df, dup_df, summary


if __name__ == "__main__":
    _, _, summary_data = run_full_audit()
    print(json.dumps(summary_data, indent=2, ensure_ascii=False))
