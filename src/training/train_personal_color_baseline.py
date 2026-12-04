"""Stage 3B — Reproducible Personal Color 4-Class Baseline Training (`src/training/train_personal_color_baseline.py`).

Targets: `Spring`, `Summer`, `Autumn`, `Winter`.

Implements controlled baseline experiments on Stage 2 outputs (`personal_color_preprocessing_manifest.csv`
and `dataset/processed/personal_color/face_crops/`):
- Experiment A: `quality_status == 'PASS'` (strictest quality subset)
- Experiment B: `quality_status in {'PASS', 'REVIEW'}` (expanded usable subset; `FAIL` always excluded)
- Model A (Feature-Based): Logistic Regression, Random Forest, HistGradientBoosting using
  Skin ROI + contextual Hair/Eye/Brow/Contrast features extracted from `256x256` face crops.
- Model B (Image-Based): Lightweight `MobileNetV3-Small` trained on `256x256` face crops
  (independent baseline; NEVER touches `models/pretrained_reference/armocromia_12season_effnetv2s.pth`).
- Augmentation & Imbalance Control (applied to `train` ONLY; `validation`/`test` never resampled):
  * `unweighted`
  * `class_weighted`
  * `group_aware_class_weighted` (Strategy 1: inverse `class x person_group_size` sample weights)
  * `group_capped_sampling_cw`   (Strategy 2: deterministic cap `max_per_group=2` per `person_group` + class weights)

Also generates 10 visual inspection boards in `reports/stage3/personal_color/samples/`.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["PYTHONHASHSEED"] = "42"

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

if __package__:
    from ..project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
    from ..skintone_undertone_engine import rgb_to_lab
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
    from src.skintone_undertone_engine import rgb_to_lab

cv2.setNumThreads(1)

# Keep PyTorch hub/weights cache on D: inside .venv/cache/torch (never on C:)
TORCH_CACHE_DIR = PROJECT_ROOT / ".venv" / "cache" / "torch"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)

GLOBAL_SEED = 42
CLASS_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_ORDER)}

STAGE3B_MODEL_DIR = MODELS_DIR / "baseline" / "personal_color"
STAGE3B_REPORT_DIR = REPORTS_DIR / "stage3" / "personal_color"
STAGE3B_SAMPLES_DIR = STAGE3B_REPORT_DIR / "samples"

STAGE1_MANIFEST_CSV = MANIFEST_DIR / "personal_color_manifest.csv"
STAGE2_MANIFEST_CSV = MANIFEST_DIR / "personal_color_preprocessing_manifest.csv"
STAGE2_SKIN_ROI_CSV = DATASET_DIR / "processed" / "personal_color" / "skin_roi_audit_features.csv"
CONTEXTUAL_FEATURES_CSV = (
    DATASET_DIR / "processed" / "personal_color" / "personal_color_contextual_features.csv"
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CNN_IMAGE_SIZE = 256
CNN_BATCH_SIZE = 32
CNN_EPOCHS = 8
CNN_LR = 8e-4
CNN_WEIGHT_DECAY = 1e-2
GROUP_CAP_MAX_PER_PERSON = 2

TABULAR_FEATURE_COLUMNS = [
    # Skin ROI color features (Stage 2)
    "skin_R",
    "skin_G",
    "skin_B",
    "skin_H",
    "skin_S",
    "skin_V",
    "skin_L",
    "skin_a",
    "skin_b",
    "skin_ITA",
    "skin_mad_luma",
    "skin_chroma",
    "skin_hue_hab",
    "skin_b_over_a",
    # Hair crown & side region features (extracted from 256x256 contextual face crop)
    "hair_L",
    "hair_a",
    "hair_b",
    "hair_S",
    "hair_V",
    "hair_dark_ratio",
    # Eye & eyebrow band features
    "eye_brow_L_p15",
    "eye_brow_L_med",
    "eye_brow_a",
    "eye_brow_b",
    "eye_brow_chroma",
    # Seasonal contrast features (Hair-Skin, Eye-Skin, overall chroma/value contrast)
    "contrast_skin_minus_hair_L",
    "contrast_skin_minus_eye_L",
    "contrast_skin_minus_hair_b",
    "contrast_skin_minus_hair_a",
    "crop_chroma_mean",
    "crop_chroma_p75",
    "crop_luma_std",
    "crop_warmth_b_mean",
]


def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _extract_single_crop_context_features(
    args: tuple[str, dict[str, Any]]
) -> dict[str, Any]:
    """Extract hair, eye/brow, chroma, and contrast descriptors from a 256x256 contextual face crop."""
    processed_rel, skin_row = args
    out: dict[str, Any] = {
        "image_path": skin_row["image_path"],
        "processed_path": processed_rel,
        "skin_R": float(skin_row.get("R", np.nan)),
        "skin_G": float(skin_row.get("G", np.nan)),
        "skin_B": float(skin_row.get("B", np.nan)),
        "skin_H": float(skin_row.get("H", np.nan)),
        "skin_S": float(skin_row.get("S", np.nan)),
        "skin_V": float(skin_row.get("V", np.nan)),
        "skin_L": float(skin_row.get("L", np.nan)),
        "skin_a": float(skin_row.get("a", np.nan)),
        "skin_b": float(skin_row.get("b", np.nan)),
        "skin_ITA": float(skin_row.get("ITA", np.nan)),
        "skin_mad_luma": float(skin_row.get("mad_luma", np.nan)),
    }

    if not processed_rel or not (PROJECT_ROOT / processed_rel).is_file():
        for col in TABULAR_FEATURE_COLUMNS:
            out.setdefault(col, np.nan)
        return out

    bgr = cv2.imread(str(PROJECT_ROOT / processed_rel))
    if bgr is None:
        for col in TABULAR_FEATURE_COLUMNS:
            out.setdefault(col, np.nan)
        return out

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Convert OpenCV LAB [0..255] to standard CIE-L*a*b*
    lab_L = lab_u8[:, :, 0] * (100.0 / 255.0)
    lab_a = lab_u8[:, :, 1] - 128.0
    lab_b = lab_u8[:, :, 2] - 128.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Fallback skin color from central face patch if Stage 2 skin ROI was NaN
    if not np.isfinite(out["skin_L"]):
        c_rgb = rgb[int(h * 0.42) : int(h * 0.72), int(w * 0.32) : int(w * 0.68)].reshape(-1, 3)
        med = np.median(c_rgb, axis=0)
        sL, sa, sb = rgb_to_lab(np.clip(med / 255.0, 0.0, 1.0))
        out["skin_R"], out["skin_G"], out["skin_B"] = float(med[0]), float(med[1]), float(med[2])
        out["skin_L"], out["skin_a"], out["skin_b"] = float(sL), float(sa), float(sb)
        out["skin_ITA"] = float(np.degrees(np.arctan2(sL - 50.0, sb)))
        out["skin_H"] = float(np.median(hsv[int(h * 0.42) : int(h * 0.72), int(w * 0.32) : int(w * 0.68), 0]) * 2.0)
        out["skin_S"] = float(np.median(hsv[int(h * 0.42) : int(h * 0.72), int(w * 0.32) : int(w * 0.68), 1]))
        out["skin_V"] = float(np.median(hsv[int(h * 0.42) : int(h * 0.72), int(w * 0.32) : int(w * 0.68), 2]))
        out["skin_mad_luma"] = 0.0

    # 1. Hair region (upper crown + left/right framing strips, excluding near-black border pixels)
    hair_mask = np.zeros((h, w), dtype=bool)
    hair_mask[: int(h * 0.18), int(w * 0.18) : int(w * 0.82)] = True
    hair_mask[int(h * 0.18) : int(h * 0.72), : int(w * 0.15)] = True
    hair_mask[int(h * 0.18) : int(h * 0.72), int(w * 0.85) :] = True
    non_black = (rgb[:, :, 0] > 8) | (rgb[:, :, 1] > 8) | (rgb[:, :, 2] > 8)
    valid_hair = hair_mask & non_black
    if int(np.count_nonzero(valid_hair)) < 40:
        valid_hair = hair_mask

    # Focus on darker 60% of the hair band to reduce bright background leakage into hair estimate
    h_L_vals = lab_L[valid_hair]
    l_cut = float(np.percentile(h_L_vals, 60.0))
    hair_core = valid_hair & (lab_L <= l_cut + 1e-3)
    if int(np.count_nonzero(hair_core)) < 20:
        hair_core = valid_hair

    hair_L = float(np.median(lab_L[hair_core]))
    hair_a = float(np.median(lab_a[hair_core]))
    hair_b = float(np.median(lab_b[hair_core]))
    hair_S = float(np.median(hsv[:, :, 1][hair_core]))
    hair_V = float(np.median(hsv[:, :, 2][hair_core]))
    hair_dark_ratio = float(np.mean(lab_L[valid_hair] < 35.0))

    # 2. Eye & eyebrow band (consistent anatomical position on canonicalized 256x256 crop)
    eb_y1, eb_y2 = int(h * 0.33), int(h * 0.52)
    eb_x1, eb_x2 = int(w * 0.22), int(w * 0.78)
    eb_L = lab_L[eb_y1:eb_y2, eb_x1:eb_x2]
    eb_a = lab_a[eb_y1:eb_y2, eb_x1:eb_x2]
    eb_b = lab_b[eb_y1:eb_y2, eb_x1:eb_x2]

    eye_brow_L_p15 = float(np.percentile(eb_L, 15.0))
    eye_brow_L_med = float(np.median(eb_L))
    dark_eb = eb_L <= eye_brow_L_p15 + 2.0
    eye_brow_a = float(np.median(eb_a[dark_eb]))
    eye_brow_b = float(np.median(eb_b[dark_eb]))
    eye_brow_chroma = float(np.hypot(eye_brow_a, eye_brow_b))

    # 3. Overall crop chroma & contrast (inner 80% avoids corner borders)
    in_L = lab_L[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
    in_a = lab_a[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
    in_b = lab_b[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
    in_chroma = np.hypot(in_a, in_b)

    skin_L = out["skin_L"]
    skin_a = out["skin_a"]
    skin_b = out["skin_b"]

    out.update(
        {
            "skin_chroma": float(np.hypot(skin_a, skin_b)),
            "skin_hue_hab": float(np.degrees(np.arctan2(skin_b, skin_a))),
            "skin_b_over_a": float(skin_b / max(abs(skin_a), 0.5)),
            "hair_L": round(hair_L, 3),
            "hair_a": round(hair_a, 3),
            "hair_b": round(hair_b, 3),
            "hair_S": round(hair_S, 3),
            "hair_V": round(hair_V, 3),
            "hair_dark_ratio": round(hair_dark_ratio, 4),
            "eye_brow_L_p15": round(eye_brow_L_p15, 3),
            "eye_brow_L_med": round(eye_brow_L_med, 3),
            "eye_brow_a": round(eye_brow_a, 3),
            "eye_brow_b": round(eye_brow_b, 3),
            "eye_brow_chroma": round(eye_brow_chroma, 3),
            "contrast_skin_minus_hair_L": round(skin_L - hair_L, 3),
            "contrast_skin_minus_eye_L": round(skin_L - eye_brow_L_p15, 3),
            "contrast_skin_minus_hair_b": round(skin_b - hair_b, 3),
            "contrast_skin_minus_hair_a": round(skin_a - hair_a, 3),
            "crop_chroma_mean": round(float(np.mean(in_chroma)), 3),
            "crop_chroma_p75": round(float(np.percentile(in_chroma, 75.0)), 3),
            "crop_luma_std": round(float(np.std(in_L)), 3),
            "crop_warmth_b_mean": round(float(np.mean(in_b)), 3),
        }
    )
    return out


def load_or_build_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Stage 1+2 manifests, verify zero leakage, and attach contextual face-crop features."""
    s1 = pd.read_csv(STAGE1_MANIFEST_CSV)
    s2 = pd.read_csv(STAGE2_MANIFEST_CSV)
    roi = pd.read_csv(STAGE2_SKIN_ROI_CSV)

    if not (len(s1) == len(s2) == len(roi) == 7914):
        raise RuntimeError(f"Unexpected row counts: s1={len(s1)}, s2={len(s2)}, roi={len(roi)}")
    if not (s1["image_path"] == s2["image_path"]).all():
        raise RuntimeError("Stage 1 and Stage 2 image_path alignment mismatch")
    if not (s1["person_group"] == s2["person_group"]).all():
        raise RuntimeError("Stage 1 and Stage 2 person_group mismatch")
    if not (s1["source_group"] == s2["source_group"]).all():
        raise RuntimeError("Stage 1 and Stage 2 source_group mismatch")
    if not (s1["split"] == s2["split"]).all():
        raise RuntimeError("Stage 1 and Stage 2 split mismatch")

    df = s2.copy()
    df["sha256"] = s1["sha256"]
    df["processed_path"] = df["processed_path"].fillna("").astype(str)

    # Mandatory leakage audit BEFORE any training
    act = df[df["split"].isin(["train", "validation", "test"])].copy()

    def _ov(col: str) -> dict[str, int]:
        tr = set(act.loc[act["split"] == "train", col])
        va = set(act.loc[act["split"] == "validation", col])
        te = set(act.loc[act["split"] == "test", col])
        return {
            "train_unique": len(tr),
            "val_unique": len(va),
            "test_unique": len(te),
            "overlap_train_val": len(tr & va),
            "overlap_train_test": len(tr & te),
            "overlap_val_test": len(va & te),
        }

    pg_ov = _ov("person_group")
    sg_ov = _ov("source_group")
    sha_ov = _ov("sha256")
    for name, d in (("person_group", pg_ov), ("source_group", sg_ov), ("sha256", sha_ov)):
        if d["overlap_train_val"] != 0 or d["overlap_train_test"] != 0 or d["overlap_val_test"] != 0:
            raise RuntimeError(f"LEAKAGE DETECTED in {name}: {d}")

    pc3 = act[act["dataset_source"] == "personal_color_dataset_3"]
    if int((pc3.groupby("source_group")["split"].nunique() > 1).sum()) != 0:
        raise RuntimeError("PC3 source_group spans multiple splits!")

    pg_sizes = df.groupby("person_group").size()
    sg_sizes = df.groupby("source_group").size()

    audit_info = {
        "total_images": int(len(df)),
        "by_dataset_source": {str(k): int(v) for k, v in df["dataset_source"].value_counts().items()},
        "by_class": {str(k): int(v) for k, v in df["class"].value_counts().items()},
        "unique_person_group_total": int(df["person_group"].nunique()),
        "unique_source_group_total": int(df["source_group"].nunique()),
        "by_split": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "quality_status_counts": {str(k): int(v) for k, v in df["quality_status"].value_counts().items()},
        "source_groups_size_thresholds": {
            "gt_1": int((sg_sizes > 1).sum()),
            "gt_3": int((sg_sizes > 3).sum()),
            "gt_5": int((sg_sizes > 5).sum()),
            "eq_9": int((sg_sizes == 9).sum()),
            "gt_9": int((sg_sizes > 9).sum()),
        },
        "person_groups_size_thresholds": {
            "gt_1": int((pg_sizes > 1).sum()),
            "gt_3": int((pg_sizes > 3).sum()),
            "gt_5": int((pg_sizes > 5).sum()),
            "eq_9": int((pg_sizes == 9).sum()),
            "gt_9": int((pg_sizes > 9).sum()),
        },
        "top_10_person_groups": {str(k): int(v) for k, v in pg_sizes.sort_values(ascending=False).head(10).items()},
        "leakage_person_group": pg_ov,
        "leakage_source_group": sg_ov,
        "leakage_sha256": sha_ov,
    }

    # Build or reload contextual face-crop features (Model A)
    if CONTEXTUAL_FEATURES_CSV.is_file():
        ctx_df = pd.read_csv(CONTEXTUAL_FEATURES_CSV)
        if len(ctx_df) == len(df) and (ctx_df["image_path"] == df["image_path"]).all():
            for col in TABULAR_FEATURE_COLUMNS:
                df[col] = ctx_df[col].to_numpy()
            return df, audit_info

    print("[Stage 3B] Extracting contextual Hair/Eye/Brow/Skin features from 256x256 face crops...", flush=True)
    tasks = list(zip(df["processed_path"].tolist(), roi.to_dict(orient="records")))
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        ctx_rows = list(pool.map(_extract_single_crop_context_features, tasks, chunksize=64))
    ctx_df = pd.DataFrame(ctx_rows)
    CONTEXTUAL_FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    ctx_df.to_csv(CONTEXTUAL_FEATURES_CSV, index=False)
    for col in TABULAR_FEATURE_COLUMNS:
        df[col] = ctx_df[col].to_numpy()
    return df, audit_info


def prepare_train_control(
    train_df: pd.DataFrame, strategy: str, seed: int = GLOBAL_SEED
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
    """Return `(effective_train_df, sample_weights, class_weights_4)` for train split ONLY.

    Validation and test are NEVER passed here.
    """
    set_all_seeds(seed)
    tr = train_df.reset_index(drop=True)

    cls_counts = np.array(
        [max(1, int((tr["class"] == c).sum())) for c in CLASS_ORDER], dtype=np.float64
    )
    inv_cls = (len(tr) / (len(CLASS_ORDER) * cls_counts)).astype(np.float32)

    if strategy == "unweighted":
        return tr, None, np.ones(len(CLASS_ORDER), dtype=np.float32)

    if strategy == "class_weighted":
        w = compute_sample_weight("balanced", y=tr["class"]).astype(np.float64)
        return tr, w, inv_cls

    if strategy == "group_aware_class_weighted":
        # Strategy 1: Equalize contribution per unique person_group inside each class,
        # and equalize total class weight across Spring/Summer/Autumn/Winter.
        pg_sizes = tr.groupby("person_group")["image_path"].transform("count").to_numpy(dtype=np.float64)
        cls_pg_n = tr.groupby("class")["person_group"].nunique().to_dict()
        cls_unique_arr = tr["class"].map(cls_pg_n).to_numpy(dtype=np.float64)
        raw_w = 1.0 / (len(CLASS_ORDER) * cls_unique_arr * pg_sizes)
        norm_w = raw_w * (len(tr) / float(np.sum(raw_w)))
        return tr, norm_w, inv_cls

    if strategy == "group_capped_sampling_cw":
        # Strategy 2: Deterministic group-capped sampling (max 2 sharpest/cleanest crops per person_group)
        # so 9x/18x PC3 augmented groups cannot dominate training, plus inverse class weighting.
        tr_ranked = tr.copy()
        tr_ranked["_pass_rank"] = (tr_ranked["quality_status"] == "PASS").astype(int)
        tr_ranked = tr_ranked.sort_values(
            ["person_group", "_pass_rank", "blur_score", "image_path"],
            ascending=[True, False, False, True],
        )
        capped = (
            tr_ranked.groupby("person_group", sort=True)
            .head(GROUP_CAP_MAX_PER_PERSON)
            .drop(columns=["_pass_rank"])
            .sort_values("image_path")
            .reset_index(drop=True)
        )
        w = compute_sample_weight("balanced", y=capped["class"]).astype(np.float64)
        c_cnt = np.array(
            [max(1, int((capped["class"] == c).sum())) for c in CLASS_ORDER],
            dtype=np.float64,
        )
        c_inv = (len(capped) / (len(CLASS_ORDER) * c_cnt)).astype(np.float32)
        return capped, w, c_inv

    raise ValueError(f"Unknown strategy: {strategy}")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    person_groups: np.ndarray,
    dataset_sources: np.ndarray | None = None,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute image-level, person-group-aggregated, per-class, confusion matrix, and per-dataset metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0)
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    cm_norm = np.divide(
        cm.astype(np.float64), np.maximum(cm.sum(axis=1, keepdims=True), 1)
    )

    per_class = {
        CLASS_ORDER[i]: {
            "precision": round(float(pr[i]), 4),
            "recall": round(float(rc[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(len(CLASS_ORDER))
    }

    # Person-group level aggregation (average probabilities if available, else deterministic majority vote)
    pg_df = pd.DataFrame({"pg": person_groups, "y_true": y_true, "y_pred": y_pred})
    if y_prob is not None:
        for ci, cname in enumerate(CLASS_ORDER):
            pg_df[f"p_{cname}"] = y_prob[:, ci]

    pg_true_list: list[str] = []
    pg_pred_list: list[str] = []
    for _, grp in pg_df.groupby("pg", sort=True):
        pg_true_list.append(str(grp["y_true"].iloc[0]))
        if y_prob is not None:
            mean_probs = np.array([grp[f"p_{c}"].mean() for c in CLASS_ORDER])
            pg_pred_list.append(CLASS_ORDER[int(np.argmax(mean_probs))])
        else:
            vc = grp["y_pred"].value_counts()
            top_v = vc.iloc[0]
            tied = [c for c, v in vc.items() if v == top_v]
            pg_pred_list.append(sorted(tied, key=lambda c: CLASS_ORDER.index(c))[0])

    pg_true = np.asarray(pg_true_list)
    pg_pred = np.asarray(pg_pred_list)
    p_pr, p_rc, p_f1, p_sup = precision_recall_fscore_support(
        pg_true, pg_pred, labels=CLASS_ORDER, zero_division=0
    )

    res: dict[str, Any] = {
        "total_images": int(len(y_true)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(np.mean(pr)), 4),
        "macro_recall": round(float(np.mean(rc)), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": CLASS_ORDER,
            "counts": cm.tolist(),
            "row_normalized_recall": np.round(cm_norm, 4).tolist(),
        },
        "person_group_level": {
            "unique_person_groups": int(len(pg_true)),
            "accuracy": round(float(accuracy_score(pg_true, pg_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(pg_true, pg_pred)), 4),
            "macro_f1": round(
                float(f1_score(pg_true, pg_pred, labels=CLASS_ORDER, average="macro", zero_division=0)),
                4,
            ),
            "per_class": {
                CLASS_ORDER[k]: {
                    "precision": round(float(p_pr[k]), 4),
                    "recall": round(float(p_rc[k]), 4),
                    "f1": round(float(p_f1[k]), 4),
                    "support_persons": int(p_sup[k]),
                }
                for k in range(len(CLASS_ORDER))
            },
        },
        "sklearn_classification_report": classification_report(
            y_true, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
        ),
    }

    # Per-dataset breakdown (essential to audit PC1 vs PC2 vs PC3 shortcut behavior)
    if dataset_sources is not None:
        by_ds = {}
        for ds_name in sorted(set(dataset_sources.tolist())):
            mask = dataset_sources == ds_name
            if int(np.sum(mask)) == 0:
                continue
            by_ds[ds_name] = {
                "count": int(np.sum(mask)),
                "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
                "macro_f1": round(
                    float(
                        f1_score(
                            y_true[mask],
                            y_pred[mask],
                            labels=CLASS_ORDER,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    4,
                ),
            }
        res["by_dataset_source"] = by_ds

    return res


def build_tabular_estimator(model_key: str, seed: int = GLOBAL_SEED) -> tuple[Any, dict[str, Any]]:
    if model_key == "logistic_regression":
        params = {"scaler": "StandardScaler", "C": 1.0, "solver": "lbfgs", "max_iter": 2000, "random_state": seed}
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)),
            ]
        )
        return est, params
    if model_key == "random_forest":
        params = {
            "n_estimators": 300,
            "max_depth": 10,
            "min_samples_leaf": 4,
            "max_features": "sqrt",
            "random_state": seed,
            "n_jobs": 1,
        }
        return RandomForestClassifier(**params), params
    if model_key == "hist_gradient_boosting":
        params = {
            "max_iter": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "min_samples_leaf": 15,
            "l2_regularization": 2.0,
            "random_state": seed,
        }
        return HistGradientBoostingClassifier(**params), params
    raise ValueError(f"Unknown tabular model_key: {model_key}")


def _align_proba(est: Any, X: np.ndarray) -> np.ndarray:
    probs = est.predict_proba(X)
    est_classes = list(est.classes_)
    aligned = np.zeros((len(X), len(CLASS_ORDER)), dtype=np.float64)
    for idx, cname in enumerate(CLASS_ORDER):
        if cname in est_classes:
            aligned[:, idx] = probs[:, est_classes.index(cname)]
    return aligned


# ---------------- Model B: Lightweight MobileNetV3-Small CNN ----------------


class FaceCropDataset(Dataset):
    """Deterministic PyTorch Dataset over Stage 2 `256x256` face crops."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Any,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        self.paths = [str(PROJECT_ROOT / p) for p in df["processed_path"].tolist()]
        self.labels = [CLASS_TO_IDX[str(c)] for c in df["class"].tolist()]
        self.weights = (
            sample_weights.astype(np.float32)
            if sample_weights is not None
            else np.ones(len(df), dtype=np.float32)
        )
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        x = self.transform(img)
        return x, self.labels[idx], self.weights[idx]


def build_mobilenet_v3_small(seed: int = GLOBAL_SEED) -> nn.Module:
    set_all_seeds(seed)
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net = models.mobilenet_v3_small(weights=weights)
    # Freeze early low-level edge/color blocks (features[0..7]) so CPU training is fast,
    # stable on 1.8k-3.8k crops, and preserves ImageNet color filters while adapting high-level features[8:] + head.
    for param in net.features[:8].parameters():
        param.requires_grad = False
    in_feats = net.classifier[3].in_features
    net.classifier[3] = nn.Linear(in_feats, len(CLASS_ORDER))
    return net


def predict_cnn(
    net: nn.Module, df: pd.DataFrame, eval_tf: Any
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    ds = FaceCropDataset(df, transform=eval_tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    all_probs = []
    with torch.no_grad():
        for xb, _, _ in loader:
            logits = net(xb)
            probs = torch.softmax(logits, dim=1).numpy()
            all_probs.append(probs)
    prob_mat = np.vstack(all_probs)
    preds = np.array([IDX_TO_CLASS[int(i)] for i in np.argmax(prob_mat, axis=1)])
    return preds, prob_mat


def _precompute_frozen_stem_features(
    stem: nn.Module, df: pd.DataFrame, eval_tf: Any, include_hflip: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run frozen early MobileNetV3 stem (`features[:8]`) once at 256x256 in eval mode."""
    stem.eval()
    ds = FaceCropDataset(df, transform=eval_tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    orig_chunks = []
    flip_chunks = []
    with torch.no_grad():
        for xb, _, _ in loader:
            orig_chunks.append(stem(xb))
            if include_hflip:
                flip_chunks.append(stem(torch.flip(xb, dims=[3])))
    f_orig = torch.cat(orig_chunks, dim=0)
    f_flip = torch.cat(flip_chunks, dim=0) if include_hflip else None
    return f_orig, f_flip


def _forward_from_stem_features(net: nn.Module, stem_feat: torch.Tensor) -> torch.Tensor:
    x = net.features[8:](stem_feat)
    x = net.avgpool(x)
    x = torch.flatten(x, 1)
    return net.classifier(x)


def predict_cnn_from_stem(
    net: nn.Module, stem_feats: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(stem_feats), 128):
            logits = _forward_from_stem_features(net, stem_feats[i : i + 128])
            all_probs.append(torch.softmax(logits, dim=1).numpy())
    prob_mat = np.vstack(all_probs)
    preds = np.array([IDX_TO_CLASS[int(i)] for i in np.argmax(prob_mat, axis=1)])
    return preds, prob_mat


def train_mobilenet_baseline(
    train_df: pd.DataFrame,
    val_native_df: pd.DataFrame,
    strategy: str,
    stem_cache: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    seed: int = GLOBAL_SEED,
    epochs: int = CNN_EPOCHS,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train deterministic MobileNetV3-Small baseline using exact frozen-stem caching."""
    set_all_seeds(seed)
    eff_tr_df, sample_w, _ = prepare_train_control(train_df, strategy=strategy, seed=seed)

    # Map rows into precomputed 256x256 frozen stem feature tensors
    tr_idx = [int(i) for i in eff_tr_df["_cache_idx"].tolist()]
    val_idx = [int(i) for i in val_native_df["_cache_idx"].tolist()]
    all_orig, all_flip = stem_cache["all"]

    tr_orig = all_orig[tr_idx]
    tr_flip = all_flip[tr_idx]
    val_feats = all_orig[val_idx]

    y_tr_t = torch.tensor(
        [CLASS_TO_IDX[str(c)] for c in eff_tr_df["class"].tolist()], dtype=torch.long
    )
    w_tr_t = (
        torch.tensor(sample_w, dtype=torch.float32)
        if sample_w is not None
        else torch.ones(len(eff_tr_df), dtype=torch.float32)
    )

    net = build_mobilenet_v3_small(seed=seed)
    net.features[:8].eval()
    trainable_params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=CNN_LR, weight_decay=CNN_WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_val_f1 = -1.0
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    history: list[dict[str, float]] = []

    y_val_true = val_native_df["class"].to_numpy()
    t_start = time.time()
    n_tr = len(eff_tr_df)
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        net.features[8:].train()
        net.classifier.train()
        net.features[:8].eval()

        perm = rng.permutation(n_tr)
        flip_flags = rng.random(n_tr) < 0.5

        total_loss = 0.0
        total_w = 0.0
        for b_start in range(0, n_tr, CNN_BATCH_SIZE):
            b_idx = perm[b_start : b_start + CNN_BATCH_SIZE]
            b_flip = flip_flags[b_start : b_start + CNN_BATCH_SIZE]
            xb = torch.where(
                torch.tensor(b_flip, dtype=torch.bool).view(-1, 1, 1, 1),
                tr_flip[b_idx],
                tr_orig[b_idx],
            )
            yb = y_tr_t[b_idx]
            wb = w_tr_t[b_idx]

            optimizer.zero_grad()
            logits = _forward_from_stem_features(net, xb)
            per_sample_loss = criterion(logits, yb)
            loss = (per_sample_loss * wb).sum() / torch.clamp(wb.sum(), min=1e-6)
            loss.backward()
            optimizer.step()
            total_loss += float((per_sample_loss.detach() * wb).sum().item())
            total_w += float(wb.sum().item())
        scheduler.step()

        val_pred, _ = predict_cnn_from_stem(net, val_feats)
        val_mf1 = float(
            f1_score(y_val_true, val_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        )
        val_acc = float(accuracy_score(y_val_true, val_pred))
        ep_loss = total_loss / max(total_w, 1e-6)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss, 4),
                "val_macro_f1": round(val_mf1, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )
        if val_mf1 > best_val_f1:
            best_val_f1 = val_mf1
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = ep

    net.load_state_dict(best_state)
    info = {
        "architecture": "mobilenet_v3_small",
        "backbone_weights": "IMAGENET1K_V1 (torchvision; NOT armocromia_12season_effnetv2s.pth)",
        "frozen_layers": "features[0..7] (eval mode)",
        "trainable_layers": "features[8..12] + classifier",
        "image_size": CNN_IMAGE_SIZE,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "augmentation": "RandomHorizontalFlip(p=0.5) ONLY (no ColorJitter to preserve skin/hair hue)",
        "optimizer": "AdamW",
        "learning_rate": CNN_LR,
        "weight_decay": CNN_WEIGHT_DECAY,
        "scheduler": f"CosineAnnealingLR(T_max={epochs})",
        "batch_size": CNN_BATCH_SIZE,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "effective_train_rows": int(len(eff_tr_df)),
        "effective_train_person_groups": int(eff_tr_df["person_group"].nunique()),
        "train_seconds": round(time.time() - t_start, 2),
        "epoch_history": history,
    }
    return net, info


# ---------------- Visual Validation Samples (Section 15) ----------------


def _make_card(bgr: np.ndarray, title: str, subtitle: str = "", border=(75, 75, 75), sz: int = 240) -> np.ndarray:
    img = cv2.resize(bgr, (sz, sz), interpolation=cv2.INTER_AREA)
    hdr = np.full((42, sz, 3), (26, 26, 30), dtype=np.uint8)
    cv2.putText(hdr, title[:32], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(hdr, subtitle[:36], (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 220, 255), 1, cv2.LINE_AA)
    card = np.vstack([hdr, img])
    cv2.rectangle(card, (0, 0), (card.shape[1] - 1, card.shape[0] - 1), border, 2)
    return card


def _save_jpg(bgr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    path.write_bytes(buf.tobytes())
    return to_posix_relpath(path)


def generate_stage3b_visual_samples(df: pd.DataFrame) -> list[str]:
    """Generate the 10 mandatory input-audit visual boards in reports/stage3/personal_color/samples/."""
    STAGE3B_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _read(rel_path: str) -> np.ndarray:
        im = cv2.imread(str(PROJECT_ROOT / rel_path))
        return im if im is not None else np.zeros((256, 256, 3), dtype=np.uint8)

    # 1..4: Spring, Summer, Autumn, Winter (PASS face crops)
    for idx, season in enumerate(CLASS_ORDER, start=1):
        sub = df[
            (df["class"] == season)
            & (df["quality_status"] == "PASS")
            & (df["processed_path"] != "")
        ].drop_duplicates("person_group").head(4)
        cards = [
            _make_card(
                _read(r["processed_path"]),
                f"{season} (PASS)",
                f"{r['dataset_source']} | {r['split']}",
                (60, 195, 70),
            )
            for _, r in sub.iterrows()
        ]
        if cards:
            saved.append(
                _save_jpg(np.hstack(cards), STAGE3B_SAMPLES_DIR / f"0{idx}_{season.lower()}_samples.jpg")
            )

    # 5. Black border images successfully filtered OUT (quality_status == FAIL, severe_black_border)
    bb = df[
        (df["quality_status"] == "FAIL")
        & df["quality_flags"].astype(str).str.contains("severe_black_border")
    ].sort_values("black_border_ratio", ascending=False).drop_duplicates("person_group").head(4)
    cards_5 = [
        _make_card(
            _read(r["image_path"]),
            f"FILTERED OUT (FAIL)",
            f"black_border={r['black_border_ratio']*100:.1f}% | {r['class']}",
            (40, 60, 235),
        )
        for _, r in bb.iterrows()
    ]
    if cards_5:
        saved.append(_save_jpg(np.hstack(cards_5), STAGE3B_SAMPLES_DIR / "05_black_border_filtered_out.jpg"))

    # 6. Watermark images successfully filtered OUT (quality_status == FAIL, severe_watermark_artifact)
    wm = df[
        (df["quality_status"] == "FAIL")
        & df["quality_flags"].astype(str).str.contains("watermark")
    ].sort_values("watermark_score", ascending=False).drop_duplicates("person_group").head(4)
    cards_6 = [
        _make_card(
            _read(r["image_path"]),
            f"FILTERED OUT (FAIL)",
            f"wm_score={r['watermark_score']:.1f} | {r['dataset_source']}",
            (40, 60, 235),
        )
        for _, r in wm.iterrows()
    ]
    if cards_6:
        saved.append(_save_jpg(np.hstack(cards_6), STAGE3B_SAMPLES_DIR / "06_watermark_filtered_out.jpg"))

    # 7. PASS examples (model input 256x256)
    pass_sub = df[
        (df["quality_status"] == "PASS") & (df["processed_path"] != "")
    ].drop_duplicates("dataset_source").head(3)
    extra_pass = df[
        (df["quality_status"] == "PASS") & (df["processed_path"] != "")
    ].iloc[50:51]
    pass_4 = pd.concat([pass_sub, extra_pass], ignore_index=True).head(4)
    cards_7 = [
        _make_card(
            _read(r["processed_path"]),
            f"PASS Input ({r['class']})",
            f"blur={r['blur_score']:.0f} bb={r['black_border_ratio']*100:.1f}%",
            (50, 205, 50),
        )
        for _, r in pass_4.iterrows()
    ]
    if cards_7:
        saved.append(_save_jpg(np.hstack(cards_7), STAGE3B_SAMPLES_DIR / "07_pass_samples.jpg"))

    # 8. REVIEW examples (Exp B only)
    rev_sub = df[
        (df["quality_status"] == "REVIEW") & (df["processed_path"] != "")
    ].drop_duplicates("person_group").head(4)
    cards_8 = [
        _make_card(
            _read(r["processed_path"]),
            f"REVIEW Input ({r['class']})",
            str(r["quality_flags"])[:34],
            (40, 175, 240),
        )
        for _, r in rev_sub.iterrows()
    ]
    if cards_8:
        saved.append(_save_jpg(np.hstack(cards_8), STAGE3B_SAMPLES_DIR / "08_review_samples.jpg"))

    # 9. Normal face crop (Original -> Model Input 256x256 side-by-side)
    norm_sub = df[
        (df["quality_status"] == "PASS")
        & (df["orientation_status"] == "upright")
        & (df["processed_path"] != "")
    ].drop_duplicates("person_group").head(3)
    strips_9 = []
    for _, r in norm_sub.iterrows():
        strips_9.append(
            np.hstack(
                [
                    _make_card(_read(r["image_path"]), f"Original ({r['dataset_source']})", f"class={r['class']}"),
                    _make_card(_read(r["processed_path"]), "Model Input Face Crop 256x256", "Face+Eyes+Brows+Hair", (50, 205, 50)),
                ]
            )
        )
    if strips_9:
        saved.append(_save_jpg(np.vstack(strips_9), STAGE3B_SAMPLES_DIR / "09_normal_face_crops.jpg"))

    # 10. Source group with 9x augmentation in PC3 (showing why group-aware/capped control is critical)
    sg_counts = df[df["processed_path"] != ""].groupby("source_group").size()
    big_sg = sg_counts[sg_counts == 9].index[0]
    sg_rows = df[df["source_group"] == big_sg].head(9)
    cards_10 = [
        _make_card(
            _read(r["processed_path"]),
            f"{big_sg} #{k+1}/9 ({r['quality_status']})",
            f"orig={r['original_orientation']} -> {r['orientation_correction']}",
            (50, 200, 50) if r["quality_status"] == "PASS" else (40, 165, 240),
            sz=200,
        )
        for k, (_, r) in enumerate(sg_rows.iterrows())
    ]
    if len(cards_10) == 9:
        grid_10 = np.vstack(
            [np.hstack(cards_10[0:3]), np.hstack(cards_10[3:6]), np.hstack(cards_10[6:9])]
        )
        saved.append(_save_jpg(grid_10, STAGE3B_SAMPLES_DIR / "10_high_augmentation_source_group.jpg"))

    return saved


# ---------------- Main Stage 3B Orchestrator ----------------


def run_stage3b_training(generate_samples: bool = True) -> dict[str, Any]:
    t0 = time.time()
    set_all_seeds(GLOBAL_SEED)

    STAGE3B_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    STAGE3B_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df, audit_info = load_or_build_dataset()

    # Common validation & test benchmarks (strictly active splits + valid processed_path)
    active_df = df[
        df["split"].isin(["train", "validation", "test"])
        & df["quality_status"].isin(["PASS", "REVIEW"])
        & (df["processed_path"] != "")
    ].reset_index(drop=True)
    active_df["_cache_idx"] = np.arange(len(active_df))

    eval_tf = transforms.Compose(
        [
            transforms.Resize((CNN_IMAGE_SIZE, CNN_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # Precompute frozen MobileNetV3-Small stem features ONCE across all 5,389 PASS+REVIEW crops
    print(
        f"[Stage 3B] Precomputing frozen MobileNetV3-Small stem (features[:8]) on {len(active_df)} PASS+REVIEW 256x256 crops...",
        flush=True,
    )
    t_stem = time.time()
    base_stem_net = build_mobilenet_v3_small(seed=GLOBAL_SEED)
    stem_orig, stem_flip = _precompute_frozen_stem_features(
        base_stem_net.features[:8], active_df, eval_tf, include_hflip=True
    )
    stem_cache = {"all": (stem_orig, stem_flip)}
    print(f"[Stage 3B] Frozen stem precomputed in {time.time() - t_stem:.1f}s.", flush=True)

    val_pass_df = active_df[
        (active_df["split"] == "validation") & (active_df["quality_status"] == "PASS")
    ].reset_index(drop=True)
    val_pr_df = active_df[
        (active_df["split"] == "validation")
        & (active_df["quality_status"].isin(["PASS", "REVIEW"]))
    ].reset_index(drop=True)

    test_pass_df = active_df[
        (active_df["split"] == "test") & (active_df["quality_status"] == "PASS")
    ].reset_index(drop=True)
    test_pr_df = active_df[
        (active_df["split"] == "test")
        & (active_df["quality_status"].isin(["PASS", "REVIEW"]))
    ].reset_index(drop=True)

    regimes = [
        ("exp_a_pass_only", ["PASS"], val_pass_df, test_pass_df),
        ("exp_b_pass_review", ["PASS", "REVIEW"], val_pr_df, test_pr_df),
    ]
    tabular_models = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    tabular_strategies = [
        "unweighted",
        "class_weighted",
        "group_aware_class_weighted",
        "group_capped_sampling_cw",
    ]
    cnn_strategies = ["group_aware_class_weighted", "group_capped_sampling_cw"]

    all_experiments: list[dict[str, Any]] = []
    trained_tabular: dict[str, Any] = {}
    trained_cnns: dict[str, nn.Module] = {}

    # Strict execution order: Exp A (PASS only) FIRST -> Evaluate -> Exp B (PASS + REVIEW) -> Compare
    for regime_key, allowed_q, val_native_df, test_native_df in regimes:
        tr_df = active_df[
            (active_df["split"] == "train") & (active_df["quality_status"].isin(allowed_q))
        ].reset_index(drop=True)

        print(
            f"\n[Stage 3B] === {regime_key.upper()} (train={len(tr_df)}, val={len(val_native_df)}, test={len(test_native_df)}) ===",
            flush=True,
        )

        # --- Model A: Feature-Based Baselines ---
        X_val_nat = val_native_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        X_val_pass = val_pass_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        X_val_pr = val_pr_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64)

        for m_key in tabular_models:
            for strat in tabular_strategies:
                exp_id = f"{regime_key}__modelA_{m_key}__{strat}"
                t_e = time.time()
                eff_tr, sample_w, _ = prepare_train_control(tr_df, strategy=strat, seed=GLOBAL_SEED)
                X_tr = eff_tr[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
                y_tr = eff_tr["class"].to_numpy()

                est, hparams = build_tabular_estimator(m_key, seed=GLOBAL_SEED)
                if sample_w is None:
                    est.fit(X_tr, y_tr)
                elif isinstance(est, Pipeline):
                    est.fit(X_tr, y_tr, clf__sample_weight=sample_w)
                else:
                    est.fit(X_tr, y_tr, sample_weight=sample_w)

                vp_nat = est.predict(X_val_nat)
                vprob_nat = _align_proba(est, X_val_nat)
                m_val_nat = compute_metrics(
                    val_native_df["class"].to_numpy(),
                    vp_nat,
                    val_native_df["person_group"].to_numpy(),
                    val_native_df["dataset_source"].to_numpy(),
                    vprob_nat,
                )

                vp_pass = est.predict(X_val_pass)
                vprob_pass = _align_proba(est, X_val_pass)
                m_val_pass = compute_metrics(
                    val_pass_df["class"].to_numpy(),
                    vp_pass,
                    val_pass_df["person_group"].to_numpy(),
                    val_pass_df["dataset_source"].to_numpy(),
                    vprob_pass,
                )

                vp_pr = est.predict(X_val_pr)
                vprob_pr = _align_proba(est, X_val_pr)
                m_val_pr = compute_metrics(
                    val_pr_df["class"].to_numpy(),
                    vp_pr,
                    val_pr_df["person_group"].to_numpy(),
                    val_pr_df["dataset_source"].to_numpy(),
                    vprob_pr,
                )

                rec = {
                    "experiment_id": exp_id,
                    "regime": regime_key,
                    "quality_filter": allowed_q,
                    "model_group": "Model_A_Feature_Based",
                    "model_family": m_key,
                    "strategy": strat,
                    "hyperparameters": hparams,
                    "effective_train_rows": int(len(eff_tr)),
                    "effective_train_person_groups": int(eff_tr["person_group"].nunique()),
                    "train_seconds": round(time.time() - t_e, 2),
                    "validation_native": m_val_nat,
                    "validation_pass_common": m_val_pass,
                    "validation_pass_review_common": m_val_pr,
                }
                all_experiments.append(rec)
                trained_tabular[exp_id] = est

                print(
                    f"  - {exp_id:64s} | ValNat MF1={m_val_nat['macro_f1']:.4f} (PG={m_val_nat['person_group_level']['macro_f1']:.4f}) "
                    f"| ValPASS MF1={m_val_pass['macro_f1']:.4f}",
                    flush=True,
                )

        # --- Model B: Lightweight Image-Based CNN (`MobileNetV3-Small` on 256x256 Face Crops) ---
        val_nat_feats = stem_orig[val_native_df["_cache_idx"].to_numpy()]
        val_pass_feats = stem_orig[val_pass_df["_cache_idx"].to_numpy()]
        val_pr_feats = stem_orig[val_pr_df["_cache_idx"].to_numpy()]

        for strat in cnn_strategies:
            exp_id = f"{regime_key}__modelB_mobilenet_v3_small__{strat}"
            net, cnn_info = train_mobilenet_baseline(
                tr_df,
                val_native_df,
                strategy=strat,
                stem_cache=stem_cache,
                seed=GLOBAL_SEED,
                epochs=CNN_EPOCHS,
            )

            vp_nat, vprob_nat = predict_cnn_from_stem(net, val_nat_feats)
            m_val_nat = compute_metrics(
                val_native_df["class"].to_numpy(),
                vp_nat,
                val_native_df["person_group"].to_numpy(),
                val_native_df["dataset_source"].to_numpy(),
                vprob_nat,
            )
            vp_pass, vprob_pass = predict_cnn_from_stem(net, val_pass_feats)
            m_val_pass = compute_metrics(
                val_pass_df["class"].to_numpy(),
                vp_pass,
                val_pass_df["person_group"].to_numpy(),
                val_pass_df["dataset_source"].to_numpy(),
                vprob_pass,
            )
            vp_pr, vprob_pr = predict_cnn_from_stem(net, val_pr_feats)
            m_val_pr = compute_metrics(
                val_pr_df["class"].to_numpy(),
                vp_pr,
                val_pr_df["person_group"].to_numpy(),
                val_pr_df["dataset_source"].to_numpy(),
                vprob_pr,
            )

            rec = {
                "experiment_id": exp_id,
                "regime": regime_key,
                "quality_filter": allowed_q,
                "model_group": "Model_B_Image_CNN",
                "model_family": "mobilenet_v3_small",
                "strategy": strat,
                "hyperparameters": cnn_info,
                "effective_train_rows": cnn_info["effective_train_rows"],
                "effective_train_person_groups": cnn_info["effective_train_person_groups"],
                "train_seconds": cnn_info["train_seconds"],
                "validation_native": m_val_nat,
                "validation_pass_common": m_val_pass,
                "validation_pass_review_common": m_val_pr,
            }
            all_experiments.append(rec)
            trained_cnns[exp_id] = net

            print(
                f"  - {exp_id:64s} | ValNat MF1={m_val_nat['macro_f1']:.4f} (PG={m_val_nat['person_group_level']['macro_f1']:.4f}) "
                f"| ValPASS MF1={m_val_pass['macro_f1']:.4f} ({cnn_info['train_seconds']}s, best_ep={cnn_info['best_epoch']})",
                flush=True,
            )

    # ---------------- Model Selection STRICTLY on VALIDATION ----------------
    # Primary metric: Validation Macro-F1 on the common clean PASS validation benchmark
    # (tie-breaker: validation_pass_review_common Macro-F1, then person_group Macro-F1).
    ranked = sorted(
        all_experiments,
        key=lambda e: (
            e["validation_pass_common"]["macro_f1"],
            e["validation_pass_review_common"]["macro_f1"],
            e["validation_pass_common"]["person_group_level"]["macro_f1"],
        ),
        reverse=True,
    )
    best_overall = ranked[0]
    best_modelA = [e for e in ranked if e["model_group"] == "Model_A_Feature_Based"][0]
    best_modelB = [e for e in ranked if e["model_group"] == "Model_B_Image_CNN"][0]

    # ---------------- FINAL TEST EVALUATION (Once, After Selection) ----------------
    def _eval_on_tests(exp_rec: dict[str, Any]) -> dict[str, Any]:
        eid = exp_rec["experiment_id"]
        if exp_rec["model_group"] == "Model_A_Feature_Based":
            est = trained_tabular[eid]
            tp_pass = est.predict(test_pass_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64))
            tprob_pass = _align_proba(est, test_pass_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64))
            tp_pr = est.predict(test_pr_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64))
            tprob_pr = _align_proba(est, test_pr_df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float64))
        else:
            net = trained_cnns[eid]
            tp_pass, tprob_pass = predict_cnn_from_stem(
                net, stem_orig[test_pass_df["_cache_idx"].to_numpy()]
            )
            tp_pr, tprob_pr = predict_cnn_from_stem(
                net, stem_orig[test_pr_df["_cache_idx"].to_numpy()]
            )

        return {
            "test_pass_only": compute_metrics(
                test_pass_df["class"].to_numpy(),
                tp_pass,
                test_pass_df["person_group"].to_numpy(),
                test_pass_df["dataset_source"].to_numpy(),
                tprob_pass,
            ),
            "test_pass_review": compute_metrics(
                test_pr_df["class"].to_numpy(),
                tp_pr,
                test_pr_df["person_group"].to_numpy(),
                test_pr_df["dataset_source"].to_numpy(),
                tprob_pr,
            ),
        }

    best_overall_test = _eval_on_tests(best_overall)
    best_modelA_test = _eval_on_tests(best_modelA)
    best_modelB_test = _eval_on_tests(best_modelB)

    # Save best Model A (.pkl) and best Model B (.pth) into models/baseline/personal_color/
    modelA_path = STAGE3B_MODEL_DIR / "personal_color_feature_baseline.pkl"
    joblib.dump(
        {
            "artifact_type": "stage3b_personal_color_feature_baseline",
            "is_selected_overall_best": (best_modelA["experiment_id"] == best_overall["experiment_id"]),
            "experiment_id": best_modelA["experiment_id"],
            "model_family": best_modelA["model_family"],
            "regime": best_modelA["regime"],
            "strategy": best_modelA["strategy"],
            "classes": CLASS_ORDER,
            "feature_columns": TABULAR_FEATURE_COLUMNS,
            "seed": GLOBAL_SEED,
            "estimator": trained_tabular[best_modelA["experiment_id"]],
            "validation_pass_macro_f1": best_modelA["validation_pass_common"]["macro_f1"],
            "test_pass_macro_f1": best_modelA_test["test_pass_only"]["macro_f1"],
        },
        modelA_path,
    )

    modelB_path = STAGE3B_MODEL_DIR / "personal_color_mobilenet_baseline.pth"
    torch.save(
        {
            "artifact_type": "stage3b_personal_color_mobilenet_baseline",
            "is_selected_overall_best": (best_modelB["experiment_id"] == best_overall["experiment_id"]),
            "experiment_id": best_modelB["experiment_id"],
            "architecture": "mobilenet_v3_small",
            "regime": best_modelB["regime"],
            "strategy": best_modelB["strategy"],
            "classes": CLASS_ORDER,
            "image_size": CNN_IMAGE_SIZE,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "seed": GLOBAL_SEED,
            "hyperparameters": best_modelB["hyperparameters"],
            "state_dict": trained_cnns[best_modelB["experiment_id"]].state_dict(),
            "validation_pass_macro_f1": best_modelB["validation_pass_common"]["macro_f1"],
            "test_pass_macro_f1": best_modelB_test["test_pass_only"]["macro_f1"],
        },
        modelB_path,
    )

    sample_paths = generate_stage3b_visual_samples(df) if generate_samples else []

    # Save required reports in reports/stage3/personal_color/
    selected_test_primary = (
        best_overall_test["test_pass_only"]
        if best_overall["regime"] == "exp_a_pass_only"
        else best_overall_test["test_pass_review"]
    )
    selected_val_primary = best_overall["validation_native"]

    training_config = {
        "stage": "Stage 3B — Personal Color 4-Class Baseline",
        "classes": CLASS_ORDER,
        "undertone_status": "NOT READY — Undertone untouched per governance rules",
        "pretrained_reference_checkpoint_used": False,
        "seeds": {
            "python_random_seed": GLOBAL_SEED,
            "numpy_random_seed": GLOBAL_SEED,
            "torch_manual_seed": GLOBAL_SEED,
            "torch_deterministic_algorithms": True,
            "pythonhashseed": 42,
            "sklearn_random_state": GLOBAL_SEED,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "device": "cpu (deterministic)",
        },
        "data_audit": audit_info,
        "filtering_regimes": {
            "exp_a_pass_only": {
                "filter": "quality_status == 'PASS'",
                "train_images": int((active_df["split"] == "train").astype(int).mul((active_df["quality_status"] == "PASS").astype(int)).sum()),
                "validation_images": int(len(val_pass_df)),
                "test_images": int(len(test_pass_df)),
            },
            "exp_b_pass_review": {
                "filter": "quality_status in {'PASS', 'REVIEW'}",
                "train_images": int((active_df["split"] == "train").astype(int).mul(active_df["quality_status"].isin(["PASS", "REVIEW"]).astype(int)).sum()),
                "validation_images": int(len(val_pr_df)),
                "test_images": int(len(test_pr_df)),
            },
            "fail_excluded": True,
        },
        "pc3_duplication_control": {
            "strategy_1_group_aware_class_weighted": "Per-sample weight = 1 / (4 * unique_person_groups_in_class * person_group_size_in_train), normalized to mean 1.0",
            "strategy_2_group_capped_sampling_cw": f"Deterministic cap max {GROUP_CAP_MAX_PER_PERSON} cleanest/sharpest images per person_group in train + inverse class weights",
            "validation_test_resampled": False,
        },
        "model_a_features": TABULAR_FEATURE_COLUMNS,
        "model_b_cnn_config": {
            "architecture": "mobilenet_v3_small",
            "image_size": CNN_IMAGE_SIZE,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "augmentation": "RandomHorizontalFlip(p=0.5) ONLY",
            "batch_size": CNN_BATCH_SIZE,
            "epochs": CNN_EPOCHS,
            "learning_rate": CNN_LR,
            "weight_decay": CNN_WEIGHT_DECAY,
            "optimizer": "AdamW",
            "scheduler": f"CosineAnnealingLR(T_max={CNN_EPOCHS})",
        },
        "selection_rule": "Maximize Validation Macro-F1 on common PASS validation set (tie-breaker: PASS+REVIEW val Macro-F1, then person-group Macro-F1). Test never used for selection.",
        "selected_overall_experiment_id": best_overall["experiment_id"],
        "selected_model_a_experiment_id": best_modelA["experiment_id"],
        "selected_model_b_experiment_id": best_modelB["experiment_id"],
        "saved_models": {
            "model_a_feature_baseline": to_posix_relpath(modelA_path),
            "model_b_mobilenet_baseline": to_posix_relpath(modelB_path),
        },
        "visual_validation_samples": sample_paths,
        "total_elapsed_seconds": round(time.time() - t0, 2),
    }

    metrics_payload = {
        "selected_overall_baseline": {
            **best_overall,
            "test_native": selected_test_primary,
            "test_pass_only": best_overall_test["test_pass_only"],
            "test_pass_review": best_overall_test["test_pass_review"],
        },
        "best_model_a_feature_based": {
            **best_modelA,
            "test_pass_only": best_modelA_test["test_pass_only"],
            "test_pass_review": best_modelA_test["test_pass_review"],
        },
        "best_model_b_image_cnn": {
            **best_modelB,
            "test_pass_only": best_modelB_test["test_pass_only"],
            "test_pass_review": best_modelB_test["test_pass_review"],
        },
        "all_validation_experiments": all_experiments,
    }

    cls_report_payload = {
        "selected_overall_experiment_id": best_overall["experiment_id"],
        "validation_native_classification_report": selected_val_primary["sklearn_classification_report"],
        "validation_pass_common_classification_report": best_overall["validation_pass_common"]["sklearn_classification_report"],
        "test_native_classification_report": selected_test_primary["sklearn_classification_report"],
        "test_pass_only_classification_report": best_overall_test["test_pass_only"]["sklearn_classification_report"],
        "test_pass_review_classification_report": best_overall_test["test_pass_review"]["sklearn_classification_report"],
        "person_group_summary": {
            "validation_native": selected_val_primary["person_group_level"],
            "test_pass_only": best_overall_test["test_pass_only"]["person_group_level"],
            "test_pass_review": best_overall_test["test_pass_review"]["person_group_level"],
        },
    }

    cm_payload = {
        "selected_overall_experiment_id": best_overall["experiment_id"],
        "labels": CLASS_ORDER,
        "validation_native": selected_val_primary["confusion_matrix"],
        "validation_pass_common": best_overall["validation_pass_common"]["confusion_matrix"],
        "test_pass_only": best_overall_test["test_pass_only"]["confusion_matrix"],
        "test_pass_review": best_overall_test["test_pass_review"]["confusion_matrix"],
    }

    with open(STAGE3B_REPORT_DIR / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2, ensure_ascii=False)
    with open(STAGE3B_REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
    with open(STAGE3B_REPORT_DIR / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(cls_report_payload, f, indent=2, ensure_ascii=False)
    with open(STAGE3B_REPORT_DIR / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(cm_payload, f, indent=2, ensure_ascii=False)

    cm_rows = []
    for sp_lbl, cm_blk in [
        ("validation_pass_common", best_overall["validation_pass_common"]["confusion_matrix"]),
        ("validation_native", selected_val_primary["confusion_matrix"]),
        ("test_pass_only", best_overall_test["test_pass_only"]["confusion_matrix"]),
        ("test_pass_review", best_overall_test["test_pass_review"]["confusion_matrix"]),
    ]:
        for r_i, act_c in enumerate(CLASS_ORDER):
            cm_rows.append(
                {
                    "split": sp_lbl,
                    "actual_class": act_c,
                    "pred_Spring": cm_blk["counts"][r_i][0],
                    "pred_Summer": cm_blk["counts"][r_i][1],
                    "pred_Autumn": cm_blk["counts"][r_i][2],
                    "pred_Winter": cm_blk["counts"][r_i][3],
                    "row_recall": cm_blk["row_normalized_recall"][r_i][r_i],
                }
            )
    pd.DataFrame(cm_rows).to_csv(STAGE3B_REPORT_DIR / "confusion_matrix.csv", index=False)

    print(f"\n[Stage 3B] Selected Overall Best (Validation): {best_overall['experiment_id']}", flush=True)
    print(
        f"  Val PASS Macro-F1={best_overall['validation_pass_common']['macro_f1']:.4f} | "
        f"Test PASS Macro-F1={best_overall_test['test_pass_only']['macro_f1']:.4f} | "
        f"Test PASS+REV Macro-F1={best_overall_test['test_pass_review']['macro_f1']:.4f}",
        flush=True,
    )
    print(f"[Stage 3B] Completed in {training_config['total_elapsed_seconds']}s.", flush=True)
    return {"config": training_config, "metrics": metrics_payload}


if __name__ == "__main__":
    run_stage3b_training(generate_samples=True)
