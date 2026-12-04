"""Stage 3E — Personal Color Preprocessing & Robustness Experiment (`src/training/train_personal_color_preprocessing.py`).

Tests whether mild, hue-safe color/luminance preprocessing improves the official Stage 3B
`MobileNetV3-Small` baseline (`Test PASS+REVIEW Macro-F1 = 0.6445`, `PG = 0.6027`,
`PC1 = 0.2959`, `PC2 = 0.6461`, `PC3 = 0.6765`) without damaging natural portrait color cues.

Preprocessing variants (all deterministic, applied identically to train/validation/test):
- P0_baseline:         Exact Stage 3B preprocessing (Resize 256x256 + ImageNet norm)
- P1_gray_world_wb:    Mild damped Gray-World white balance (strength=0.35, gain clamped [0.85, 1.15])
- P2_mild_contrast:    Mild exposure & contrast standardization on luminance (damped, hue-preserving)
- P3_wb_plus_contrast: P1 followed by P2
- P4_lab_l_norm:       RGB -> CIE LAB -> mild L-channel CLAHE + gentle L centering (a, b UNTOUCHED) -> RGB

Hard safety rules:
- Raw datasets, Stage 1/2 manifests, Stage 3A/3B/3D models, and Armocromia .pth are READ-ONLY.
- Reproduces Stage 3B P0 baseline FIRST and aborts if reproduction deviates materially.
- Selects final candidate strictly via Validation Macro-F1; Test is evaluated ONLY after selection.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PYTHONHASHSEED"] = "42"

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

if __package__:
    from ..project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath

cv2.setNumThreads(1)

TORCH_CACHE_DIR = PROJECT_ROOT / ".venv" / "cache" / "torch"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)

GLOBAL_SEED = 42
CLASS_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_ORDER)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CNN_IMAGE_SIZE = 256
CNN_BATCH_SIZE = 32
CNN_EPOCHS = 8
CNN_LR = 8e-4
CNN_WEIGHT_DECAY = 1e-2
GROUP_CAP_MAX_PER_PERSON = 2

IMMUTABLE_FILES: dict[str, tuple[Path, int, str]] = {
    "stage3b_mobilenet": (
        MODELS_DIR / "baseline" / "personal_color" / "personal_color_mobilenet_baseline.pth",
        6226747,
        "C2808549B4E51D76583502163B1B8791F2C13B6A11DEA7A9651E5A788C03230E",
    ),
    "stage3d_efficientnet": (
        MODELS_DIR / "baseline" / "personal_color" / "stage3d_efficientnetv2s" / "best_model.pth",
        81628127,
        "BECFD361617FF57BAEEF03C6218F5CB05C5F30CF2B7DD15E92116D3976BC724A",
    ),
    "pretrained_armocromia": (
        MODELS_DIR / "pretrained_reference" / "armocromia_12season_effnetv2s.pth",
        84271743,
        "05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF",
    ),
}

STAGE1_MANIFEST_CSV = MANIFEST_DIR / "personal_color_manifest.csv"
STAGE2_MANIFEST_CSV = MANIFEST_DIR / "personal_color_preprocessing_manifest.csv"

STAGE3E_MODEL_DIR = MODELS_DIR / "baseline" / "personal_color" / "stage3e_preprocessing"
STAGE3E_REPORT_DIR = REPORTS_DIR / "stage3" / "personal_color_preprocessing"
STAGE3E_SAMPLES_DIR = STAGE3E_REPORT_DIR / "samples"

PREPROCESSING_SPECS: dict[str, str] = {
    "P0_baseline": "Exact Stage 3B baseline (Resize 256x256 + ImageNet norm)",
    "P1_gray_world_wb": "Mild damped Gray-World WB (strength=0.35, per-channel gain clamped [0.85, 1.15]) + ImageNet norm",
    "P2_mild_contrast": "Mild hue-preserving luminance exposure & contrast standardization (damped, clamped) + ImageNet norm",
    "P3_wb_plus_contrast": "P1 mild Gray-World WB followed by P2 mild luminance contrast + ImageNet norm",
    "P4_lab_l_norm": "CIE LAB mild L-channel CLAHE (clip=1.5, blend=0.35) + gentle L centering; a & b channels untouched + ImageNet norm",
}

STAGE3B_BENCHMARK = {
    "test_pass_review_macro_f1": 0.6445,
    "test_pass_review_bal_acc": 0.6533,
    "test_pass_review_pg_macro_f1": 0.6027,
    "test_pass_macro_f1": 0.6373,
    "pc1_pass_macro_f1": 0.2959,
    "pc2_pass_macro_f1": 0.6461,
    "pc3_pass_macro_f1": 0.6765,
}


def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def verify_immutable_hashes() -> dict[str, Any]:
    out = {}
    for key, (path, exp_sz, exp_sha) in IMMUTABLE_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Immutable file missing: {path}")
        sz = path.stat().st_size
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        sha = h.hexdigest().upper()
        if sz != exp_sz or sha != exp_sha:
            raise RuntimeError(f"IMMUTABILITY FAILURE on {key}: size={sz} vs {exp_sz}, sha={sha} vs {exp_sha}")
        out[key] = {"path": to_posix_relpath(path), "size_bytes": int(sz), "sha256": sha, "ok": True}
    return out


# ---------------- Mild, Hue-Safe Preprocessing Functions ----------------


def _mild_gray_world_wb(rgb: np.ndarray, strength: float = 0.35) -> np.ndarray:
    arr = rgb.astype(np.float32)
    # Exclude near-black border pixels from mean estimation
    mask = arr.mean(axis=2) > 15.0
    if int(mask.sum()) < 64:
        return rgb
    means = arr[mask].mean(axis=0)  # [R, G, B]
    gray = float(means.mean())
    if gray < 1.0:
        return rgb
    raw_gain = gray / np.maximum(means, 1.0)
    damped_gain = 1.0 + strength * (raw_gain - 1.0)
    clamped_gain = np.clip(damped_gain, 0.85, 1.15)
    out = np.clip(arr * clamped_gain.reshape(1, 1, 3), 0.0, 255.0)
    return out.astype(np.uint8)


def _mild_luminance_contrast(rgb: np.ndarray) -> np.ndarray:
    """Hue-preserving mild exposure & contrast normalization using scalar RGB luma gain."""
    arr = rgb.astype(np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mask = luma > 15.0
    if int(mask.sum()) < 64:
        return rgb
    cur_mean = float(luma[mask].mean())
    cur_std = float(luma[mask].std())
    # Gentle exposure pull toward target mean luma 128 (damped 0.30, clamped [0.88, 1.14])
    exp_gain = 1.0 + 0.30 * ((128.0 / max(cur_mean, 20.0)) - 1.0)
    exp_gain = float(np.clip(exp_gain, 0.88, 1.14))
    arr = arr * exp_gain
    # Gentle contrast pull toward target std 52 (damped 0.25, clamped [0.90, 1.12])
    c_gain = 1.0 + 0.25 * ((52.0 / max(cur_std, 15.0)) - 1.0)
    c_gain = float(np.clip(c_gain, 0.90, 1.12))
    mean_rgb = arr[mask].mean(axis=0, keepdims=True)
    arr = mean_rgb + c_gain * (arr - mean_rgb)
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def _lab_l_channel_norm(rgb: np.ndarray) -> np.ndarray:
    """Normalize CIE LAB L channel mildly while keeping a and b chrominance 100% untouched."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L).astype(np.float32)
    L_orig = L.astype(np.float32)
    L_blend = 0.65 * L_orig + 0.35 * L_clahe
    # Gentle global L mean centering toward 135 (damped 0.25, clamped shift [-14, +14])
    mask = L_orig > 15.0
    if int(mask.sum()) >= 64:
        shift = float(np.clip(0.25 * (135.0 - float(L_blend[mask].mean())), -14.0, 14.0))
        L_blend = L_blend + shift
    L_out = np.clip(L_blend, 0.0, 255.0).astype(np.uint8)
    lab_out = cv2.merge([L_out, a, b])
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)


def apply_preprocessing_rgb(rgb: np.ndarray, variant: str) -> np.ndarray:
    if variant == "P0_baseline":
        return rgb
    if variant == "P1_gray_world_wb":
        return _mild_gray_world_wb(rgb, strength=0.35)
    if variant == "P2_mild_contrast":
        return _mild_luminance_contrast(rgb)
    if variant == "P3_wb_plus_contrast":
        return _mild_luminance_contrast(_mild_gray_world_wb(rgb, strength=0.35))
    if variant == "P4_lab_l_norm":
        return _lab_l_channel_norm(rgb)
    raise ValueError(f"Unknown preprocessing variant: {variant}")


class PreprocessedFaceCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, variant: str) -> None:
        self.paths = [str(PROJECT_ROOT / p) for p in df["processed_path"].tolist()]
        self.variant = variant
        self.base_tf = transforms.Compose(
            [
                transforms.Resize((CNN_IMAGE_SIZE, CNN_IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            rgb_im = im.convert("RGB")
            if self.variant != "P0_baseline":
                rgb_np = np.asarray(rgb_im, dtype=np.uint8)
                rgb_np = apply_preprocessing_rgb(rgb_np, self.variant)
                rgb_im = Image.fromarray(rgb_np, mode="RGB")
            return self.base_tf(rgb_im)


# ---------------- MobileNetV3-Small (Identical to Stage 3B) ----------------


def build_mobilenet_v3_small(seed: int = GLOBAL_SEED) -> nn.Module:
    set_all_seeds(seed)
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net = models.mobilenet_v3_small(weights=weights)
    for param in net.features[:8].parameters():
        param.requires_grad = False
    in_feats = net.classifier[3].in_features
    net.classifier[3] = nn.Linear(in_feats, len(CLASS_ORDER))
    return net


def _forward_from_stem(net: nn.Module, stem_feat: torch.Tensor) -> torch.Tensor:
    x = net.features[8:](stem_feat)
    x = net.avgpool(x)
    x = torch.flatten(x, 1)
    return net.classifier(x)


def precompute_mobilenet_stem(df: pd.DataFrame, variant: str) -> tuple[torch.Tensor, torch.Tensor]:
    t0 = time.time()
    stem = build_mobilenet_v3_small(seed=GLOBAL_SEED).features[:8]
    stem.eval()
    loader = DataLoader(PreprocessedFaceCropDataset(df, variant=variant), batch_size=64, shuffle=False, num_workers=0)
    orig_c, flip_c = [], []
    with torch.no_grad():
        for xb in loader:
            orig_c.append(stem(xb))
            flip_c.append(stem(torch.flip(xb, dims=[3])))
    f_orig = torch.cat(orig_c, dim=0)
    f_flip = torch.cat(flip_c, dim=0)
    print(f"[Stage 3E] Precomputed {variant} MobileNet stem {list(f_orig.shape)} in {time.time() - t0:.1f}s", flush=True)
    return f_orig, f_flip


def predict_from_stem(net: nn.Module, stem_feats: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(stem_feats), 128):
            logits = _forward_from_stem(net, stem_feats[i : i + 128])
            probs_list.append(torch.softmax(logits, dim=1).numpy())
    prob_mat = np.vstack(probs_list)
    preds = np.array([IDX_TO_CLASS[int(i)] for i in np.argmax(prob_mat, axis=1)])
    return preds, prob_mat


def predict_end_to_end(net: nn.Module, df: pd.DataFrame, variant: str) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    loader = DataLoader(PreprocessedFaceCropDataset(df, variant=variant), batch_size=64, shuffle=False, num_workers=0)
    probs_list = []
    with torch.no_grad():
        for xb in loader:
            logits = net(xb)
            probs_list.append(torch.softmax(logits, dim=1).numpy())
    prob_mat = np.vstack(probs_list)
    preds = np.array([IDX_TO_CLASS[int(i)] for i in np.argmax(prob_mat, axis=1)])
    return preds, prob_mat


def load_and_verify_manifests() -> tuple[pd.DataFrame, dict[str, Any]]:
    s1 = pd.read_csv(STAGE1_MANIFEST_CSV)
    s2 = pd.read_csv(STAGE2_MANIFEST_CSV)
    if not (len(s1) == len(s2) == 7914):
        raise RuntimeError(f"Unexpected manifest lengths: s1={len(s1)}, s2={len(s2)}")
    for col in ("image_path", "person_group", "source_group", "split"):
        if not (s1[col] == s2[col]).all():
            raise RuntimeError(f"Stage 1/2 mismatch in {col}")

    df = s2.copy()
    df["sha256"] = s1["sha256"]
    df["processed_path"] = df["processed_path"].fillna("").astype(str)
    act = df[df["split"].isin(["train", "validation", "test"])].copy()

    for col in ("person_group", "source_group", "sha256"):
        tr = set(act.loc[act["split"] == "train", col])
        va = set(act.loc[act["split"] == "validation", col])
        te = set(act.loc[act["split"] == "test", col])
        if (tr & va) or (tr & te) or (va & te):
            raise RuntimeError(f"Leakage detected in {col}")

    pc3 = act[act["dataset_source"] == "personal_color_dataset_3"]
    if int((pc3.groupby("source_group")["split"].nunique() > 1).sum()) > 0:
        raise RuntimeError("PC3 9x source_group split across splits")

    usable = act[act["quality_status"].isin(["PASS", "REVIEW"])].copy().reset_index(drop=True)
    usable["_cache_idx"] = np.arange(len(usable), dtype=int)
    audit = {
        "total_manifest_rows": int(len(df)),
        "usable_pass_review_rows": int(len(usable)),
        "pass_rows": int((usable["quality_status"] == "PASS").sum()),
        "review_rows": int((usable["quality_status"] == "REVIEW").sum()),
        "fail_excluded_rows": int((df["quality_status"] == "FAIL").sum()),
        "zero_leakage_verified": True,
    }
    return usable, audit


def prepare_train_control(train_df: pd.DataFrame, strategy: str, seed: int = GLOBAL_SEED) -> tuple[pd.DataFrame, np.ndarray]:
    set_all_seeds(seed)
    tr = train_df.reset_index(drop=True)
    if strategy == "group_aware_class_weighted":
        pg_sizes = tr.groupby("person_group")["image_path"].transform("count").to_numpy(dtype=np.float64)
        cls_pg_n = tr.groupby("class")["person_group"].nunique().to_dict()
        cls_unique_arr = tr["class"].map(cls_pg_n).to_numpy(dtype=np.float64)
        raw_w = 1.0 / (len(CLASS_ORDER) * cls_unique_arr * pg_sizes)
        norm_w = raw_w * (len(tr) / float(np.sum(raw_w)))
        return tr, norm_w
    if strategy == "group_capped_sampling_cw":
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
        return capped, w
    raise ValueError(f"Unknown strategy: {strategy}")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    person_groups: np.ndarray,
    dataset_sources: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_ORDER, zero_division=0)
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(cm.sum(axis=1, keepdims=True), 1))

    per_class = {
        CLASS_ORDER[i]: {
            "precision": round(float(pr[i]), 4),
            "recall": round(float(rc[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(len(CLASS_ORDER))
    }

    pg_df = pd.DataFrame({"pg": person_groups, "y_true": y_true, "y_pred": y_pred})
    for ci, cname in enumerate(CLASS_ORDER):
        pg_df[f"p_{cname}"] = y_prob[:, ci]

    pg_true_l, pg_pred_l = [], []
    for _, grp in pg_df.groupby("pg", sort=True):
        pg_true_l.append(str(grp["y_true"].iloc[0]))
        mean_p = np.array([grp[f"p_{c}"].mean() for c in CLASS_ORDER])
        pg_pred_l.append(CLASS_ORDER[int(np.argmax(mean_p))])

    pg_true = np.asarray(pg_true_l)
    pg_pred = np.asarray(pg_pred_l)
    p_pr, p_rc, p_f1, p_sup = precision_recall_fscore_support(pg_true, pg_pred, labels=CLASS_ORDER, zero_division=0)

    by_ds = {}
    for ds_name in sorted(set(dataset_sources.tolist())):
        mask = dataset_sources == ds_name
        if int(np.sum(mask)) == 0:
            continue
        by_ds[ds_name] = {
            "count": int(np.sum(mask)),
            "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
            "macro_f1": round(
                float(f1_score(y_true[mask], y_pred[mask], labels=CLASS_ORDER, average="macro", zero_division=0)),
                4,
            ),
        }

    return {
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
            "macro_f1": round(float(f1_score(pg_true, pg_pred, labels=CLASS_ORDER, average="macro", zero_division=0)), 4),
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
        "by_dataset_source": by_ds,
        "sklearn_classification_report": classification_report(
            y_true, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
        ),
    }


def train_mobilenet_exp(
    train_df: pd.DataFrame,
    val_native_df: pd.DataFrame,
    val_pass_df: pd.DataFrame,
    strategy: str,
    stem_orig: torch.Tensor,
    stem_flip: torch.Tensor,
    seed: int = GLOBAL_SEED,
) -> tuple[nn.Module, dict[str, Any]]:
    """Exact Stage 3B deterministic training loop for MobileNetV3-Small."""
    set_all_seeds(seed)
    eff_tr_df, sample_w = prepare_train_control(train_df, strategy=strategy, seed=seed)

    tr_idx = eff_tr_df["_cache_idx"].to_numpy(dtype=int)
    va_nat_idx = val_native_df["_cache_idx"].to_numpy(dtype=int)
    va_pass_idx = val_pass_df["_cache_idx"].to_numpy(dtype=int)

    tr_orig, tr_flip = stem_orig[tr_idx], stem_flip[tr_idx]
    va_nat_f, va_pass_f = stem_orig[va_nat_idx], stem_orig[va_pass_idx]

    y_tr_t = torch.tensor([CLASS_TO_IDX[str(c)] for c in eff_tr_df["class"].tolist()], dtype=torch.long)
    w_tr_t = torch.tensor(sample_w, dtype=torch.float32)

    net = build_mobilenet_v3_small(seed=seed)
    net.features[:8].eval()
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=CNN_LR, weight_decay=CNN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CNN_EPOCHS)
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_val_f1 = -1.0
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    history = []

    y_va_true = val_native_df["class"].to_numpy()
    n_tr = len(eff_tr_df)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    for ep in range(1, CNN_EPOCHS + 1):
        net.features[8:].train()
        net.classifier.train()
        net.features[:8].eval()

        perm = rng.permutation(n_tr)
        flip_flags = rng.random(n_tr) < 0.5
        tot_loss, tot_w = 0.0, 0.0

        for b_start in range(0, n_tr, CNN_BATCH_SIZE):
            b_idx = perm[b_start : b_start + CNN_BATCH_SIZE]
            b_flip = flip_flags[b_start : b_start + CNN_BATCH_SIZE]
            xb = torch.where(torch.tensor(b_flip, dtype=torch.bool).view(-1, 1, 1, 1), tr_flip[b_idx], tr_orig[b_idx])
            yb = y_tr_t[b_idx]
            wb = w_tr_t[b_idx]

            optimizer.zero_grad()
            logits = _forward_from_stem(net, xb)
            per_loss = criterion(logits, yb)
            loss = (per_loss * wb).sum() / torch.clamp(wb.sum(), min=1e-6)
            loss.backward()
            optimizer.step()
            tot_loss += float((per_loss.detach() * wb).sum().item())
            tot_w += float(wb.sum().item())
        scheduler.step()

        va_pred, _ = predict_from_stem(net, va_nat_f)
        va_mf1 = float(f1_score(y_va_true, va_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
        va_acc = float(accuracy_score(y_va_true, va_pred))
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tot_loss / max(tot_w, 1e-6), 4),
                "val_macro_f1": round(va_mf1, 4),
                "val_accuracy": round(va_acc, 4),
            }
        )
        if va_mf1 > best_val_f1:
            best_val_f1 = va_mf1
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = ep

    net.load_state_dict(best_state)
    va_nat_pred, va_nat_prob = predict_from_stem(net, va_nat_f)
    va_pass_pred, va_pass_prob = predict_from_stem(net, va_pass_f)

    val_nat_m = compute_metrics(
        val_native_df["class"].to_numpy(),
        va_nat_pred,
        val_native_df["person_group"].to_numpy(),
        val_native_df["dataset_source"].to_numpy(),
        va_nat_prob,
    )
    val_pass_m = compute_metrics(
        val_pass_df["class"].to_numpy(),
        va_pass_pred,
        val_pass_df["person_group"].to_numpy(),
        val_pass_df["dataset_source"].to_numpy(),
        va_pass_prob,
    )
    meta = {
        "strategy": strategy,
        "epochs": CNN_EPOCHS,
        "best_epoch": best_epoch,
        "effective_train_rows": int(len(eff_tr_df)),
        "effective_train_person_groups": int(eff_tr_df["person_group"].nunique()),
        "train_seconds": round(time.time() - t0, 2),
        "epoch_history": history,
        "validation_native": val_nat_m,
        "validation_pass_common": val_pass_m,
    }
    return net, meta


# ---------------- Visual Boards (9 Required Boards) ----------------


def _make_standard_board(rows_info: list[dict[str, Any]], title: str, out_path: Path, variant: str, cols: int = 4) -> str:
    tile_w, tile_h = 230, 285
    header_h = 44
    n = len(rows_info)
    r_cnt = max(1, (n + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * tile_w, header_h + r_cnt * tile_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, cols * tile_w, header_h], fill=(28, 35, 49))
    draw.text((12, 14), title, fill=(255, 255, 255))

    for i, item in enumerate(rows_info):
        r, c = divmod(i, cols)
        x0, y0 = c * tile_w, header_h + r * tile_h
        try:
            with Image.open(PROJECT_ROOT / item["processed_path"]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                rgb = apply_preprocessing_rgb(rgb, variant)
                im_r = ImageOps.fit(Image.fromarray(rgb), (tile_w - 16, 185))
                canvas.paste(im_r, (x0 + 8, y0 + 6))
        except Exception:
            pass
        ok = item["actual"] == item["pred_3e"]
        color = (20, 120, 50) if ok else (185, 30, 30)
        draw.text((x0 + 8, y0 + 196), f"True: {item['actual']} | 3E: {item['pred_3e']}", fill=color)
        draw.text((x0 + 8, y0 + 214), f"3B: {item['pred_3b']} | Conf3E: {item['conf_3e']:.2f}", fill=(40, 40, 40))
        draw.text((x0 + 8, y0 + 232), f"{item['ds_short']} | {item['pg']}", fill=(90, 90, 90))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return to_posix_relpath(out_path)


def _make_before_after_board(rows_info: list[dict[str, Any]], variant: str, out_path: Path) -> str:
    """Side-by-side P0 (left) vs Stage 3E preprocessing (right) for 4 diverse samples."""
    tile_w, tile_h = 460, 260
    header_h = 44
    cols = 2
    r_cnt = max(1, (len(rows_info) + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * tile_w, header_h + r_cnt * tile_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, cols * tile_w, header_h], fill=(28, 35, 49))
    draw.text((12, 14), f"Stage 3E — Baseline P0 (Left) vs {variant} (Right)", fill=(255, 255, 255))

    for i, item in enumerate(rows_info[:4]):
        r, c = divmod(i, cols)
        x0, y0 = c * tile_w, header_h + r * tile_h
        try:
            with Image.open(PROJECT_ROOT / item["processed_path"]) as im:
                rgb0 = np.asarray(im.convert("RGB"), dtype=np.uint8)
                rgb1 = apply_preprocessing_rgb(rgb0, variant)
                canvas.paste(ImageOps.fit(Image.fromarray(rgb0), (210, 190)), (x0 + 10, y0 + 8))
                canvas.paste(ImageOps.fit(Image.fromarray(rgb1), (210, 190)), (x0 + 232, y0 + 8))
        except Exception:
            pass
        draw.text(
            (x0 + 10, y0 + 204),
            f"True: {item['actual']} | 3B(P0): {item['pred_3b']} | 3E({variant}): {item['pred_3e']} ({item['conf_3e']:.2f})",
            fill=(30, 30, 30),
        )
        draw.text((x0 + 10, y0 + 224), f"{item['ds_short']} | {item['pg']}", fill=(90, 90, 90))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return to_posix_relpath(out_path)


def generate_all_visual_boards(
    test_pr_df: pd.DataFrame,
    pred_3b: np.ndarray,
    pred_3e: np.ndarray,
    prob_3e: np.ndarray,
    variant: str,
) -> list[str]:
    vis = test_pr_df.copy().reset_index(drop=True)
    vis["pred_3b"] = pred_3b
    vis["pred_3e"] = pred_3e
    vis["conf_3e"] = np.max(prob_3e, axis=1)
    vis["ds_short"] = vis["dataset_source"].map(
        {"personal_color_dataset_1": "PC1", "personal_color_dataset_2": "PC2", "personal_color_dataset_3": "PC3"}
    )

    def _to_items(sub: pd.DataFrame, limit: int = 8) -> list[dict[str, Any]]:
        return [
            {
                "processed_path": str(row["processed_path"]),
                "actual": str(row["class"]),
                "pred_3b": str(row["pred_3b"]),
                "pred_3e": str(row["pred_3e"]),
                "conf_3e": float(row["conf_3e"]),
                "ds_short": str(row["ds_short"]),
                "pg": str(row["person_group"]),
            }
            for _, row in sub.head(limit).iterrows()
        ]

    paths = []
    # 01: Side-by-side P0 vs 3E (pick 1 per season, preferring changed predictions)
    ba_rows = []
    for s in CLASS_ORDER:
        sub = vis[vis["class"] == s].sort_values(
            by=["conf_3e", "image_path"], ascending=[False, True]
        )
        diff = sub[sub["pred_3b"] != sub["pred_3e"]]
        ba_rows.append((diff if len(diff) > 0 else sub).iloc[0])
    paths.append(
        _make_before_after_board(
            _to_items(pd.DataFrame(ba_rows), 4),
            variant,
            STAGE3E_SAMPLES_DIR / "01_baseline_vs_stage3e_samples.jpg",
        )
    )

    # 02-05: Per season
    for s, fname in [
        ("Spring", "02_stage3e_spring_samples.jpg"),
        ("Summer", "03_stage3e_summer_samples.jpg"),
        ("Autumn", "04_stage3e_autumn_samples.jpg"),
        ("Winter", "05_stage3e_winter_samples.jpg"),
    ]:
        sub = vis[vis["class"] == s].sort_values(["conf_3e", "image_path"], ascending=[False, True])
        paths.append(
            _make_standard_board(
                _to_items(sub, 8), f"Stage 3E ({variant}) — Actual {s} Samples", STAGE3E_SAMPLES_DIR / fname, variant
            )
        )

    # 06: Misclassified
    mis = vis[vis["class"] != vis["pred_3e"]].sort_values(["conf_3e", "image_path"], ascending=[False, True])
    paths.append(
        _make_standard_board(
            _to_items(mis, 8),
            f"Stage 3E ({variant}) — Misclassified Samples (3B vs 3E)",
            STAGE3E_SAMPLES_DIR / "06_stage3e_misclassified_samples.jpg",
            variant,
        )
    )

    # 07-09: PC1, PC2, PC3
    for ds_full, ds_short, fname in [
        ("personal_color_dataset_1", "PC1", "07_stage3e_pc1_samples.jpg"),
        ("personal_color_dataset_2", "PC2", "08_stage3e_pc2_samples.jpg"),
        ("personal_color_dataset_3", "PC3", "09_stage3e_pc3_samples.jpg"),
    ]:
        sub = vis[vis["dataset_source"] == ds_full].sort_values("image_path")
        paths.append(
            _make_standard_board(
                _to_items(sub, 8),
                f"Stage 3E ({variant}) — {ds_short} Test Samples",
                STAGE3E_SAMPLES_DIR / fname,
                variant,
            )
        )
    return paths


def decide_stage3e(test_pr: dict[str, Any], test_pass: dict[str, Any]) -> tuple[str, str]:
    mf1 = test_pr["macro_f1"]
    pg = test_pr["person_group_level"]["macro_f1"]
    pc1 = test_pass["by_dataset_source"]["personal_color_dataset_1"]["macro_f1"]
    pc2 = test_pass["by_dataset_source"]["personal_color_dataset_2"]["macro_f1"]
    pc3 = test_pass["by_dataset_source"]["personal_color_dataset_3"]["macro_f1"]
    delta = mf1 - STAGE3B_BENCHMARK["test_pass_review_macro_f1"]

    if delta >= 0.02 and pg >= STAGE3B_BENCHMARK["test_pass_review_pg_macro_f1"] and pc1 > STAGE3B_BENCHMARK["pc1_pass_macro_f1"] and pc2 >= 0.58 and pc3 >= 0.64:
        return "STRONG IMPROVEMENT", f"Macro-F1 improved by {delta:+.4f} (>= +0.02) with stable PG ({pg:.4f}) and improved PC1 ({pc1:.4f}) without harming PC2/PC3."
    if delta > 0.01 and pg >= STAGE3B_BENCHMARK["test_pass_review_pg_macro_f1"] - 0.005 and pc2 >= 0.58 and pc3 >= 0.64:
        return "PROMISING", f"Macro-F1 improved by {delta:+.4f} ({mf1:.4f} vs 0.6445) with stable PG ({pg:.4f}) and no fatal PC2/PC3 drop."
    if delta > 0.0 and delta <= 0.01:
        return "COMPARABLE", f"Macro-F1 delta is marginal ({delta:+.4f}, < +0.01; {mf1:.4f} vs 0.6445), not a decisive improvement over Stage 3B."
    return "NOT BETTER", f"Test PASS+REVIEW Macro-F1 ({mf1:.4f}) did not beat Stage 3B baseline (0.6445, delta={delta:+.4f}; PG={pg:.4f} vs 0.6027)."


def main() -> None:
    t_total = time.time()
    set_all_seeds(GLOBAL_SEED)

    hashes_before = verify_immutable_hashes()
    usable_df, data_audit = load_and_verify_manifests()

    tr_pr_df = usable_df[usable_df["split"] == "train"].reset_index(drop=True)
    va_pr_df = usable_df[usable_df["split"] == "validation"].reset_index(drop=True)
    tr_pass_df = usable_df[(usable_df["split"] == "train") & (usable_df["quality_status"] == "PASS")].reset_index(drop=True)
    va_pass_df = usable_df[(usable_df["split"] == "validation") & (usable_df["quality_status"] == "PASS")].reset_index(drop=True)
    te_pass_df = usable_df[(usable_df["split"] == "test") & (usable_df["quality_status"] == "PASS")].reset_index(drop=True)
    te_pr_df = usable_df[usable_df["split"] == "test"].reset_index(drop=True)

    strategies = ["group_capped_sampling_cw", "group_aware_class_weighted"]
    all_experiments: list[dict[str, Any]] = []
    trained_states: dict[str, dict[str, torch.Tensor]] = {}

    # 1. Run Priority 1: Experiment B (PASS+REVIEW) across P0, P1, P2, P3, P4 x 2 strategies
    p0_repro_info: dict[str, Any] = {}
    p0_test_pr_preds: np.ndarray | None = None

    for variant in ["P0_baseline", "P1_gray_world_wb", "P2_mild_contrast", "P3_wb_plus_contrast", "P4_lab_l_norm"]:
        s_orig, s_flip = precompute_mobilenet_stem(usable_df, variant=variant)
        for strat in strategies:
            exp_id = f"exp_b_pass_review__{variant}__{strat}"
            net, meta = train_mobilenet_exp(tr_pr_df, va_pr_df, va_pass_df, strat, s_orig, s_flip, seed=GLOBAL_SEED)
            rec = {"experiment_id": exp_id, "regime": "exp_b_pass_review", "preprocessing": variant, **meta}
            all_experiments.append(rec)
            trained_states[exp_id] = copy.deepcopy(net.state_dict())
            print(
                f"  [{exp_id}] ep={rec['best_epoch']}/8 val_nat={rec['validation_native']['macro_f1']:.4f} "
                f"val_pass={rec['validation_pass_common']['macro_f1']:.4f} val_pg={rec['validation_native']['person_group_level']['macro_f1']:.4f} ({rec['train_seconds']:.1f}s)",
                flush=True,
            )

            # Mandatory Section 3: Baseline Reproduction Verification on P0 + group_capped_sampling_cw
            if variant == "P0_baseline" and strat == "group_capped_sampling_cw":
                p0_pr_pred, p0_pr_prob = predict_end_to_end(net, te_pr_df, variant="P0_baseline")
                p0_pr_m = compute_metrics(
                    te_pr_df["class"].to_numpy(),
                    p0_pr_pred,
                    te_pr_df["person_group"].to_numpy(),
                    te_pr_df["dataset_source"].to_numpy(),
                    p0_pr_prob,
                )
                p0_test_pr_preds = p0_pr_pred
                p0_repro_info = {
                    "reproduced_test_pr_macro_f1": p0_pr_m["macro_f1"],
                    "expected_stage3b_macro_f1": STAGE3B_BENCHMARK["test_pass_review_macro_f1"],
                    "reproduced_test_pr_bal_acc": p0_pr_m["balanced_accuracy"],
                    "reproduced_test_pr_pg_macro_f1": p0_pr_m["person_group_level"]["macro_f1"],
                    "abs_diff_macro_f1": round(abs(p0_pr_m["macro_f1"] - STAGE3B_BENCHMARK["test_pass_review_macro_f1"]), 6),
                }
                print(f"[Stage 3E] Baseline P0 Reproduction Check: {p0_repro_info}", flush=True)
                if p0_repro_info["abs_diff_macro_f1"] > 0.005:
                    raise RuntimeError(f"STOP: Stage 3B baseline reproduction mismatch! {p0_repro_info}")
        del s_orig, s_flip
        gc.collect()

    # 2. Identify best non-P0 preprocessing on Validation Macro-F1 and test it (+ P0) on Experiment A (PASS-only)
    non_p0_b = [e for e in all_experiments if e["preprocessing"] != "P0_baseline"]
    best_non_p0_b = max(
        non_p0_b,
        key=lambda e: (
            e["validation_native"]["macro_f1"],
            e["validation_pass_common"]["macro_f1"],
            e["validation_native"]["person_group_level"]["macro_f1"],
        ),
    )
    top_variant = best_non_p0_b["preprocessing"]
    print(f"[Stage 3E] Top non-P0 variant on Exp B Validation: {top_variant} -> running Exp A PASS-only check", flush=True)

    for variant in ["P0_baseline", top_variant]:
        s_orig, s_flip = precompute_mobilenet_stem(usable_df, variant=variant)
        for strat in strategies:
            exp_id = f"exp_a_pass_only__{variant}__{strat}"
            net, meta = train_mobilenet_exp(tr_pass_df, va_pass_df, va_pass_df, strat, s_orig, s_flip, seed=GLOBAL_SEED)
            rec = {"experiment_id": exp_id, "regime": "exp_a_pass_only", "preprocessing": variant, **meta}
            all_experiments.append(rec)
            trained_states[exp_id] = copy.deepcopy(net.state_dict())
            print(
                f"  [{exp_id}] ep={rec['best_epoch']}/8 val_pass={rec['validation_pass_common']['macro_f1']:.4f} "
                f"val_pg={rec['validation_native']['person_group_level']['macro_f1']:.4f} ({rec['train_seconds']:.1f}s)",
                flush=True,
            )
        del s_orig, s_flip
        gc.collect()

    # 3. Select the single best non-P0 Stage 3E candidate strictly via Validation Macro-F1 (common PASS, tie-break native, then PG)
    non_p0_all = [e for e in all_experiments if e["preprocessing"] != "P0_baseline"]
    best_3e = max(
        non_p0_all,
        key=lambda e: (
            e["validation_pass_common"]["macro_f1"],
            e["validation_native"]["macro_f1"],
            e["validation_native"]["person_group_level"]["macro_f1"],
        ),
    )
    best_3e_id = best_3e["experiment_id"]
    best_3e_var = best_3e["preprocessing"]

    # 4. Evaluate ONLY the selected Stage 3E candidate on Test (end-to-end)
    best_net = build_mobilenet_v3_small(seed=GLOBAL_SEED)
    best_net.load_state_dict(trained_states[best_3e_id], strict=True)
    te_pass_pred, te_pass_prob = predict_end_to_end(best_net, te_pass_df, variant=best_3e_var)
    te_pr_pred, te_pr_prob = predict_end_to_end(best_net, te_pr_df, variant=best_3e_var)

    te_pass_m = compute_metrics(
        te_pass_df["class"].to_numpy(),
        te_pass_pred,
        te_pass_df["person_group"].to_numpy(),
        te_pass_df["dataset_source"].to_numpy(),
        te_pass_prob,
    )
    te_pr_m = compute_metrics(
        te_pr_df["class"].to_numpy(),
        te_pr_pred,
        te_pr_df["person_group"].to_numpy(),
        te_pr_df["dataset_source"].to_numpy(),
        te_pr_prob,
    )

    decision_label, decision_reason = decide_stage3e(te_pr_m, te_pass_m)

    # 5. Save model artifacts
    STAGE3E_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_pth = STAGE3E_MODEL_DIR / "best_model.pth"
    torch.save(
        {
            "artifact_type": "stage3e_personal_color_mobilenet_preprocessing",
            "experiment_id": best_3e_id,
            "architecture": "mobilenet_v3_small",
            "preprocessing_variant": best_3e_var,
            "preprocessing_description": PREPROCESSING_SPECS[best_3e_var],
            "regime": best_3e["regime"],
            "strategy": best_3e["strategy"],
            "classes": CLASS_ORDER,
            "image_size": CNN_IMAGE_SIZE,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "seed": GLOBAL_SEED,
            "best_epoch": best_3e["best_epoch"],
            "state_dict": trained_states[best_3e_id],
            "validation_pass_macro_f1": best_3e["validation_pass_common"]["macro_f1"],
            "test_pass_macro_f1": te_pass_m["macro_f1"],
            "test_pass_review_macro_f1": te_pr_m["macro_f1"],
        },
        best_pth,
    )

    (STAGE3E_MODEL_DIR / "model_config.json").write_text(
        json.dumps(
            {
                "architecture": "mobilenet_v3_small",
                "preprocessing_variant": best_3e_var,
                "preprocessing_description": PREPROCESSING_SPECS[best_3e_var],
                "classes": CLASS_ORDER,
                "image_size": CNN_IMAGE_SIZE,
                "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                "seed": GLOBAL_SEED,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 6. Visual boards (all 9 required boards)
    assert p0_test_pr_preds is not None
    board_paths = generate_all_visual_boards(te_pr_df, p0_test_pr_preds, te_pr_pred, te_pr_prob, best_3e_var)

    # Verify immutable hashes AFTER experiment
    hashes_after = verify_immutable_hashes()

    # 7. Save all required reports & CSVs
    STAGE3E_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    training_cfg = {
        "stage": "Stage 3E — Personal Color Preprocessing & Robustness Experiment",
        "architecture": "mobilenet_v3_small",
        "seed": GLOBAL_SEED,
        "deterministic": True,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "opencv": cv2.__version__,
        },
        "immutable_hashes_before": hashes_before,
        "immutable_hashes_after": hashes_after,
        "baseline_p0_reproduction": p0_repro_info,
        "data_audit": data_audit,
        "preprocessing_specs": PREPROCESSING_SPECS,
        "selected_experiment_id": best_3e_id,
        "selected_preprocessing": best_3e_var,
        "selected_regime": best_3e["regime"],
        "selected_strategy": best_3e["strategy"],
        "visual_boards": board_paths,
        "total_elapsed_seconds": round(time.time() - t_total, 2),
    }
    (STAGE3E_MODEL_DIR / "training_config.json").write_text(json.dumps(training_cfg, indent=2), encoding="utf-8")

    # experiment_results.csv
    exp_rows = [
        {
            "experiment_id": e["experiment_id"],
            "regime": e["regime"],
            "preprocessing": e["preprocessing"],
            "strategy": e["strategy"],
            "best_epoch": e["best_epoch"],
            "effective_train_rows": e["effective_train_rows"],
            "val_native_acc": e["validation_native"]["accuracy"],
            "val_native_bal_acc": e["validation_native"]["balanced_accuracy"],
            "val_native_macro_f1": e["validation_native"]["macro_f1"],
            "val_native_pg_macro_f1": e["validation_native"]["person_group_level"]["macro_f1"],
            "val_pass_common_macro_f1": e["validation_pass_common"]["macro_f1"],
            "train_seconds": e["train_seconds"],
        }
        for e in all_experiments
    ]
    pd.DataFrame(exp_rows).sort_values("val_pass_common_macro_f1", ascending=False).to_csv(
        STAGE3E_REPORT_DIR / "experiment_results.csv", index=False
    )

    # preprocessing_comparison.csv (best validation run per preprocessing variant P0..P4)
    p_comp_rows = []
    for var in ["P0_baseline", "P1_gray_world_wb", "P2_mild_contrast", "P3_wb_plus_contrast", "P4_lab_l_norm"]:
        cand = [e for e in all_experiments if e["preprocessing"] == var]
        top_e = max(cand, key=lambda e: (e["validation_pass_common"]["macro_f1"], e["validation_native"]["macro_f1"]))
        is_sel = (top_e["experiment_id"] == best_3e_id)
        is_p0 = (var == "P0_baseline")
        p_comp_rows.append(
            {
                "preprocessing": var,
                "best_experiment_id": top_e["experiment_id"],
                "val_pass_macro_f1": top_e["validation_pass_common"]["macro_f1"],
                "val_native_macro_f1": top_e["validation_native"]["macro_f1"],
                "val_pg_macro_f1": top_e["validation_native"]["person_group_level"]["macro_f1"],
                "test_pass_review_macro_f1": (
                    STAGE3B_BENCHMARK["test_pass_review_macro_f1"]
                    if is_p0
                    else (te_pr_m["macro_f1"] if is_sel else None)
                ),
                "test_pg_macro_f1": (
                    STAGE3B_BENCHMARK["test_pass_review_pg_macro_f1"]
                    if is_p0
                    else (te_pr_m["person_group_level"]["macro_f1"] if is_sel else None)
                ),
                "pc1_test_pass_f1": (
                    STAGE3B_BENCHMARK["pc1_pass_macro_f1"]
                    if is_p0
                    else (te_pass_m["by_dataset_source"]["personal_color_dataset_1"]["macro_f1"] if is_sel else None)
                ),
                "pc2_test_pass_f1": (
                    STAGE3B_BENCHMARK["pc2_pass_macro_f1"]
                    if is_p0
                    else (te_pass_m["by_dataset_source"]["personal_color_dataset_2"]["macro_f1"] if is_sel else None)
                ),
                "pc3_test_pass_f1": (
                    STAGE3B_BENCHMARK["pc3_pass_macro_f1"]
                    if is_p0
                    else (te_pass_m["by_dataset_source"]["personal_color_dataset_3"]["macro_f1"] if is_sel else None)
                ),
                "note": "Stage 3B Benchmark" if is_p0 else ("Selected Final Stage 3E" if is_sel else "Not selected via Val (Test locked)"),
            }
        )
    pd.DataFrame(p_comp_rows).to_csv(STAGE3E_REPORT_DIR / "preprocessing_comparison.csv", index=False)

    # domain_shift_comparison.csv
    ds_rows = []
    for ds_short, ds_key, b3_val in [
        ("PC1", "personal_color_dataset_1", STAGE3B_BENCHMARK["pc1_pass_macro_f1"]),
        ("PC2", "personal_color_dataset_2", STAGE3B_BENCHMARK["pc2_pass_macro_f1"]),
        ("PC3", "personal_color_dataset_3", STAGE3B_BENCHMARK["pc3_pass_macro_f1"]),
    ]:
        e_val = te_pass_m["by_dataset_source"][ds_key]["macro_f1"]
        ds_rows.append(
            {
                "dataset_source": ds_short,
                "test_pass_count": te_pass_m["by_dataset_source"][ds_key]["count"],
                "stage3b_baseline_macro_f1": b3_val,
                "stage3e_selected_macro_f1": e_val,
                "delta": round(e_val - b3_val, 4),
            }
        )
    pd.DataFrame(ds_rows).to_csv(STAGE3E_REPORT_DIR / "domain_shift_comparison.csv", index=False)

    metrics_payload = {
        "selected_stage3e_model": {
            **best_3e,
            "test_pass_only": te_pass_m,
            "test_pass_review": te_pr_m,
        },
        "baseline_p0_reproduction": p0_repro_info,
        "stage3b_benchmark": STAGE3B_BENCHMARK,
        "decision": {"label": decision_label, "reason": decision_reason},
        "all_validation_experiments": all_experiments,
    }
    (STAGE3E_REPORT_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    (STAGE3E_REPORT_DIR / "classification_report.json").write_text(
        json.dumps(
            {
                "selected_experiment_id": best_3e_id,
                "validation_native": best_3e["validation_native"]["sklearn_classification_report"],
                "validation_pass_common": best_3e["validation_pass_common"]["sklearn_classification_report"],
                "test_pass_only": te_pass_m["sklearn_classification_report"],
                "test_pass_review": te_pr_m["sklearn_classification_report"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (STAGE3E_REPORT_DIR / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "selected_experiment_id": best_3e_id,
                "labels": CLASS_ORDER,
                "validation_native": best_3e["validation_native"]["confusion_matrix"],
                "validation_pass_common": best_3e["validation_pass_common"]["confusion_matrix"],
                "test_pass_only": te_pass_m["confusion_matrix"],
                "test_pass_review": te_pr_m["confusion_matrix"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame(
        te_pr_m["confusion_matrix"]["counts"],
        index=[f"Actual_{c}" for c in CLASS_ORDER],
        columns=[f"Pred_{c}" for c in CLASS_ORDER],
    ).to_csv(STAGE3E_REPORT_DIR / "confusion_matrix.csv")

    # Markdown Summary
    pc1_e = te_pass_m["by_dataset_source"]["personal_color_dataset_1"]["macro_f1"]
    pc2_e = te_pass_m["by_dataset_source"]["personal_color_dataset_2"]["macro_f1"]
    pc3_e = te_pass_m["by_dataset_source"]["personal_color_dataset_3"]["macro_f1"]
    delta_pr = te_pr_m["macro_f1"] - STAGE3B_BENCHMARK["test_pass_review_macro_f1"]

    md = [
        "# Stage 3E Training Summary — Personal Color Preprocessing & Robustness Experiment",
        "",
        f"**Architecture:** `MobileNetV3-Small` (identical to Stage 3B)  ",
        f"**Baseline P0 Reproduction:** `Test PASS+REV Macro-F1 = {p0_repro_info['reproduced_test_pr_macro_f1']:.4f}` (Expected `0.6445`, diff `{p0_repro_info['abs_diff_macro_f1']:.6f}` — **PASS**)  ",
        f"**Selected Stage 3E Candidate (via Validation ONLY):** `{best_3e_id}`  ",
        f"**Decision:** **`{decision_label}`** — {decision_reason}",
        "",
        "## Preprocessing Ablation Table (P0–P4)",
        "",
        "| Preprocessing | Val Common `PASS` MF1 | Test `PASS+REV` MF1 | PG MF1 | PC1 (`PASS`) | PC2 (`PASS`) | PC3 (`PASS`) | Note |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in p_comp_rows:
        t_mf1 = f"{r['test_pass_review_macro_f1']:.4f}" if r["test_pass_review_macro_f1"] is not None else "—"
        t_pg = f"{r['test_pg_macro_f1']:.4f}" if r["test_pg_macro_f1"] is not None else "—"
        t_p1 = f"{r['pc1_test_pass_f1']:.4f}" if r["pc1_test_pass_f1"] is not None else "—"
        t_p2 = f"{r['pc2_test_pass_f1']:.4f}" if r["pc2_test_pass_f1"] is not None else "—"
        t_p3 = f"{r['pc3_test_pass_f1']:.4f}" if r["pc3_test_pass_f1"] is not None else "—"
        md.append(
            f"| `{r['preprocessing']}` | {r['val_pass_macro_f1']:.4f} | {t_mf1} | {t_pg} | {t_p1} | {t_p2} | {t_p3} | {r['note']} |"
        )

    md.extend(
        [
            "",
            "## Domain-Shift Comparison (Stage 3B vs Selected Stage 3E on `Test PASS`)",
            "",
            "| Dataset | Count | Stage 3B Baseline | Stage 3E Selected | Delta |",
            "|---|---:|---:|---:|---:|",
            f"| PC1 | {te_pass_m['by_dataset_source']['personal_color_dataset_1']['count']} | 0.2959 | {pc1_e:.4f} | {pc1_e - 0.2959:+.4f} |",
            f"| PC2 | {te_pass_m['by_dataset_source']['personal_color_dataset_2']['count']} | 0.6461 | {pc2_e:.4f} | {pc2_e - 0.6461:+.4f} |",
            f"| PC3 | {te_pass_m['by_dataset_source']['personal_color_dataset_3']['count']} | 0.6765 | {pc3_e:.4f} | {pc3_e - 0.6765:+.4f} |",
            "",
            f"- **Overall Test `PASS+REVIEW` Macro-F1:** `{te_pr_m['macro_f1']:.4f}` vs Stage 3B `0.6445` (`{delta_pr:+.4f}`)",
            f"- **Overall Test `PASS+REVIEW` Person-Group Macro-F1:** `{te_pr_m['person_group_level']['macro_f1']:.4f}` vs Stage 3B `0.6027` (`{te_pr_m['person_group_level']['macro_f1'] - 0.6027:+.4f}`)",
        ]
    )
    (STAGE3E_REPORT_DIR / "training_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== STAGE 3E COMPLETE ===", flush=True)
    print(f"Selected: {best_3e_id}", flush=True)
    print(f"Val PASS MF1: {best_3e['validation_pass_common']['macro_f1']:.4f}", flush=True)
    print(f"Test PASS+REV MF1: {te_pr_m['macro_f1']:.4f} (PG={te_pr_m['person_group_level']['macro_f1']:.4f})", flush=True)
    print(f"PC1={pc1_e:.4f} | PC2={pc2_e:.4f} | PC3={pc3_e:.4f}", flush=True)
    print(f"Decision: {decision_label}", flush=True)
    print(f"Elapsed: {time.time() - t_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
