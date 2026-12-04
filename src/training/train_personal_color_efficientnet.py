"""Stage 3D — Pretrained EfficientNetV2-S Backbone Experiment (`src/training/train_personal_color_efficientnet.py`).

Evaluates whether the pretrained `timm` `tf_efficientnetv2_s` backbone extracted from
`models/pretrained_reference/armocromia_12season_effnetv2s.pth` (with its unverified
12-class head REMOVED and replaced by a fresh BYOU 4-class head) improves over the
official Stage 3B baseline (`MobileNetV3-Small`, Test PASS+REVIEW Macro-F1 = 0.6445).

Hard safety rules:
- Original checkpoint `models/pretrained_reference/armocromia_12season_effnetv2s.pth`
  is strictly READ-ONLY (SHA-256 & byte size verified before AND after execution).
- Raw datasets, Stage 1/2 manifests, Stage 3A models, and Stage 3B models are untouched.
- No Undertone training or synthetic labels.
- Model selection uses Validation Macro-F1 ONLY; test is evaluated ONLY on the final selected model.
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
import timm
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
from torchvision import transforms

if __package__:
    from ..project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath

cv2.setNumThreads(1)

# Keep caches on D: inside .venv/cache (never on C:)
TORCH_CACHE_DIR = PROJECT_ROOT / ".venv" / "cache" / "torch"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)

GLOBAL_SEED = 42
CLASS_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_ORDER)}

PRETRAINED_CKPT_PATH = MODELS_DIR / "pretrained_reference" / "armocromia_12season_effnetv2s.pth"
EXPECTED_CKPT_SHA256 = "05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF"
EXPECTED_CKPT_SIZE = 84271743

TIMM_ARCH_NAME = "tf_efficientnetv2_s"
IMAGE_SIZE = 256  # Native Stage 2 face-crop resolution (matches Stage 3B MobileNetV3-Small)
BATCH_SIZE = 32
GROUP_CAP_MAX_PER_PERSON = 2
PARTIAL_FT_FREEZE_BLOCK5_UNTIL = 11  # Freeze conv_stem, bn1, blocks[0..4], blocks[5][0..10]; train blocks[5][11..14] + conv_head + bn2 + head

FROZEN_EPOCHS = 15
FROZEN_LR = 1e-3
PARTIAL_EPOCHS = 8
PARTIAL_LR = 5e-4
WEIGHT_DECAY = 1e-2

NORM_PRESETS: dict[str, dict[str, Any]] = {
    "P1_imagenet": {
        "label": "ImageNet ([0.485,0.456,0.406] / [0.229,0.224,0.225])",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "P2_half": {
        "label": "Symmetric 0.5 ([0.5,0.5,0.5] / [0.5,0.5,0.5])",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
    },
}

STAGE1_MANIFEST_CSV = MANIFEST_DIR / "personal_color_manifest.csv"
STAGE2_MANIFEST_CSV = MANIFEST_DIR / "personal_color_preprocessing_manifest.csv"
STAGE3B_METRICS_JSON = REPORTS_DIR / "stage3" / "personal_color" / "metrics.json"

STAGE3D_MODEL_DIR = MODELS_DIR / "baseline" / "personal_color" / "stage3d_efficientnetv2s"
STAGE3D_REPORT_DIR = REPORTS_DIR / "stage3" / "personal_color_efficientnet"
STAGE3D_SAMPLES_DIR = STAGE3D_REPORT_DIR / "samples"


def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def verify_original_checkpoint() -> dict[str, Any]:
    if not PRETRAINED_CKPT_PATH.is_file():
        raise FileNotFoundError(f"Missing original checkpoint: {PRETRAINED_CKPT_PATH}")
    size = PRETRAINED_CKPT_PATH.stat().st_size
    h = hashlib.sha256()
    with open(PRETRAINED_CKPT_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    sha256 = h.hexdigest().upper()
    ok = (sha256 == EXPECTED_CKPT_SHA256) and (size == EXPECTED_CKPT_SIZE)
    if not ok:
        raise RuntimeError(
            f"CRITICAL FAILURE: Original checkpoint integrity mismatch! "
            f"size={size} (expected {EXPECTED_CKPT_SIZE}), sha256={sha256}"
        )
    return {
        "path": to_posix_relpath(PRETRAINED_CKPT_PATH),
        "size_bytes": int(size),
        "sha256": sha256,
        "integrity_ok": True,
    }


def load_verified_backbone_weights() -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Safely load checkpoint with weights_only=True, discard 12-class head,
    and verify 100% (780/780) key + shape match with timm `tf_efficientnetv2_s`."""
    raw_sd = torch.load(PRETRAINED_CKPT_PATH, map_location="cpu", weights_only=True)
    if not isinstance(raw_sd, dict):
        raise RuntimeError(f"Expected dict/OrderedDict state_dict, got {type(raw_sd)}")
    dropped_keys = [k for k in raw_sd.keys() if k.startswith("classifier.")]
    bb_sd = {k: v for k, v in raw_sd.items() if not k.startswith("classifier.")}

    probe = timm.create_model(TIMM_ARCH_NAME, pretrained=False, num_classes=0)
    msd = probe.state_dict()
    m_keys, b_keys = set(msd.keys()), set(bb_sd.keys())
    missing = sorted(m_keys - b_keys)
    unexpected = sorted(b_keys - m_keys)
    shape_mismatches = [
        k for k in sorted(m_keys & b_keys) if tuple(msd[k].shape) != tuple(bb_sd[k].shape)
    ]
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            f"Backbone mismatch! missing={len(missing)}, unexpected={len(unexpected)}, shape_mismatches={len(shape_mismatches)}"
        )
    probe.load_state_dict(bb_sd, strict=True)
    verify_info = {
        "timm_arch": TIMM_ARCH_NAME,
        "timm_version": timm.__version__,
        "backbone_keys_matched": len(bb_sd),
        "backbone_keys_total": len(msd),
        "backbone_match_pct": 100.0,
        "missing_keys": 0,
        "unexpected_keys": 0,
        "shape_mismatches": 0,
        "dropped_12class_head_keys": dropped_keys,
    }
    return bb_sd, verify_info


class BYOUEfficientNetV2S(nn.Module):
    """Pretrained timm EfficientNetV2-S backbone + fresh BYOU 4-class linear head."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = timm.create_model(TIMM_ARCH_NAME, pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.backbone.num_features, num_classes),
        )

    def forward_frozen_stem(self, x: torch.Tensor) -> torch.Tensor:
        """Exact forward pass through conv_stem -> bn1 -> blocks[0..4] -> blocks[5][0..10]."""
        x = self.backbone.conv_stem(x)
        x = self.backbone.bn1(x)
        for i in range(5):
            x = self.backbone.blocks[i](x)
        for j in range(PARTIAL_FT_FREEZE_BLOCK5_UNTIL):
            x = self.backbone.blocks[5][j](x)
        return x

    def forward_upper_to_pooled(self, stem_feat: torch.Tensor) -> torch.Tensor:
        """Exact forward pass from blocks[5][11..] -> conv_head -> bn2 -> global_pool."""
        x = stem_feat
        for j in range(PARTIAL_FT_FREEZE_BLOCK5_UNTIL, len(self.backbone.blocks[5])):
            x = self.backbone.blocks[5][j](x)
        x = self.backbone.conv_head(x)
        x = self.backbone.bn2(x)
        x = self.backbone.global_pool(x)
        return x

    def forward_from_stem(self, stem_feat: torch.Tensor) -> torch.Tensor:
        pooled = self.forward_upper_to_pooled(stem_feat)
        return self.head(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(feat)


def build_byou_efficientnet(
    bb_sd: dict[str, torch.Tensor], mode: str, seed: int = GLOBAL_SEED
) -> tuple[BYOUEfficientNetV2S, dict[str, int]]:
    set_all_seeds(seed)
    model = BYOUEfficientNetV2S(num_classes=len(CLASS_ORDER), dropout=0.2)
    model.backbone.load_state_dict(bb_sd, strict=True)

    # Freeze all backbone params first
    for p in model.backbone.parameters():
        p.requires_grad = False

    if mode == "partial_finetune":
        for j in range(PARTIAL_FT_FREEZE_BLOCK5_UNTIL, len(model.backbone.blocks[5])):
            for p in model.backbone.blocks[5][j].parameters():
                p.requires_grad = True
        for p in model.backbone.conv_head.parameters():
            p.requires_grad = True
        for p in model.backbone.bn2.parameters():
            p.requires_grad = True
    elif mode != "frozen_backbone":
        raise ValueError(f"Unknown training mode: {mode}")

    for p in model.head.parameters():
        p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"total_params": int(total_params), "trainable_params": int(trainable_params)}


def load_and_verify_manifests() -> tuple[pd.DataFrame, dict[str, Any]]:
    s1 = pd.read_csv(STAGE1_MANIFEST_CSV)
    s2 = pd.read_csv(STAGE2_MANIFEST_CSV)
    if not (len(s1) == len(s2) == 7914):
        raise RuntimeError(f"Unexpected manifest lengths: s1={len(s1)}, s2={len(s2)}")
    for col in ("image_path", "person_group", "source_group", "split"):
        if not (s1[col] == s2[col]).all():
            raise RuntimeError(f"Stage 1/2 mismatch in column {col}")

    df = s2.copy()
    df["sha256"] = s1["sha256"]
    df["processed_path"] = df["processed_path"].fillna("").astype(str)

    act = df[df["split"].isin(["train", "validation", "test"])].copy()
    for col in ("person_group", "source_group", "sha256"):
        tr = set(act.loc[act["split"] == "train", col])
        va = set(act.loc[act["split"] == "validation", col])
        te = set(act.loc[act["split"] == "test", col])
        if (tr & va) or (tr & te) or (va & te):
            raise RuntimeError(f"DATA LEAKAGE detected in {col}!")

    pc3 = act[act["dataset_source"] == "personal_color_dataset_3"]
    if int((pc3.groupby("source_group")["split"].nunique() > 1).sum()) > 0:
        raise RuntimeError("PC3 9x source_group split across splits!")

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


def prepare_train_control(
    train_df: pd.DataFrame, strategy: str, seed: int = GLOBAL_SEED
) -> tuple[pd.DataFrame, np.ndarray]:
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


class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf: Any) -> None:
        self.paths = [str(PROJECT_ROOT / p) for p in df["processed_path"].tolist()]
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


def build_eval_transform(norm_key: str) -> Any:
    preset = NORM_PRESETS[norm_key]
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=preset["mean"], std=preset["std"]),
        ]
    )


def precompute_stem_and_pooled(
    bb_sd: dict[str, torch.Tensor], usable_df: pd.DataFrame, norm_key: str
) -> dict[str, torch.Tensor]:
    """Compute exact frozen-stem maps (after blocks[5][10], shape [N, 256, 8, 8]) AND
    exact pooled backbone features (shape [N, 1280]) once for orig & hflip under `norm_key`."""
    t0 = time.time()
    model, _ = build_byou_efficientnet(bb_sd, mode="frozen_backbone", seed=GLOBAL_SEED)
    model.eval()
    tf = build_eval_transform(norm_key)
    loader = DataLoader(CropDataset(usable_df, tf), batch_size=64, shuffle=False, num_workers=0)

    stem_orig, stem_flip = [], []
    pool_orig, pool_flip = [], []
    with torch.no_grad():
        for xb in loader:
            so = model.forward_frozen_stem(xb)
            po = model.forward_upper_to_pooled(so)
            stem_orig.append(so)
            pool_orig.append(po)

            xf = torch.flip(xb, dims=[3])
            sf = model.forward_frozen_stem(xf)
            pf = model.forward_upper_to_pooled(sf)
            stem_flip.append(sf)
            pool_flip.append(pf)

    out = {
        "stem_orig": torch.cat(stem_orig, dim=0),
        "stem_flip": torch.cat(stem_flip, dim=0),
        "pool_orig": torch.cat(pool_orig, dim=0),
        "pool_flip": torch.cat(pool_flip, dim=0),
    }
    print(
        f"[Stage 3D] Precomputed {norm_key} stem {list(out['stem_orig'].shape)} & pooled {list(out['pool_orig'].shape)} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return out


def predict_from_cache(
    model: BYOUEfficientNetV2S, feats: torch.Tensor, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(feats), 128):
            xb = feats[i : i + 128]
            logits = model.head(xb) if mode == "frozen_backbone" else model.forward_from_stem(xb)
            probs_list.append(torch.softmax(logits, dim=1).numpy())
    prob_mat = np.vstack(probs_list)
    preds = np.array([IDX_TO_CLASS[int(i)] for i in np.argmax(prob_mat, axis=1)])
    return preds, prob_mat


def predict_end_to_end(
    model: BYOUEfficientNetV2S, df: pd.DataFrame, norm_key: str
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    tf = build_eval_transform(norm_key)
    loader = DataLoader(CropDataset(df, tf), batch_size=64, shuffle=False, num_workers=0)
    probs_list = []
    with torch.no_grad():
        for xb in loader:
            logits = model(xb)
            probs_list.append(torch.softmax(logits, dim=1).numpy())
    prob_mat = np.vstack(probs_list)
    preds = np.array([IDX_TO_CLASS[int(i)] for i in np.argmax(prob_mat, axis=1)])
    return preds, prob_mat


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


def train_single_experiment(
    bb_sd: dict[str, torch.Tensor],
    train_df: pd.DataFrame,
    val_native_df: pd.DataFrame,
    val_pass_df: pd.DataFrame,
    strategy: str,
    mode: str,
    cache: dict[str, torch.Tensor],
    seed: int = GLOBAL_SEED,
) -> tuple[BYOUEfficientNetV2S, dict[str, Any]]:
    set_all_seeds(seed)
    eff_tr_df, sample_w = prepare_train_control(train_df, strategy=strategy, seed=seed)
    model, param_counts = build_byou_efficientnet(bb_sd, mode=mode, seed=seed)

    epochs = FROZEN_EPOCHS if mode == "frozen_backbone" else PARTIAL_EPOCHS
    lr = FROZEN_LR if mode == "frozen_backbone" else PARTIAL_LR

    tr_idx = eff_tr_df["_cache_idx"].to_numpy(dtype=int)
    val_nat_idx = val_native_df["_cache_idx"].to_numpy(dtype=int)
    val_pass_idx = val_pass_df["_cache_idx"].to_numpy(dtype=int)

    if mode == "frozen_backbone":
        tr_orig, tr_flip = cache["pool_orig"][tr_idx], cache["pool_flip"][tr_idx]
        va_nat_f, va_pass_f = cache["pool_orig"][val_nat_idx], cache["pool_orig"][val_pass_idx]
    else:
        tr_orig, tr_flip = cache["stem_orig"][tr_idx], cache["stem_flip"][tr_idx]
        va_nat_f, va_pass_f = cache["stem_orig"][val_nat_idx], cache["stem_orig"][val_pass_idx]

    y_tr_t = torch.tensor([CLASS_TO_IDX[str(c)] for c in eff_tr_df["class"].tolist()], dtype=torch.long)
    w_tr_t = torch.tensor(sample_w, dtype=torch.float32)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history = []

    y_val_nat_true = val_native_df["class"].to_numpy()
    n_tr = len(eff_tr_df)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.eval()
        model.head.train()
        if mode == "partial_finetune":
            for j in range(PARTIAL_FT_FREEZE_BLOCK5_UNTIL, len(model.backbone.blocks[5])):
                model.backbone.blocks[5][j].train()
            model.backbone.conv_head.train()
            model.backbone.bn2.train()

        perm = rng.permutation(n_tr)
        flip_flags = rng.random(n_tr) < 0.5

        tot_loss, tot_w = 0.0, 0.0
        for b_start in range(0, n_tr, BATCH_SIZE):
            b_idx = perm[b_start : b_start + BATCH_SIZE]
            b_flip = flip_flags[b_start : b_start + BATCH_SIZE]
            if mode == "frozen_backbone":
                mask_t = torch.tensor(b_flip, dtype=torch.bool).view(-1, 1)
                xb = torch.where(mask_t, tr_flip[b_idx], tr_orig[b_idx])
                logits = model.head(xb)
            else:
                mask_t = torch.tensor(b_flip, dtype=torch.bool).view(-1, 1, 1, 1)
                xb = torch.where(mask_t, tr_flip[b_idx], tr_orig[b_idx])
                logits = model.forward_from_stem(xb)

            yb = y_tr_t[b_idx]
            wb = w_tr_t[b_idx]
            optimizer.zero_grad()
            per_loss = criterion(logits, yb)
            loss = (per_loss * wb).sum() / torch.clamp(wb.sum(), min=1e-6)
            loss.backward()
            optimizer.step()
            tot_loss += float((per_loss.detach() * wb).sum().item())
            tot_w += float(wb.sum().item())
        scheduler.step()

        va_pred, _ = predict_from_cache(model, va_nat_f, mode=mode)
        va_mf1 = float(f1_score(y_val_nat_true, va_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
        va_acc = float(accuracy_score(y_val_nat_true, va_pred))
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
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep

    model.load_state_dict(best_state)
    val_nat_pred, val_nat_prob = predict_from_cache(model, va_nat_f, mode=mode)
    val_pass_pred, val_pass_prob = predict_from_cache(model, va_pass_f, mode=mode)

    val_nat_m = compute_metrics(
        val_native_df["class"].to_numpy(),
        val_nat_pred,
        val_native_df["person_group"].to_numpy(),
        val_native_df["dataset_source"].to_numpy(),
        val_nat_prob,
    )
    val_pass_m = compute_metrics(
        val_pass_df["class"].to_numpy(),
        val_pass_pred,
        val_pass_df["person_group"].to_numpy(),
        val_pass_df["dataset_source"].to_numpy(),
        val_pass_prob,
    )

    meta = {
        "mode": mode,
        "strategy": strategy,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": BATCH_SIZE,
        "learning_rate": lr,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "scheduler": f"CosineAnnealingLR(T_max={epochs})",
        "augmentation": "RandomHorizontalFlip(p=0.5) ONLY (no ColorJitter)",
        "freeze_stage": (
            "ALL backbone frozen (conv_stem..bn2)"
            if mode == "frozen_backbone"
            else f"Frozen: conv_stem, bn1, blocks[0..4], blocks[5][0..{PARTIAL_FT_FREEZE_BLOCK5_UNTIL - 1}]; Trainable: blocks[5][{PARTIAL_FT_FREEZE_BLOCK5_UNTIL}..14], conv_head, bn2, head"
        ),
        "total_params": param_counts["total_params"],
        "trainable_params": param_counts["trainable_params"],
        "effective_train_rows": int(len(eff_tr_df)),
        "effective_train_person_groups": int(eff_tr_df["person_group"].nunique()),
        "train_seconds": round(time.time() - t0, 2),
        "epoch_history": history,
        "validation_native": val_nat_m,
        "validation_pass_common": val_pass_m,
    }
    return model, meta


def _make_board(rows_info: list[dict[str, Any]], title: str, out_path: Path, cols: int = 4) -> str:
    tile_w, tile_h = 220, 265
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
                im_r = ImageOps.fit(im.convert("RGB"), (tile_w - 16, 185))
                canvas.paste(im_r, (x0 + 8, y0 + 6))
        except Exception:
            pass
        ok = item["actual"] == item["pred"]
        color = (20, 120, 50) if ok else (185, 30, 30)
        draw.text((x0 + 8, y0 + 196), f"Act: {item['actual']} | Pred: {item['pred']}", fill=color)
        draw.text((x0 + 8, y0 + 214), f"Conf: {item['conf']:.2f} | {item['ds_short']}", fill=(40, 40, 40))
        draw.text((x0 + 8, y0 + 232), f"PG: {item['pg']}", fill=(90, 90, 90))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return to_posix_relpath(out_path)


def generate_visual_boards(eval_df: pd.DataFrame, preds: np.ndarray, probs: np.ndarray) -> list[str]:
    vis = eval_df.copy().reset_index(drop=True)
    vis["pred"] = preds
    vis["conf"] = np.max(probs, axis=1)
    vis["ds_short"] = vis["dataset_source"].map(
        {
            "personal_color_dataset_1": "PC1",
            "personal_color_dataset_2": "PC2",
            "personal_color_dataset_3": "PC3",
        }
    )

    def _to_items(sub: pd.DataFrame, limit: int = 8) -> list[dict[str, Any]]:
        out = []
        for _, row in sub.head(limit).iterrows():
            out.append(
                {
                    "processed_path": str(row["processed_path"]),
                    "actual": str(row["class"]),
                    "pred": str(row["pred"]),
                    "conf": float(row["conf"]),
                    "ds_short": str(row["ds_short"]),
                    "pg": str(row["person_group"]),
                }
            )
        return out

    paths = []
    season_files = [
        ("Spring", "01_efficientnet_spring_samples.jpg"),
        ("Summer", "02_efficientnet_summer_samples.jpg"),
        ("Autumn", "03_efficientnet_autumn_samples.jpg"),
        ("Winter", "04_efficientnet_winter_samples.jpg"),
    ]
    for s, fname in season_files:
        sub = vis[vis["class"] == s].sort_values(["conf", "image_path"], ascending=[False, True])
        paths.append(
            _make_board(_to_items(sub, 8), f"Stage 3D EfficientNetV2-S — Actual {s} Samples (Test)", STAGE3D_SAMPLES_DIR / fname)
        )

    mis = vis[vis["class"] != vis["pred"]].sort_values(["conf", "image_path"], ascending=[False, True])
    paths.append(
        _make_board(_to_items(mis, 8), "Stage 3D EfficientNetV2-S — Misclassified Samples (Highest Conf)", STAGE3D_SAMPLES_DIR / "05_misclassified_samples.jpg")
    )

    for ds_full, ds_short, fname in [
        ("personal_color_dataset_1", "PC1", "06_pc1_samples.jpg"),
        ("personal_color_dataset_2", "PC2", "07_pc2_samples.jpg"),
        ("personal_color_dataset_3", "PC3", "08_pc3_samples.jpg"),
    ]:
        sub = vis[vis["dataset_source"] == ds_full].sort_values("image_path")
        paths.append(
            _make_board(_to_items(sub, 8), f"Stage 3D EfficientNetV2-S — {ds_short} Test Samples", STAGE3D_SAMPLES_DIR / fname)
        )
    return paths


def decide_outcome(
    eff_test_pr: dict[str, Any],
    eff_test_pass: dict[str, Any],
    base_test_pr_mf1: float = 0.6445,
) -> tuple[str, str]:
    eff_mf1 = eff_test_pr["macro_f1"]
    eff_pg = eff_test_pr["person_group_level"]["macro_f1"]
    eff_pc1 = eff_test_pass["by_dataset_source"].get("personal_color_dataset_1", {}).get("macro_f1", 0.0)
    delta = eff_mf1 - base_test_pr_mf1

    if eff_mf1 > base_test_pr_mf1 + 0.015 and eff_pg > 0.6027 and eff_pc1 >= 0.25:
        return (
            "PROMISING — BETTER THAN BASELINE",
            f"EfficientNetV2-S beats MobileNetV3-Small on Test PASS+REVIEW Macro-F1 ({eff_mf1:.4f} vs {base_test_pr_mf1:.4f}, +{delta:.4f}) "
            f"and Person-Group Macro-F1 ({eff_pg:.4f} vs 0.6027) without PC1 collapse (PC1={eff_pc1:.4f}).",
        )
    if abs(delta) <= 0.015:
        return (
            "COMPARABLE",
            f"EfficientNetV2-S Test PASS+REVIEW Macro-F1 ({eff_mf1:.4f}) is within ±0.015 of MobileNetV3-Small ({base_test_pr_mf1:.4f}, delta={delta:+.4f}), "
            f"without decisive multi-domain improvement to justify ~13x larger backbone cost.",
        )
    return (
        "NOT BETTER THAN BASELINE",
        f"EfficientNetV2-S Test PASS+REVIEW Macro-F1 ({eff_mf1:.4f}) does not outperform Stage 3B MobileNetV3-Small ({base_test_pr_mf1:.4f}, delta={delta:+.4f}).",
    )


def main() -> None:
    t_total = time.time()
    set_all_seeds(GLOBAL_SEED)

    ckpt_before = verify_original_checkpoint()
    bb_sd, bb_verify = load_verified_backbone_weights()
    usable_df, data_audit = load_and_verify_manifests()

    val_pass_df = usable_df[(usable_df["split"] == "validation") & (usable_df["quality_status"] == "PASS")].reset_index(drop=True)
    val_pr_df = usable_df[usable_df["split"] == "validation"].reset_index(drop=True)
    test_pass_df = usable_df[(usable_df["split"] == "test") & (usable_df["quality_status"] == "PASS")].reset_index(drop=True)
    test_pr_df = usable_df[usable_df["split"] == "test"].reset_index(drop=True)

    regimes = {
        "exp_a_pass_only": (
            usable_df[(usable_df["split"] == "train") & (usable_df["quality_status"] == "PASS")].reset_index(drop=True),
            val_pass_df,
        ),
        "exp_b_pass_review": (
            usable_df[usable_df["split"] == "train"].reset_index(drop=True),
            val_pr_df,
        ),
    }
    strategies = ["group_aware_class_weighted", "group_capped_sampling_cw"]
    modes = ["frozen_backbone", "partial_finetune"]

    all_experiments: list[dict[str, Any]] = []
    best_exp: dict[str, Any] | None = None
    best_model_state: dict[str, torch.Tensor] | None = None
    best_score_tuple = (-1.0, -1.0, -1.0)

    for norm_key in ["P1_imagenet", "P2_half"]:
        cache = precompute_stem_and_pooled(bb_sd, usable_df, norm_key=norm_key)
        for reg_name, (tr_df, va_nat_df) in regimes.items():
            for strat in strategies:
                for mode in modes:
                    exp_id = f"{reg_name}__{norm_key}__{strat}__{mode}"
                    model, meta = train_single_experiment(
                        bb_sd=bb_sd,
                        train_df=tr_df,
                        val_native_df=va_nat_df,
                        val_pass_df=val_pass_df,
                        strategy=strat,
                        mode=mode,
                        cache=cache,
                        seed=GLOBAL_SEED,
                    )
                    rec = {
                        "experiment_id": exp_id,
                        "regime": reg_name,
                        "normalization": norm_key,
                        "normalization_detail": NORM_PRESETS[norm_key],
                        **meta,
                    }
                    all_experiments.append(rec)
                    val_pass_f1 = rec["validation_pass_common"]["macro_f1"]
                    val_nat_f1 = rec["validation_native"]["macro_f1"]
                    val_pg_f1 = rec["validation_native"]["person_group_level"]["macro_f1"]
                    print(
                        f"  [{exp_id}] best_ep={rec['best_epoch']}/{rec['epochs']} "
                        f"val_pass_mf1={val_pass_f1:.4f} val_nat_mf1={val_nat_f1:.4f} "
                        f"val_pg_mf1={val_pg_f1:.4f} ({rec['train_seconds']:.1f}s)",
                        flush=True,
                    )
                    score_tuple = (val_pass_f1, val_nat_f1, val_pg_f1)
                    if score_tuple > best_score_tuple:
                        best_score_tuple = score_tuple
                        best_exp = rec
                        best_model_state = copy.deepcopy(model.state_dict())
        del cache
        gc.collect()

    assert best_exp is not None and best_model_state is not None

    # Reconstruct best model end-to-end and run ONE final test evaluation
    best_model, _ = build_byou_efficientnet(bb_sd, mode=best_exp["mode"], seed=GLOBAL_SEED)
    best_model.load_state_dict(best_model_state, strict=True)
    best_norm = best_exp["normalization"]

    test_pass_pred, test_pass_prob = predict_end_to_end(best_model, test_pass_df, norm_key=best_norm)
    test_pr_pred, test_pr_prob = predict_end_to_end(best_model, test_pr_df, norm_key=best_norm)

    test_pass_m = compute_metrics(
        test_pass_df["class"].to_numpy(),
        test_pass_pred,
        test_pass_df["person_group"].to_numpy(),
        test_pass_df["dataset_source"].to_numpy(),
        test_pass_prob,
    )
    test_pr_m = compute_metrics(
        test_pr_df["class"].to_numpy(),
        test_pr_pred,
        test_pr_df["person_group"].to_numpy(),
        test_pr_df["dataset_source"].to_numpy(),
        test_pr_prob,
    )

    # Save Stage 3D model artifacts
    STAGE3D_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_pth = STAGE3D_MODEL_DIR / "best_model.pth"
    torch.save(
        {
            "artifact_type": "stage3d_personal_color_efficientnetv2s",
            "experiment_id": best_exp["experiment_id"],
            "timm_arch": TIMM_ARCH_NAME,
            "timm_version": timm.__version__,
            "classes": CLASS_ORDER,
            "image_size": IMAGE_SIZE,
            "normalization_key": best_norm,
            "normalization": NORM_PRESETS[best_norm],
            "regime": best_exp["regime"],
            "strategy": best_exp["strategy"],
            "mode": best_exp["mode"],
            "seed": GLOBAL_SEED,
            "best_epoch": best_exp["best_epoch"],
            "state_dict": best_model_state,
            "validation_pass_macro_f1": best_exp["validation_pass_common"]["macro_f1"],
            "test_pass_macro_f1": test_pass_m["macro_f1"],
            "test_pass_review_macro_f1": test_pr_m["macro_f1"],
        },
        best_pth,
    )

    model_cfg = {
        "architecture": TIMM_ARCH_NAME,
        "timm_version": timm.__version__,
        "backbone_source": to_posix_relpath(PRETRAINED_CKPT_PATH),
        "backbone_sha256": EXPECTED_CKPT_SHA256,
        "original_12class_head_removed": True,
        "fresh_head": "Dropout(0.2) -> Linear(1280, 4)",
        "classes": CLASS_ORDER,
        "image_size": IMAGE_SIZE,
        "normalization_key": best_norm,
        "normalization": NORM_PRESETS[best_norm],
        "total_params": best_exp["total_params"],
        "trainable_params": best_exp["trainable_params"],
    }
    (STAGE3D_MODEL_DIR / "model_config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    # Visual validation boards
    sample_paths = generate_visual_boards(test_pr_df, test_pr_pred, test_pr_prob)

    # Load Stage 3B baseline metrics for direct comparison
    s3b_m = json.loads(STAGE3B_METRICS_JSON.read_text(encoding="utf-8"))["selected_overall_baseline"]
    decision_label, decision_reason = decide_outcome(test_pr_m, test_pass_m, s3b_m["test_pass_review"]["macro_f1"])

    # Verify original checkpoint SHA-256 AFTER all experiments
    ckpt_after = verify_original_checkpoint()

    # Save reports
    STAGE3D_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    training_cfg = {
        "stage": "Stage 3D — Pretrained EfficientNetV2-S Backbone Experiment",
        "seed": GLOBAL_SEED,
        "deterministic": True,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cpu_count": os.cpu_count(),
        },
        "checkpoint_integrity_before": ckpt_before,
        "checkpoint_integrity_after": ckpt_after,
        "backbone_verification": bb_verify,
        "data_audit": data_audit,
        "selected_experiment_id": best_exp["experiment_id"],
        "selected_config": {
            "regime": best_exp["regime"],
            "normalization": best_norm,
            "strategy": best_exp["strategy"],
            "mode": best_exp["mode"],
            "epochs": best_exp["epochs"],
            "best_epoch": best_exp["best_epoch"],
            "batch_size": best_exp["batch_size"],
            "learning_rate": best_exp["learning_rate"],
            "weight_decay": best_exp["weight_decay"],
            "freeze_stage": best_exp["freeze_stage"],
        },
        "visual_boards": sample_paths,
        "total_elapsed_seconds": round(time.time() - t_total, 2),
    }
    (STAGE3D_MODEL_DIR / "training_config.json").write_text(json.dumps(training_cfg, indent=2), encoding="utf-8")

    # experiment_results.csv
    exp_rows = []
    for e in all_experiments:
        exp_rows.append(
            {
                "experiment_id": e["experiment_id"],
                "regime": e["regime"],
                "normalization": e["normalization"],
                "strategy": e["strategy"],
                "mode": e["mode"],
                "best_epoch": e["best_epoch"],
                "epochs": e["epochs"],
                "effective_train_rows": e["effective_train_rows"],
                "val_native_acc": e["validation_native"]["accuracy"],
                "val_native_bal_acc": e["validation_native"]["balanced_accuracy"],
                "val_native_macro_f1": e["validation_native"]["macro_f1"],
                "val_native_pg_macro_f1": e["validation_native"]["person_group_level"]["macro_f1"],
                "val_pass_common_macro_f1": e["validation_pass_common"]["macro_f1"],
                "train_seconds": e["train_seconds"],
            }
        )
    pd.DataFrame(exp_rows).sort_values("val_pass_common_macro_f1", ascending=False).to_csv(
        STAGE3D_REPORT_DIR / "experiment_results.csv", index=False
    )

    metrics_payload = {
        "selected_model": {
            **best_exp,
            "test_pass_only": test_pass_m,
            "test_pass_review": test_pr_m,
        },
        "stage3b_baseline_reference": {
            "experiment_id": s3b_m["experiment_id"],
            "validation_pass_macro_f1": s3b_m["validation_pass_common"]["macro_f1"],
            "test_pass_only": s3b_m["test_pass_only"],
            "test_pass_review": s3b_m["test_pass_review"],
        },
        "decision": {"label": decision_label, "reason": decision_reason},
        "all_validation_experiments": all_experiments,
    }
    (STAGE3D_REPORT_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    clf_rep = {
        "selected_experiment_id": best_exp["experiment_id"],
        "validation_native": best_exp["validation_native"]["sklearn_classification_report"],
        "validation_pass_common": best_exp["validation_pass_common"]["sklearn_classification_report"],
        "test_pass_only": test_pass_m["sklearn_classification_report"],
        "test_pass_review": test_pr_m["sklearn_classification_report"],
    }
    (STAGE3D_REPORT_DIR / "classification_report.json").write_text(json.dumps(clf_rep, indent=2), encoding="utf-8")

    cm_payload = {
        "selected_experiment_id": best_exp["experiment_id"],
        "labels": CLASS_ORDER,
        "validation_native": best_exp["validation_native"]["confusion_matrix"],
        "validation_pass_common": best_exp["validation_pass_common"]["confusion_matrix"],
        "test_pass_only": test_pass_m["confusion_matrix"],
        "test_pass_review": test_pr_m["confusion_matrix"],
    }
    (STAGE3D_REPORT_DIR / "confusion_matrix.json").write_text(json.dumps(cm_payload, indent=2), encoding="utf-8")

    cm_df = pd.DataFrame(
        test_pr_m["confusion_matrix"]["counts"],
        index=[f"Actual_{c}" for c in CLASS_ORDER],
        columns=[f"Pred_{c}" for c in CLASS_ORDER],
    )
    cm_df.to_csv(STAGE3D_REPORT_DIR / "confusion_matrix.csv")

    # Markdown Summary Report
    b_val = s3b_m["validation_pass_common"]["macro_f1"]
    b_tp = s3b_m["test_pass_review"]
    b_tpass = s3b_m["test_pass_only"]
    e_val = best_exp["validation_pass_common"]["macro_f1"]
    e_tp = test_pr_m
    e_tpass = test_pass_m

    md_lines = [
        "# Stage 3D Training Summary — Pretrained EfficientNetV2-S vs MobileNetV3-Small Baseline",
        "",
        f"**Selected Stage 3D Configuration:** `{best_exp['experiment_id']}`  ",
        f"**Architecture:** `timm` `{TIMM_ARCH_NAME}` (`timm {timm.__version__}`, `780/780` backbone keys matched, 12-class head removed, fresh `Dropout(0.2) -> Linear(1280, 4)` head)  ",
        f"**Original Checkpoint SHA-256:** `{EXPECTED_CKPT_SHA256}` (**UNCHANGED**, `{EXPECTED_CKPT_SIZE:,}` bytes)  ",
        f"**Final Decision:** **`{decision_label}`** — {decision_reason}",
        "",
        "## Direct Comparison: Stage 3B MobileNetV3-Small vs Stage 3D EfficientNetV2-S",
        "",
        "| Metric | Stage 3B MobileNetV3-Small | Stage 3D EfficientNetV2-S | Delta |",
        "|---|---:|---:|---:|",
        f"| Val Common `PASS` Macro-F1 | {b_val:.4f} | {e_val:.4f} | {e_val - b_val:+.4f} |",
        f"| Test `PASS` Macro-F1 | {b_tpass['macro_f1']:.4f} | {e_tpass['macro_f1']:.4f} | {e_tpass['macro_f1'] - b_tpass['macro_f1']:+.4f} |",
        f"| Test `PASS+REV` Macro-F1 | {b_tp['macro_f1']:.4f} | {e_tp['macro_f1']:.4f} | {e_tp['macro_f1'] - b_tp['macro_f1']:+.4f} |",
        f"| Test `PASS+REV` Balanced Acc | {b_tp['balanced_accuracy']:.4f} | {e_tp['balanced_accuracy']:.4f} | {e_tp['balanced_accuracy'] - b_tp['balanced_accuracy']:+.4f} |",
        f"| Test `PASS+REV` Person-Group Macro-F1 | {b_tp['person_group_level']['macro_f1']:.4f} | {e_tp['person_group_level']['macro_f1']:.4f} | {e_tp['person_group_level']['macro_f1'] - b_tp['person_group_level']['macro_f1']:+.4f} |",
        f"| Spring F1 (`PASS+REV`) | {b_tp['per_class']['Spring']['f1']:.4f} | {e_tp['per_class']['Spring']['f1']:.4f} | {e_tp['per_class']['Spring']['f1'] - b_tp['per_class']['Spring']['f1']:+.4f} |",
        f"| Summer F1 (`PASS+REV`) | {b_tp['per_class']['Summer']['f1']:.4f} | {e_tp['per_class']['Summer']['f1']:.4f} | {e_tp['per_class']['Summer']['f1'] - b_tp['per_class']['Summer']['f1']:+.4f} |",
        f"| Autumn F1 (`PASS+REV`) | {b_tp['per_class']['Autumn']['f1']:.4f} | {e_tp['per_class']['Autumn']['f1']:.4f} | {e_tp['per_class']['Autumn']['f1'] - b_tp['per_class']['Autumn']['f1']:+.4f} |",
        f"| Winter F1 (`PASS+REV`) | {b_tp['per_class']['Winter']['f1']:.4f} | {e_tp['per_class']['Winter']['f1']:.4f} | {e_tp['per_class']['Winter']['f1'] - b_tp['per_class']['Winter']['f1']:+.4f} |",
        f"| PC1 Macro-F1 (`Test PASS`) | {b_tpass['by_dataset_source']['personal_color_dataset_1']['macro_f1']:.4f} | {e_tpass['by_dataset_source']['personal_color_dataset_1']['macro_f1']:.4f} | {e_tpass['by_dataset_source']['personal_color_dataset_1']['macro_f1'] - b_tpass['by_dataset_source']['personal_color_dataset_1']['macro_f1']:+.4f} |",
        f"| PC2 Macro-F1 (`Test PASS`) | {b_tpass['by_dataset_source']['personal_color_dataset_2']['macro_f1']:.4f} | {e_tpass['by_dataset_source']['personal_color_dataset_2']['macro_f1']:.4f} | {e_tpass['by_dataset_source']['personal_color_dataset_2']['macro_f1'] - b_tpass['by_dataset_source']['personal_color_dataset_2']['macro_f1']:+.4f} |",
        f"| PC3 Macro-F1 (`Test PASS`) | {b_tpass['by_dataset_source']['personal_color_dataset_3']['macro_f1']:.4f} | {e_tpass['by_dataset_source']['personal_color_dataset_3']['macro_f1']:.4f} | {e_tpass['by_dataset_source']['personal_color_dataset_3']['macro_f1'] - b_tpass['by_dataset_source']['personal_color_dataset_3']['macro_f1']:+.4f} |",
        "",
        "## All 16 Validation Experiments (Sorted by Common `PASS` Validation Macro-F1)",
        "",
        "| Experiment ID | Best Ep | Val Native MF1 | Val Native PG MF1 | Val Common `PASS` MF1 | Time (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in sorted(all_experiments, key=lambda x: x["validation_pass_common"]["macro_f1"], reverse=True):
        md_lines.append(
            f"| `{e['experiment_id']}` | {e['best_epoch']}/{e['epochs']} | "
            f"{e['validation_native']['macro_f1']:.4f} | "
            f"{e['validation_native']['person_group_level']['macro_f1']:.4f} | "
            f"**{e['validation_pass_common']['macro_f1']:.4f}** | {e['train_seconds']:.1f} |"
        )
    (STAGE3D_REPORT_DIR / "training_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== STAGE 3D COMPLETE ===", flush=True)
    print(f"Selected: {best_exp['experiment_id']}", flush=True)
    print(f"Val PASS Macro-F1: {e_val:.4f}", flush=True)
    print(f"Test PASS Macro-F1: {e_tpass['macro_f1']:.4f}", flush=True)
    print(f"Test PASS+REV Macro-F1: {e_tp['macro_f1']:.4f} (PG={e_tp['person_group_level']['macro_f1']:.4f})", flush=True)
    print(f"Decision: {decision_label}", flush=True)
    print(f"Elapsed: {time.time() - t_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
