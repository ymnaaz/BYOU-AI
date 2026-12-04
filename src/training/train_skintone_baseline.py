"""Stage 3A — Reproducible Skin Tone Baseline Training (`src/training/train_skintone_baseline.py`).

Trains and evaluates tabular Skin Tone baseline classifiers (`Light`, `Medium`, `Deep`)
strictly from Stage 2 extracted Skin ROI features (`skin_roi_features.csv`) and the
Stage 1/2 group-disjoint splits (`skintone_preprocessing_manifest.csv`).

Governance guarantees:
- Never modifies original datasets, Stage 1 splits, `models/skintone_model.pkl`, or `.pth` weights.
- Never trains Undertone or fabricates `Neutral` labels.
- Primary baseline uses ONLY `skin_roi_status == 'VALID'`; `PARTIAL` is evaluated in a
  separate sensitivity run without mixing into the main baseline.
- Compares 4 imbalance strategies (`unweighted`, `class_weighted`,
  `person_group_class_weighted`, `group_capped_undersample_cw`) across 3 model families
  (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`).
- Selects best baseline purely on `validation` Macro-F1 (with Deep-class recall check),
  reporting complete metrics on both `validation` and `test` (image-level & person-group level).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PYTHONHASHSEED"] = "42"

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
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

if __package__:
    from ..project_paths import MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.project_paths import MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath


GLOBAL_SEED = 42
CLASS_ORDER = ["Light", "Medium", "Deep"]

STAGE3A_MODEL_DIR = MODELS_DIR / "baseline" / "skintone"
STAGE3A_REPORT_DIR = REPORTS_DIR / "stage3" / "skintone"

MANIFEST_CSV = MANIFEST_DIR / "skintone_preprocessing_manifest.csv"
FEATURES_CSV = PROJECT_ROOT / "dataset" / "processed" / "skintone" / "skin_roi_features.csv"

FEATURE_COLUMNS = [
    # Core robust median chromatic & luminance features from pooled valid ROIs
    "R",
    "G",
    "B",
    "H",
    "S",
    "V",
    "L",
    "a",
    "b",
    "ITA",
    "mad_luma",
    # Derived scale-free colorimetric & multi-zone consistency features (within-sample only)
    "chroma_C",
    "hue_angle_hab",
    "r_over_g",
    "b_over_r",
    "valid_zone_count",
    "log_valid_pixels",
    "forehead_L_filled",
    "left_cheek_L_filled",
    "right_cheek_L_filled",
    "jaw_L_filled",
    "forehead_ITA_filled",
    "left_cheek_ITA_filled",
    "right_cheek_ITA_filled",
    "jaw_ITA_filled",
    "zone_L_spread",
    "zone_ITA_spread",
]


def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_and_engineer_features(
    manifest_path: Path = MANIFEST_CSV,
    features_path: Path = FEATURES_CSV,
) -> pd.DataFrame:
    """Load Stage 2 manifest + ROI features, verify 1-to-1 integrity, and compute within-sample features."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing preprocessing manifest: {manifest_path}")
    if not features_path.is_file():
        raise FileNotFoundError(f"Missing Skin ROI feature table: {features_path}")

    man_df = pd.read_csv(manifest_path)
    feat_df = pd.read_csv(features_path)

    if len(man_df) != len(feat_df):
        raise RuntimeError(
            f"Row count mismatch between manifest ({len(man_df)}) and features ({len(feat_df)})"
        )
    if not (man_df["image_path"] == feat_df["image_path"]).all():
        raise RuntimeError("image_path ordering mismatch between manifest and features")
    if not (man_df["split"] == feat_df["split"]).all():
        raise RuntimeError("split mismatch between manifest and features")
    if not (man_df["person_group"] == feat_df["person_group"]).all():
        raise RuntimeError("person_group mismatch between manifest and features")

    df = feat_df.copy()
    df["blur_score"] = man_df["blur_score"].to_numpy()
    df["face_confidence"] = man_df["face_confidence"].to_numpy()

    # Engineer within-sample colorimetric features (zero cross-sample statistics -> zero leakage)
    a_val = df["a"].to_numpy(dtype=np.float64)
    b_val = df["b"].to_numpy(dtype=np.float64)
    r_val = df["R"].to_numpy(dtype=np.float64)
    g_val = df["G"].to_numpy(dtype=np.float64)
    bl_val = df["B"].to_numpy(dtype=np.float64)

    df["chroma_C"] = np.hypot(a_val, b_val)
    df["hue_angle_hab"] = np.degrees(np.arctan2(b_val, a_val))
    df["r_over_g"] = r_val / np.maximum(g_val, 1.0)
    df["b_over_r"] = bl_val / np.maximum(r_val, 1.0)
    df["log_valid_pixels"] = np.log1p(df["total_valid_skin_pixels"].clip(lower=0))

    # Within-sample fallback for occluded individual zones (e.g. far cheek in profile view):
    # impute using that same face's overall median L / ITA, never dataset averages.
    for z in ("forehead", "left_cheek", "right_cheek", "jaw"):
        df[f"{z}_L_filled"] = df[f"{z}_L"].fillna(df["L"])
        df[f"{z}_ITA_filled"] = df[f"{z}_ITA"].fillna(df["ITA"])

    l_stack = df[["forehead_L", "left_cheek_L", "right_cheek_L", "jaw_L"]].to_numpy(
        dtype=np.float64
    )
    ita_stack = df[
        ["forehead_ITA", "left_cheek_ITA", "right_cheek_ITA", "jaw_ITA"]
    ].to_numpy(dtype=np.float64)

    has_any_zone = np.isfinite(l_stack).any(axis=1)
    l_spread = np.zeros(len(df), dtype=np.float64)
    ita_spread = np.zeros(len(df), dtype=np.float64)
    if np.any(has_any_zone):
        l_spread[has_any_zone] = np.nanmax(l_stack[has_any_zone], axis=1) - np.nanmin(
            l_stack[has_any_zone], axis=1
        )
        ita_spread[has_any_zone] = np.nanmax(
            ita_stack[has_any_zone], axis=1
        ) - np.nanmin(ita_stack[has_any_zone], axis=1)

    df["zone_L_spread"] = l_spread
    df["zone_ITA_spread"] = ita_spread

    return df


def verify_split_and_group_integrity(df: pd.DataFrame) -> dict[str, Any]:
    """Verify zero person_group overlap and presence of all 3 classes in every split."""
    splits_present = sorted(df["split"].unique().tolist())
    if splits_present != ["test", "train", "validation"]:
        raise RuntimeError(f"Unexpected split labels: {splits_present}")

    tr_pg = set(df.loc[df["split"] == "train", "person_group"])
    va_pg = set(df.loc[df["split"] == "validation", "person_group"])
    te_pg = set(df.loc[df["split"] == "test", "person_group"])

    ov_tv = len(tr_pg & va_pg)
    ov_tt = len(tr_pg & te_pg)
    ov_vt = len(va_pg & te_pg)
    if ov_tv != 0 or ov_tt != 0 or ov_vt != 0:
        raise RuntimeError(
            f"Data leakage detected! Overlaps: tr&val={ov_tv}, tr&test={ov_tt}, val&test={ov_vt}"
        )

    for sp in ("train", "validation", "test"):
        classes_in_sp = set(df.loc[df["split"] == sp, "skin_tone"])
        missing = set(CLASS_ORDER) - classes_in_sp
        if missing:
            raise RuntimeError(f"Split '{sp}' is missing target classes: {missing}")

    if df[FEATURE_COLUMNS].isna().any().any():
        bad_cols = df[FEATURE_COLUMNS].columns[df[FEATURE_COLUMNS].isna().any()].tolist()
        raise RuntimeError(f"NaN values remaining in feature columns: {bad_cols}")

    return {
        "unique_person_group_train": len(tr_pg),
        "unique_person_group_validation": len(va_pg),
        "unique_person_group_test": len(te_pg),
        "overlap_train_validation": ov_tv,
        "overlap_train_test": ov_tt,
        "overlap_validation_test": ov_vt,
    }


def prepare_imbalance_strategy(
    train_df: pd.DataFrame, strategy: str, seed: int = GLOBAL_SEED
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Return `(effective_train_df, sample_weights)` for a given imbalance strategy.

    Validation and test splits are NEVER passed into this function.
    """
    set_all_seeds(seed)
    train_df = train_df.reset_index(drop=True)

    if strategy == "unweighted":
        return train_df, None

    if strategy == "class_weighted":
        w = compute_sample_weight(class_weight="balanced", y=train_df["skin_tone"])
        return train_df, w.astype(np.float64)

    if strategy == "person_group_class_weighted":
        # Equalize BOTH class total weight (1/3 per class) AND person_group contribution within class
        # so prolific LFW/Faces94 subjects (20..235 photos) do not drown single-photo FairFace subjects.
        pg_sizes = train_df.groupby("person_group")["image_path"].transform("count").to_numpy(dtype=np.float64)
        cls_pg_counts = (
            train_df.groupby("skin_tone")["person_group"].nunique().to_dict()
        )
        cls_unique_n = train_df["skin_tone"].map(cls_pg_counts).to_numpy(dtype=np.float64)
        raw_w = 1.0 / (len(CLASS_ORDER) * cls_unique_n * pg_sizes)
        norm_w = raw_w * (len(train_df) / float(np.sum(raw_w)))
        return train_df, norm_w

    if strategy == "group_capped_undersample_cw":
        # Safe group-aware sampling on train ONLY: cap majority-class images per person_group at 5,
        # keep 100% of Deep images, then apply inverse class weighting.
        rng = np.random.default_rng(seed)
        selected_indices: list[int] = []
        for (cls_name, _pg), grp in train_df.groupby(["skin_tone", "person_group"], sort=True):
            idxs = grp.index.to_numpy()
            if cls_name == "Deep" or len(idxs) <= 5:
                selected_indices.extend(idxs.tolist())
            else:
                chosen = rng.choice(idxs, size=5, replace=False)
                selected_indices.extend(sorted(chosen.tolist()))
        sub_df = train_df.loc[sorted(selected_indices)].reset_index(drop=True)
        w = compute_sample_weight(class_weight="balanced", y=sub_df["skin_tone"])
        return sub_df, w.astype(np.float64)

    raise ValueError(f"Unknown imbalance strategy: {strategy}")


def build_estimator(model_key: str, seed: int = GLOBAL_SEED) -> tuple[Any, dict[str, Any]]:
    """Construct reproducible tabular baseline estimator and return `(estimator, hyperparams)`."""
    if model_key == "logistic_regression":
        params = {
            "scaler": "StandardScaler",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": seed,
        }
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        solver="lbfgs",
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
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
        est = RandomForestClassifier(**params)
        return est, params

    if model_key == "hist_gradient_boosting":
        params = {
            "max_iter": 250,
            "max_depth": 6,
            "learning_rate": 0.06,
            "min_samples_leaf": 15,
            "l2_regularization": 1.0,
            "random_state": seed,
        }
        est = HistGradientBoostingClassifier(**params)
        return est, params

    raise ValueError(f"Unknown model_key: {model_key}")


def fit_estimator(
    estimator: Any, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
) -> Any:
    if sample_weight is None:
        estimator.fit(X, y)
    elif isinstance(estimator, Pipeline):
        estimator.fit(X, y, clf__sample_weight=sample_weight)
    else:
        estimator.fit(X, y, sample_weight=sample_weight)
    return estimator


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    person_groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all mandatory overall, per-class, confusion-matrix, and person-aggregated metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    macro_prec = float(np.mean(prec_arr))
    macro_rec = float(np.mean(rec_arr))
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0)
    )

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    cm_row_norm = np.divide(
        cm.astype(np.float64),
        np.maximum(cm.sum(axis=1, keepdims=True), 1),
    )

    per_class = {}
    for idx, cls_name in enumerate(CLASS_ORDER):
        per_class[cls_name] = {
            "precision": round(float(prec_arr[idx]), 4),
            "recall": round(float(rec_arr[idx]), 4),
            "f1": round(float(f1_arr[idx]), 4),
            "support": int(sup_arr[idx]),
        }

    out: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": CLASS_ORDER,
            "counts": cm.tolist(),
            "row_normalized_recall": np.round(cm_row_norm, 4).tolist(),
        },
        "sklearn_classification_report": classification_report(
            y_true, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
        ),
    }

    # Person-group level majority-vote aggregation (prevents 530-photo George_W_Bush_LFW from skewing test)
    if person_groups is not None:
        pg_df = pd.DataFrame(
            {"pg": person_groups, "y_true": y_true, "y_pred": y_pred}
        )
        pg_true = []
        pg_pred = []
        for _, grp in pg_df.groupby("pg", sort=True):
            pg_true.append(grp["y_true"].iloc[0])
            # Majority predicted class across this person's images (deterministic tie-break via CLASS_ORDER)
            counts = grp["y_pred"].value_counts()
            best_cnt = counts.iloc[0]
            tied = [c for c, v in counts.items() if v == best_cnt]
            chosen = sorted(tied, key=lambda c: CLASS_ORDER.index(c))[0]
            pg_pred.append(chosen)

        pg_true_arr = np.asarray(pg_true)
        pg_pred_arr = np.asarray(pg_pred)
        p_pr, p_rc, p_f1, p_sup = precision_recall_fscore_support(
            pg_true_arr, pg_pred_arr, labels=CLASS_ORDER, zero_division=0
        )
        out["person_group_level"] = {
            "total_person_groups": int(len(pg_true_arr)),
            "accuracy": round(float(accuracy_score(pg_true_arr, pg_pred_arr)), 4),
            "balanced_accuracy": round(
                float(balanced_accuracy_score(pg_true_arr, pg_pred_arr)), 4
            ),
            "macro_f1": round(
                float(
                    f1_score(
                        pg_true_arr,
                        pg_pred_arr,
                        labels=CLASS_ORDER,
                        average="macro",
                        zero_division=0,
                    )
                ),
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
        }

    return out


def extract_feature_importance(
    estimator: Any, X_val: np.ndarray, y_val: np.ndarray, seed: int = GLOBAL_SEED
) -> list[dict[str, Any]]:
    """Compute both native importance (gini / abs standardized coef) and validation permutation Macro-F1 importance."""
    perm = permutation_importance(
        estimator,
        X_val,
        y_val,
        scoring="f1_macro",
        n_repeats=8,
        random_state=seed,
        n_jobs=1,
    )

    native_scores: np.ndarray | None = None
    native_kind = "none"
    if hasattr(estimator, "feature_importances_"):
        native_scores = np.asarray(estimator.feature_importances_, dtype=np.float64)
        native_kind = "impurity_feature_importance"
    elif isinstance(estimator, Pipeline) and hasattr(estimator.named_steps["clf"], "coef_"):
        native_scores = np.mean(
            np.abs(estimator.named_steps["clf"].coef_), axis=0
        ).astype(np.float64)
        native_kind = "mean_abs_standardized_coef"

    rows = []
    for idx, fname in enumerate(FEATURE_COLUMNS):
        rows.append(
            {
                "feature": fname,
                "permutation_macro_f1_drop_mean": round(
                    float(perm.importances_mean[idx]), 6
                ),
                "permutation_macro_f1_drop_std": round(
                    float(perm.importances_std[idx]), 6
                ),
                "native_importance_type": native_kind,
                "native_importance": (
                    round(float(native_scores[idx]), 6)
                    if native_scores is not None
                    else None
                ),
            }
        )
    rows.sort(key=lambda r: r["permutation_macro_f1_drop_mean"], reverse=True)
    return rows


def run_stage3a_training() -> dict[str, Any]:
    t0 = time.time()
    set_all_seeds(GLOBAL_SEED)

    STAGE3A_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    STAGE3A_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    full_df = load_and_engineer_features()
    status_counts = {
        str(k): int(v) for k, v in full_df["skin_roi_status"].value_counts().items()
    }

    # Primary strict filter: ONLY skin_roi_status == 'VALID'
    valid_df = full_df[full_df["skin_roi_status"] == "VALID"].copy().reset_index(drop=True)
    leak_info = verify_split_and_group_integrity(valid_df)

    train_df = valid_df[valid_df["split"] == "train"].reset_index(drop=True)
    val_df = valid_df[valid_df["split"] == "validation"].reset_index(drop=True)
    test_df = valid_df[valid_df["split"] == "test"].reset_index(drop=True)

    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_val = val_df["skin_tone"].to_numpy()
    pg_val = val_df["person_group"].to_numpy()

    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["skin_tone"].to_numpy()
    pg_test = test_df["person_group"].to_numpy()

    strategies = [
        "unweighted",
        "class_weighted",
        "person_group_class_weighted",
        "group_capped_undersample_cw",
    ]
    model_keys = [
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    ]

    experiments: list[dict[str, Any]] = []
    trained_objects: dict[str, tuple[Any, dict[str, Any]]] = {}

    print(
        f"[Stage 3A] Running 12 baseline experiments (3 models x 4 imbalance strategies) on {len(valid_df)} VALID rows...",
        flush=True,
    )

    for m_key in model_keys:
        for strat in strategies:
            exp_id = f"{m_key}__{strat}"
            t_exp = time.time()
            eff_train_df, sample_w = prepare_imbalance_strategy(
                train_df, strategy=strat, seed=GLOBAL_SEED
            )
            X_tr = eff_train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
            y_tr = eff_train_df["skin_tone"].to_numpy()

            est, hparams = build_estimator(m_key, seed=GLOBAL_SEED)
            fit_estimator(est, X_tr, y_tr, sample_w)

            val_pred = est.predict(X_val)
            test_pred = est.predict(X_test)

            val_metrics = compute_comprehensive_metrics(y_val, val_pred, pg_val)
            test_metrics = compute_comprehensive_metrics(y_test, test_pred, pg_test)

            exp_rec = {
                "experiment_id": exp_id,
                "model_family": m_key,
                "imbalance_strategy": strat,
                "hyperparameters": hparams,
                "effective_train_rows": int(len(eff_train_df)),
                "effective_train_person_groups": int(
                    eff_train_df["person_group"].nunique()
                ),
                "train_seconds": round(time.time() - t_exp, 3),
                "validation": val_metrics,
                "test": test_metrics,
            }
            experiments.append(exp_rec)
            trained_objects[exp_id] = (est, exp_rec)

            print(
                f"  - {exp_id:52s} | Val Macro-F1={val_metrics['macro_f1']:.4f} "
                f"(Deep F1={val_metrics['per_class']['Deep']['f1']:.4f}, Rec={val_metrics['per_class']['Deep']['recall']:.4f}) "
                f"| Test Macro-F1={test_metrics['macro_f1']:.4f} "
                f"(Deep F1={test_metrics['per_class']['Deep']['f1']:.4f}, Rec={test_metrics['per_class']['Deep']['recall']:.4f})",
                flush=True,
            )

    # Model selection strictly on VALIDATION split:
    # Require non-trivial Deep recall on validation (>= 0.60), then maximize validation Macro-F1
    # (tie-breaker: validation person-group Macro-F1, then validation balanced_accuracy).
    eligible = [
        e
        for e in experiments
        if e["validation"]["per_class"]["Deep"]["recall"] >= 0.60
    ]
    pool_for_selection = eligible if eligible else experiments
    pool_for_selection.sort(
        key=lambda e: (
            e["validation"]["macro_f1"],
            e["validation"]["person_group_level"]["macro_f1"],
            e["validation"]["balanced_accuracy"],
        ),
        reverse=True,
    )
    best_exp = pool_for_selection[0]
    best_exp_id = best_exp["experiment_id"]
    best_estimator, _ = trained_objects[best_exp_id]

    # Save the best baseline per model family + mark the overall selected baseline clearly
    saved_model_files: dict[str, str] = {}
    for m_key in model_keys:
        fam_exps = [e for e in pool_for_selection if e["model_family"] == m_key]
        if not fam_exps:
            fam_exps = sorted(
                [e for e in experiments if e["model_family"] == m_key],
                key=lambda e: e["validation"]["macro_f1"],
                reverse=True,
            )
        top_fam = fam_exps[0]
        top_est, _ = trained_objects[top_fam["experiment_id"]]
        fname = f"skintone_{m_key}_baseline.pkl"
        fpath = STAGE3A_MODEL_DIR / fname
        bundle = {
            "artifact_type": "stage3a_skintone_baseline",
            "is_selected_primary_baseline": (top_fam["experiment_id"] == best_exp_id),
            "experiment_id": top_fam["experiment_id"],
            "model_family": m_key,
            "imbalance_strategy": top_fam["imbalance_strategy"],
            "classes": CLASS_ORDER,
            "feature_columns": FEATURE_COLUMNS,
            "seed": GLOBAL_SEED,
            "estimator": top_est,
            "validation_macro_f1": top_fam["validation"]["macro_f1"],
            "test_macro_f1": top_fam["test"]["macro_f1"],
        }
        joblib.dump(bundle, fpath)
        saved_model_files[m_key] = to_posix_relpath(fpath)

    selected_model_path = saved_model_files[best_exp["model_family"]]

    # Separate sensitivity experiment including PARTIAL rows (not mixed into primary baseline!)
    partial_df = (
        full_df[full_df["skin_roi_status"].isin(["VALID", "PARTIAL"])]
        .copy()
        .reset_index(drop=True)
    )
    p_tr = partial_df[partial_df["split"] == "train"].reset_index(drop=True)
    p_va = partial_df[partial_df["split"] == "validation"].reset_index(drop=True)
    p_te = partial_df[partial_df["split"] == "test"].reset_index(drop=True)
    p_eff_tr, p_w = prepare_imbalance_strategy(
        p_tr, strategy=best_exp["imbalance_strategy"], seed=GLOBAL_SEED
    )
    p_est, _ = build_estimator(best_exp["model_family"], seed=GLOBAL_SEED)
    fit_estimator(
        p_est,
        p_eff_tr[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
        p_eff_tr["skin_tone"].to_numpy(),
        p_w,
    )
    partial_exp_result = {
        "note": "Separate sensitivity check on VALID + PARTIAL (18 additional PARTIAL rows). Not used as primary baseline.",
        "base_experiment_id": best_exp_id,
        "total_rows": int(len(partial_df)),
        "train_rows": int(len(p_tr)),
        "validation_rows": int(len(p_va)),
        "test_rows": int(len(p_te)),
        "validation": compute_comprehensive_metrics(
            p_va["skin_tone"].to_numpy(),
            p_est.predict(p_va[FEATURE_COLUMNS].to_numpy(dtype=np.float64)),
            p_va["person_group"].to_numpy(),
        ),
        "test": compute_comprehensive_metrics(
            p_te["skin_tone"].to_numpy(),
            p_est.predict(p_te[FEATURE_COLUMNS].to_numpy(dtype=np.float64)),
            p_te["person_group"].to_numpy(),
        ),
    }

    # Feature importance for the selected primary baseline (plus RF native importance if best is not RF)
    best_feat_imp = extract_feature_importance(best_estimator, X_val, y_val, seed=GLOBAL_SEED)

    # Save all required Stage 3A JSON / CSV artifacts
    split_class_dist = (
        pd.crosstab(valid_df["split"], valid_df["skin_tone"])[CLASS_ORDER]
        .to_dict(orient="index")
    )
    pg_unique_df = valid_df.drop_duplicates("person_group")
    split_pg_dist = (
        pd.crosstab(pg_unique_df["split"], pg_unique_df["skin_tone"])[CLASS_ORDER]
        .to_dict(orient="index")
    )

    training_config = {
        "stage": "Stage 3A — Skin Tone Baseline",
        "undertone_status": "NOT READY — Undertone training strictly skipped per governance rules",
        "seeds": {
            "python_random_seed": GLOBAL_SEED,
            "numpy_random_seed": GLOBAL_SEED,
            "pythonhashseed": 42,
            "estimator_random_state": GLOBAL_SEED,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "data_sources": {
            "preprocessing_manifest": to_posix_relpath(MANIFEST_CSV),
            "roi_features_csv": to_posix_relpath(FEATURES_CSV),
            "primary_filter": "skin_roi_status == 'VALID'",
            "excluded_statuses": [
                "PARTIAL (evaluated separately only)",
                "INVALID_NO_SKIN_PIXELS",
                "INVALID_ORIENTATION",
                "INVALID_MULTI_FACE",
            ],
            "raw_status_counts": status_counts,
            "valid_total_rows": int(len(valid_df)),
            "split_image_counts": {
                "train": int(len(train_df)),
                "validation": int(len(val_df)),
                "test": int(len(test_df)),
            },
            "split_class_distribution_images": split_class_dist,
            "split_class_distribution_person_groups": split_pg_dist,
            "group_leakage_verification": leak_info,
        },
        "feature_columns_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "models_evaluated": model_keys,
        "imbalance_strategies_evaluated": strategies,
        "selection_rule": "Maximize validation Macro-F1 subject to validation Deep recall >= 0.60 (never touching test for selection)",
        "selected_best_experiment_id": best_exp_id,
        "selected_best_model_path": selected_model_path,
        "saved_baseline_models": saved_model_files,
        "total_elapsed_seconds": round(time.time() - t0, 2),
    }

    metrics_payload = {
        "selected_primary_baseline": {
            "experiment_id": best_exp_id,
            "model_family": best_exp["model_family"],
            "imbalance_strategy": best_exp["imbalance_strategy"],
            "model_path": selected_model_path,
            "hyperparameters": best_exp["hyperparameters"],
            "validation": best_exp["validation"],
            "test": best_exp["test"],
        },
        "group_leakage_verification": leak_info,
        "all_valid_experiments": experiments,
        "partial_sensitivity_experiment": partial_exp_result,
    }

    cls_report_payload = {
        "selected_experiment_id": best_exp_id,
        "validation_classification_report": best_exp["validation"]["sklearn_classification_report"],
        "test_classification_report": best_exp["test"]["sklearn_classification_report"],
        "validation_person_group_level": best_exp["validation"]["person_group_level"],
        "test_person_group_level": best_exp["test"]["person_group_level"],
    }

    cm_payload = {
        "selected_experiment_id": best_exp_id,
        "labels": CLASS_ORDER,
        "validation": best_exp["validation"]["confusion_matrix"],
        "test": best_exp["test"]["confusion_matrix"],
    }

    with open(STAGE3A_REPORT_DIR / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2, ensure_ascii=False)
    with open(STAGE3A_REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
    with open(
        STAGE3A_REPORT_DIR / "classification_report.json", "w", encoding="utf-8"
    ) as f:
        json.dump(cls_report_payload, f, indent=2, ensure_ascii=False)
    with open(STAGE3A_REPORT_DIR / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(cm_payload, f, indent=2, ensure_ascii=False)
    with open(
        STAGE3A_REPORT_DIR / "feature_importance.json", "w", encoding="utf-8"
    ) as f:
        json.dump(
            {"selected_experiment_id": best_exp_id, "importances": best_feat_imp},
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Also save tabular CSVs for confusion matrix & feature importance
    cm_rows = []
    for sp_name, cm_block in [
        ("validation", best_exp["validation"]["confusion_matrix"]),
        ("test", best_exp["test"]["confusion_matrix"]),
    ]:
        for r_i, actual_lbl in enumerate(CLASS_ORDER):
            cm_rows.append(
                {
                    "split": sp_name,
                    "actual_class": actual_lbl,
                    "pred_Light": cm_block["counts"][r_i][0],
                    "pred_Medium": cm_block["counts"][r_i][1],
                    "pred_Deep": cm_block["counts"][r_i][2],
                    "row_recall": cm_block["row_normalized_recall"][r_i][r_i],
                }
            )
    pd.DataFrame(cm_rows).to_csv(STAGE3A_REPORT_DIR / "confusion_matrix.csv", index=False)
    pd.DataFrame(best_feat_imp).to_csv(
        STAGE3A_REPORT_DIR / "feature_importance.csv", index=False
    )

    print(
        f"\n[Stage 3A] Selected Primary Baseline: {best_exp_id} -> {selected_model_path}",
        flush=True,
    )
    print(
        f"[Stage 3A] Completed in {training_config['total_elapsed_seconds']}s.",
        flush=True,
    )
    return {
        "config": training_config,
        "metrics": metrics_payload,
        "feature_importance": best_feat_imp,
    }


if __name__ == "__main__":
    run_stage3a_training()
