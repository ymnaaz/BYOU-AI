"""Stage 3A-v2 Experiment: Curated `skintone_mandiri` Integration & Skin Tone Retraining.

Governance & safety guarantees:
- NEVER overwrites the production Stage 3A baseline (`models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl`).
- NEVER modifies original datasets, Stage 1/2 manifests, Quality Gate, Personal Color, Gemini Undertone, API, or Flutter.
- Preserves the EXACT original Stage 3A validation and test sets for fair apples-to-apples comparison.
- Integrates ONLY strictly curated `skintone_mandiri` photos (PASS + VALID 4-zone ROI + non-AI + non-duplicate + non-borderline) into TRAIN ONLY, tagged as `person_group_unknown` (never fabricating identities).
- Saves all new manifests, models, and reports under isolated experiment directories:
  - `models/experiments/stage3a_v2/`
  - `reports/stage3/skintone_v2/`
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import imagehash
import joblib
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_sample_weight

if __package__:
    from ..preprocessing import (
        DEFAULT_PREPROCESSING_CONFIG,
        FaceDetector,
        OrientationCanonicalizer,
        QualityChecker,
        SkinROIExtractor,
    )
    from ..project_paths import MODELS_DIR, PROJECT_ROOT, REPORTS_DIR
    from .train_skintone_baseline import (
        CLASS_ORDER,
        FEATURE_COLUMNS,
        GLOBAL_SEED,
        load_and_engineer_features,
        set_all_seeds,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.preprocessing import (
        DEFAULT_PREPROCESSING_CONFIG,
        FaceDetector,
        OrientationCanonicalizer,
        QualityChecker,
        SkinROIExtractor,
    )
    from src.project_paths import MODELS_DIR, PROJECT_ROOT, REPORTS_DIR
    from src.training.train_skintone_baseline import (
        CLASS_ORDER,
        FEATURE_COLUMNS,
        GLOBAL_SEED,
        load_and_engineer_features,
        set_all_seeds,
    )

MANDIRI_DIR = PROJECT_ROOT / "dataset" / "skintone_mandiri"
STAGE3A_PROD_MODEL = (
    MODELS_DIR / "baseline" / "skintone" / "skintone_hist_gradient_boosting_baseline.pkl"
)
EXP_MODEL_DIR = MODELS_DIR / "experiments" / "stage3a_v2"
EXP_REPORT_DIR = REPORTS_DIR / "stage3" / "skintone_v2"

FOLDER_TO_CLASS = {
    "light skin": "Light",
    "medium skin": "Medium",
    "dark skin": "Deep",
}
AI_KEYWORDS = (
    "ai character",
    "midjourney",
    "stable diffusion",
    "dall-e",
    "dalle",
    "ai generated",
    "ai art",
)


def _compute_27_features_from_roi_flat(roi_flat: dict[str, Any]) -> dict[str, float]:
    """Compute the exact 27 Skin Tone features matching Stage 3A `FEATURE_COLUMNS`."""
    r_val = float(roi_flat["R"])
    g_val = float(roi_flat["G"])
    b_val = float(roi_flat["B"])
    l_val = float(roi_flat["L"])
    a_val = float(roi_flat["a"])
    b_lab = float(roi_flat["b"])
    ita_val = float(roi_flat["ITA"])
    total_px = max(0.0, float(roi_flat["total_valid_skin_pixels"]))

    zone_ls = [
        roi_flat.get(f"{z}_L", np.nan)
        for z in ("forehead", "left_cheek", "right_cheek", "jaw")
    ]
    zone_itas = [
        roi_flat.get(f"{z}_ITA", np.nan)
        for z in ("forehead", "left_cheek", "right_cheek", "jaw")
    ]
    finite_ls = [float(v) for v in zone_ls if v is not None and math.isfinite(float(v))]
    finite_itas = [
        float(v) for v in zone_itas if v is not None and math.isfinite(float(v))
    ]

    return {
        "R": r_val,
        "G": g_val,
        "B": b_val,
        "H": float(roi_flat["H"]),
        "S": float(roi_flat["S"]),
        "V": float(roi_flat["V"]),
        "L": l_val,
        "a": a_val,
        "b": b_lab,
        "ITA": ita_val,
        "mad_luma": float(roi_flat["mad_luma"]),
        "chroma_C": float(math.hypot(a_val, b_lab)),
        "hue_angle_hab": float(math.degrees(math.atan2(b_lab, a_val))),
        "r_over_g": r_val / max(g_val, 1.0),
        "b_over_r": b_val / max(r_val, 1.0),
        "valid_zone_count": float(roi_flat["valid_zone_count"]),
        "log_valid_pixels": float(math.log1p(total_px)),
        "forehead_L_filled": float(zone_ls[0])
        if (zone_ls[0] is not None and math.isfinite(float(zone_ls[0])))
        else l_val,
        "left_cheek_L_filled": float(zone_ls[1])
        if (zone_ls[1] is not None and math.isfinite(float(zone_ls[1])))
        else l_val,
        "right_cheek_L_filled": float(zone_ls[2])
        if (zone_ls[2] is not None and math.isfinite(float(zone_ls[2])))
        else l_val,
        "jaw_L_filled": float(zone_ls[3])
        if (zone_ls[3] is not None and math.isfinite(float(zone_ls[3])))
        else l_val,
        "forehead_ITA_filled": float(zone_itas[0])
        if (zone_itas[0] is not None and math.isfinite(float(zone_itas[0])))
        else ita_val,
        "left_cheek_ITA_filled": float(zone_itas[1])
        if (zone_itas[1] is not None and math.isfinite(float(zone_itas[1])))
        else ita_val,
        "right_cheek_ITA_filled": float(zone_itas[2])
        if (zone_itas[2] is not None and math.isfinite(float(zone_itas[2])))
        else ita_val,
        "jaw_ITA_filled": float(zone_itas[3])
        if (zone_itas[3] is not None and math.isfinite(float(zone_itas[3])))
        else ita_val,
        "zone_L_spread": (max(finite_ls) - min(finite_ls)) if finite_ls else 0.0,
        "zone_ITA_spread": (max(finite_itas) - min(finite_itas)) if finite_itas else 0.0,
    }


def curate_skintone_mandiri() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly curate `dataset/skintone_mandiri` into `(curated_train_df, full_audit_df)`.

    Excludes:
    - Any photo not passing Quality Gate (`quality_status != 'PASS'`)
    - Any photo without valid Skin ROI (`skin_roi_status != 'VALID'`)
    - Any AI-generated suspect filename
    - Any exact duplicate or near-duplicate (pHash<=10 or dHash<=10) conflict
    - Any label-borderline photo (`dark skin` with L*>=35.0; `medium skin` with L*>=60.0 or L*<=34.0;
      `light skin` with L*<50.0) -> flagged as NEEDS_MANUAL_REVIEW and NOT auto-relabeled.
    """
    det = FaceDetector(DEFAULT_PREPROCESSING_CONFIG.face_detector)
    ori = OrientationCanonicalizer(det, DEFAULT_PREPROCESSING_CONFIG.orientation)
    qc = QualityChecker(DEFAULT_PREPROCESSING_CONFIG.quality_gate)
    roi_ext = SkinROIExtractor(DEFAULT_PREPROCESSING_CONFIG.skin_roi)

    files = sorted([p for p in MANDIRI_DIR.rglob("*") if p.is_file()])
    prelim: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    kept_hashes: list[tuple[str, str, Any, Any]] = []  # (rel, cls, phash, dhash)

    for fp in files:
        rel = fp.relative_to(MANDIRI_DIR).as_posix()
        folder = fp.parent.relative_to(MANDIRI_DIR).as_posix().lower()
        target_cls = FOLDER_TO_CLASS.get(folder)
        if target_cls is None:
            prelim.append({"rel": rel, "skin_tone": "UNKNOWN", "included": False, "exclude_reason": "unknown_folder"})
            continue

        raw_bytes = fp.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in seen_sha:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": "exact_duplicate"})
            continue
        seen_sha.add(sha)

        if any(kw in rel.lower() for kw in AI_KEYWORDS):
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": "ai_generated_suspect"})
            continue

        try:
            with Image.open(fp) as im:
                exif = im.getexif()
                exif_applied = bool(exif and int(exif.get(274, 1)) != 1)
                im_t = ImageOps.exif_transpose(im) if exif_applied else im
                rgb_im = im_t.convert("RGB")
                ph = imagehash.phash(rgb_im)
                dh = imagehash.dhash(rgb_im)
                bgr = cv2.cvtColor(np.asarray(rgb_im, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        except Exception:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": "unreadable_image"})
            continue

        ores = ori.canonicalize(bgr, exif_transposed=exif_applied)
        qrep = qc.evaluate(ores, is_pre_cropped_dataset=False)
        roi_res = roi_ext.extract(ores, build_tile=False)

        if ores.face_detection.face_count != 1:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"face_count_{ores.face_detection.face_count}"})
            continue
        if qrep.quality_status == "FAIL":
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"quality_fail:{'|'.join(qrep.fail_reasons)}"})
            continue
        if qrep.quality_status != "PASS":
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"needs_manual_review_quality:{'|'.join(qrep.review_reasons)}"})
            continue
        if not roi_res.is_usable:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"roi_invalid:{roi_res.skin_roi_status}"})
            continue

        # Check borderline label indicator (DO NOT auto-relabel; exclude as NEEDS_MANUAL_REVIEW)
        skin_l = float(roi_res.lab[0])
        if target_cls == "Deep" and skin_l >= 35.0:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"needs_manual_review_label_borderline_L={skin_l:.1f}"})
            continue
        if target_cls == "Medium" and (skin_l >= 60.0 or skin_l <= 34.0):
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"needs_manual_review_label_borderline_L={skin_l:.1f}"})
            continue
        if target_cls == "Light" and skin_l < 50.0:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"needs_manual_review_label_borderline_L={skin_l:.1f}"})
            continue

        # Check near-duplicate against already-kept curated photos
        near_dup_match = None
        for k_rel, _k_cls, k_ph, k_dh in kept_hashes:
            if int(ph - k_ph) <= 10 or int(dh - k_dh) <= 10:
                near_dup_match = k_rel
                break
        if near_dup_match is not None:
            prelim.append({"rel": rel, "skin_tone": target_cls, "included": False, "exclude_reason": f"near_duplicate_of:{near_dup_match}"})
            continue

        kept_hashes.append((rel, target_cls, ph, dh))
        roi_flat = roi_res.flat_feature_dict()
        feats = _compute_27_features_from_roi_flat(roi_flat)
        row = {
            "image_path": f"dataset/skintone_mandiri/{rel}",
            "rel": rel,
            "skin_tone": target_cls,
            "split": "train",
            "person_group": "person_group_unknown",
            "source_subdataset": "skintone_mandiri",
            "quality_status": qrep.quality_status,
            "skin_roi_status": roi_res.skin_roi_status,
            "included": True,
            "exclude_reason": "",
            **feats,
        }
        prelim.append(row)

    audit_df = pd.DataFrame(prelim)
    curated_df = audit_df[audit_df["included"] == True].copy().reset_index(drop=True)  # noqa: E712
    return curated_df, audit_df


def _evaluate_model(
    est: Any,
    df_eval: pd.DataFrame,
    split_name: str,
) -> dict[str, Any]:
    X = df_eval[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_true = df_eval["skin_tone"].to_numpy()
    y_pred = est.predict(X)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)

    per_class = {}
    for i, c in enumerate(CLASS_ORDER):
        pg_cnt = int(df_eval.loc[df_eval["skin_tone"] == c, "person_group"].nunique())
        per_class[c] = {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1s[i]), 4),
            "support": int(sup[i]),
            "unique_person_groups": pg_cnt,
        }

    # Key directional error counts
    errors = {
        "Light_to_Medium": int(cm[0, 1]),
        "Light_to_Deep": int(cm[0, 2]),
        "Medium_to_Light": int(cm[1, 0]),
        "Medium_to_Deep": int(cm[1, 2]),
        "Deep_to_Light": int(cm[2, 0]),
        "Deep_to_Medium": int(cm[2, 1]),
    }

    # Per-source breakdown if available
    by_source = {}
    if "source_subdataset" in df_eval.columns:
        for src, grp in df_eval.groupby("source_subdataset"):
            xs = grp[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
            yt = grp["skin_tone"].to_numpy()
            yp = est.predict(xs)
            by_source[str(src)] = {
                "n": int(len(grp)),
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "macro_f1": round(float(f1_score(yt, yp, labels=CLASS_ORDER, average="macro", zero_division=0)), 4),
            }

    return {
        "split": split_name,
        "n_samples": int(len(df_eval)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix_labels": CLASS_ORDER,
        "confusion_matrix": cm.tolist(),
        "key_errors": errors,
        "by_source_subdataset": by_source,
    }


def _make_hgb(seed: int = GLOBAL_SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_depth=6,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=seed,
    )


def _prepare_v2_strategy(
    train_combined: pd.DataFrame, strategy: str, seed: int = GLOBAL_SEED
) -> tuple[pd.DataFrame, np.ndarray | None]:
    set_all_seeds(seed)
    df = train_combined.reset_index(drop=True)

    if strategy == "v2_class_weighted":
        w = compute_sample_weight(class_weight="balanced", y=df["skin_tone"]).astype(np.float64)
        return df, w

    if strategy == "v2_group_capped_undersample_cw":
        rng = np.random.default_rng(seed)
        selected: list[int] = []
        for (cls_name, pg), grp in df.groupby(["skin_tone", "person_group"], sort=True):
            idxs = grp.index.to_numpy()
            if cls_name == "Deep" or pg == "person_group_unknown" or len(idxs) <= 5:
                selected.extend(idxs.tolist())
            else:
                chosen = rng.choice(idxs, size=5, replace=False)
                selected.extend(sorted(chosen.tolist()))
        sub = df.loc[sorted(selected)].reset_index(drop=True)
        w = compute_sample_weight(class_weight="balanced", y=sub["skin_tone"]).astype(np.float64)
        return sub, w

    if strategy == "v2_person_group_class_weighted":
        # Known person_groups share equal weight per person; unknown group gets conservative
        # per-sample weight equal to the median per-image weight of its class so it neither
        # dominates nor vanishes.
        known_mask = df["person_group"] != "person_group_unknown"
        pg_sizes = df.groupby("person_group")["image_path"].transform("count").to_numpy(dtype=np.float64)
        cls_pg_counts = df[known_mask].groupby("skin_tone")["person_group"].nunique().to_dict()

        raw_w = np.ones(len(df), dtype=np.float64)
        for cls_name in CLASS_ORDER:
            cls_known = (df["skin_tone"] == cls_name) & known_mask
            n_pg = max(1, cls_pg_counts.get(cls_name, 1))
            raw_w[cls_known] = 1.0 / (len(CLASS_ORDER) * n_pg * pg_sizes[cls_known])
            cls_unk = (df["skin_tone"] == cls_name) & (~known_mask)
            if np.any(cls_unk):
                med_w = float(np.median(raw_w[cls_known])) if np.any(cls_known) else 1.0
                raw_w[cls_unk] = med_w
        norm_w = raw_w * (len(df) / float(np.sum(raw_w)))
        return df, norm_w

    if strategy == "v2_combined_cap_pg_cw":
        # Cap Light majority groups to 4 images/person, keep 100% Medium <= 6/person & 100% Deep + curated mandiri,
        # then apply balanced class weighting.
        rng = np.random.default_rng(seed)
        selected = []
        for (cls_name, pg), grp in df.groupby(["skin_tone", "person_group"], sort=True):
            idxs = grp.index.to_numpy()
            if cls_name == "Deep" or pg == "person_group_unknown":
                selected.extend(idxs.tolist())
            elif cls_name == "Light" and len(idxs) > 4:
                selected.extend(sorted(rng.choice(idxs, size=4, replace=False).tolist()))
            elif cls_name == "Medium" and len(idxs) > 6:
                selected.extend(sorted(rng.choice(idxs, size=6, replace=False).tolist()))
            else:
                selected.extend(idxs.tolist())
        sub = df.loc[sorted(selected)].reset_index(drop=True)
        w = compute_sample_weight(class_weight="balanced", y=sub["skin_tone"]).astype(np.float64)
        return sub, w

    raise ValueError(f"Unknown strategy: {strategy}")


def run_experiment() -> dict[str, Any]:
    set_all_seeds(GLOBAL_SEED)
    EXP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXP_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load original Stage 3A dataset (unmodified validation & test splits!)
    base_df = load_and_engineer_features()
    valid_base = base_df[
        (base_df["skin_roi_status"] == "VALID")
        & (base_df["quality_status"].isin(["PASS", "REVIEW"]))
    ].copy()

    train_base = valid_base[valid_base["split"] == "train"].copy()
    val_eval = valid_base[valid_base["split"] == "validation"].copy()
    test_eval = valid_base[valid_base["split"] == "test"].copy()

    # 2. Strictly curate `skintone_mandiri` (TRAIN ONLY, zero leakage to val/test)
    curated_mandiri, audit_df = curate_skintone_mandiri()
    audit_df.to_csv(EXP_REPORT_DIR / "skintone_mandiri_curation_audit.csv", index=False)

    common_cols = [
        "image_path",
        "skin_tone",
        "split",
        "person_group",
        "source_subdataset",
        "quality_status",
        "skin_roi_status",
        *FEATURE_COLUMNS,
    ]
    train_combined = pd.concat(
        [train_base[common_cols], curated_mandiri[common_cols]],
        ignore_index=True,
    )
    train_combined.to_csv(EXP_REPORT_DIR / "skintone_v2_train_manifest.csv", index=False)

    # 3. Evaluate original Stage 3A production baseline on exact same val & test
    prod_bundle = joblib.load(STAGE3A_PROD_MODEL)
    prod_est = prod_bundle["estimator"]
    prod_val = _evaluate_model(prod_est, val_eval, "validation")
    prod_test = _evaluate_model(prod_est, test_eval, "test")

    # 4. Train & evaluate Stage 3A-v2 strategies
    strategies = [
        "v2_class_weighted",
        "v2_group_capped_undersample_cw",
        "v2_person_group_class_weighted",
        "v2_combined_cap_pg_cw",
        "v2_group_capped_calibrated",
    ]
    results: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}

    for strat in strategies:
        if strat == "v2_group_capped_calibrated":
            sub_df, sw = _prepare_v2_strategy(train_combined, "v2_group_capped_undersample_cw")
            base_hgb = _make_hgb(GLOBAL_SEED)
            cal = CalibratedClassifierCV(base_hgb, method="sigmoid", cv=3)
            cal.fit(sub_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64), sub_df["skin_tone"].to_numpy(), sample_weight=sw)
            est = cal
        else:
            sub_df, sw = _prepare_v2_strategy(train_combined, strat)
            est = _make_hgb(GLOBAL_SEED)
            est.fit(sub_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64), sub_df["skin_tone"].to_numpy(), sample_weight=sw)

        val_m = _evaluate_model(est, val_eval, "validation")
        test_m = _evaluate_model(est, test_eval, "test")
        results[strat] = {
            "effective_train_size": int(len(sub_df)),
            "effective_train_class_dist": sub_df["skin_tone"].value_counts().to_dict(),
            "validation": val_m,
            "test": test_m,
        }
        trained_models[strat] = est

    # Select best Stage 3A-v2 strategy purely on validation Macro-F1
    best_strat = max(results.keys(), key=lambda s: results[s]["validation"]["macro_f1"])
    best_model = trained_models[best_strat]
    best_model_path = EXP_MODEL_DIR / "skintone_stage3a_v2_candidate.pkl"

    joblib.dump(
        {
            "artifact_type": "skintone_stage3a_v2_experiment",
            "is_selected_primary_baseline": False,
            "experiment_id": f"stage3a_v2__{best_strat}",
            "model_family": type(best_model).__name__,
            "imbalance_strategy": best_strat,
            "classes": CLASS_ORDER,
            "feature_columns": FEATURE_COLUMNS,
            "seed": GLOBAL_SEED,
            "estimator": best_model,
            "validation_macro_f1": results[best_strat]["validation"]["macro_f1"],
            "test_macro_f1": results[best_strat]["test"]["macro_f1"],
            "mandiri_curated_added": curated_mandiri["skin_tone"].value_counts().to_dict(),
        },
        best_model_path,
    )

    excl_summary = (
        audit_df[audit_df["included"] == False]["exclude_reason"]  # noqa: E712
        .apply(lambda s: s.split(":")[0])
        .value_counts()
        .to_dict()
    )

    summary = {
        "curation": {
            "mandiri_total_scanned": int(len(audit_df)),
            "mandiri_included": int(len(curated_mandiri)),
            "mandiri_included_by_class": curated_mandiri["skin_tone"].value_counts().to_dict(),
            "mandiri_excluded": int(len(audit_df) - len(curated_mandiri)),
            "mandiri_excluded_reasons": excl_summary,
            "mandiri_person_group_policy": "person_group_unknown (identities unverified; placed in TRAIN ONLY to guarantee zero leakage to val/test)",
        },
        "train_distribution_before": train_base["skin_tone"].value_counts().to_dict(),
        "train_distribution_after": train_combined["skin_tone"].value_counts().to_dict(),
        "stage3a_production_baseline": {
            "experiment_id": prod_bundle.get("experiment_id"),
            "validation": prod_val,
            "test": prod_test,
        },
        "stage3a_v2_strategies": results,
        "selected_v2_strategy": best_strat,
        "saved_candidate_model_path": str(best_model_path),
    }

    (EXP_REPORT_DIR / "stage3a_v2_evaluation_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    rep = run_experiment()
    print("=== CURATION SUMMARY ===")
    print(json.dumps(rep["curation"], indent=2))
    print("\n=== TRAIN CLASS DISTRIBUTION ===")
    print("Before:", rep["train_distribution_before"])
    print("After :", rep["train_distribution_after"])
    print("\n=== COMPARISON ON IDENTICAL VALIDATION & TEST SETS ===")
    p = rep["stage3a_production_baseline"]
    print(f"Stage 3A PROD  | val Macro-F1={p['validation']['macro_f1']:.4f} | test Macro-F1={p['test']['macro_f1']:.4f} | test Acc={p['test']['accuracy']:.4f} | Med F1={p['test']['per_class']['Medium']['f1']:.4f} (M->L={p['test']['key_errors']['Medium_to_Light']}) | Deep F1={p['test']['per_class']['Deep']['f1']:.4f}")
    for s, d in rep["stage3a_v2_strategies"].items():
        vm, tm = d["validation"], d["test"]
        mark = " <-- SELECTED" if s == rep["selected_v2_strategy"] else ""
        print(f"{s:32s} | val Macro-F1={vm['macro_f1']:.4f} | test Macro-F1={tm['macro_f1']:.4f} | test Acc={tm['accuracy']:.4f} | Med F1={tm['per_class']['Medium']['f1']:.4f} (M->L={tm['key_errors']['Medium_to_Light']}) | Deep F1={tm['per_class']['Deep']['f1']:.4f}{mark}")
    print("\nSaved candidate model:", rep["saved_candidate_model_path"])
