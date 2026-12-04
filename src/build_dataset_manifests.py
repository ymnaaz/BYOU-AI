"""Manifest Builder with Leak-Free Group-Based Splitting for BYOU-AI.

Builds / updates:
1. dataset/manifests/skintone_manifest.csv       (Skin Tone Dataset 1, grouped by person_id)
2. dataset/manifests/personal_color_manifest.csv (Unified PC Datasets 1, 2, and 3, grouped by person_group)

Guarantees:
- Images from the same source_group or person_group never straddle train/validation/test.
- All augmented versions (including multi-stage Roboflow exports) stay locked in one group.
- Cross-dataset duplicates share one person_group and cannot leak between train and test.
- Contradictory-label groups or corrupt files are marked split='excluded' rather than polluting splits.
- Does NOT fabricate Undertone 'Neutral' labels or invent person identities beyond verifiable metadata/hashes.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .project_paths import DATASET_DIR, MANIFEST_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_paths import DATASET_DIR, MANIFEST_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath


os.makedirs(MANIFEST_DIR, exist_ok=True)

PERSON_PATTERN = re.compile(
    r"^(.+?)_(Brazilian Faces|Faces 94|Faces 95|LFW|FairFace|Casia Face Africa)"
)

SEASON_TO_4CLASS_DISPLAY = {
    "Spring": "Warm Spring",
    "Summer": "Cool Summer",
    "Autumn": "Warm Autumn",
    "Winter": "Cool Winter",
}


def extract_person_id_from_filename(filename: str) -> str:
    """Extract subject person_id from skintone_dataset 1 filenames."""
    m = PERSON_PATTERN.match(filename)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return os.path.splitext(filename)[0]


def map_mst_to_skintone(mst_class: int | str) -> str:
    c = int(mst_class)
    if c <= 3:
        return "Light"
    if c <= 7:
        return "Medium"
    return "Deep"


def assign_group_splits(
    df: pd.DataFrame, stratify_col: str, group_col: str, n_splits: int = 7
) -> pd.DataFrame:
    """Assign leak-free train (~71.4%), validation (~14.3%), and test (~14.3%) splits by group."""
    df = df.copy().reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = np.full(len(df), "train", dtype=object)

    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df, df[stratify_col], df[group_col])
    ):
        if fold_idx == 0:
            splits[val_idx] = "test"
        elif fold_idx == 1:
            splits[val_idx] = "validation"
        else:
            splits[val_idx] = "train"

    df["split"] = splits
    return df


def build_skintone_manifest() -> tuple[pd.DataFrame, Path]:
    """Build or refresh dataset/manifests/skintone_manifest.csv using dynamic project paths."""
    face_root = DATASET_DIR / "skintone_dataset 1" / "all_cropped_images_by_class"
    skin_root = DATASET_DIR / "skintone_dataset 1" / "all_cropped_skin_only_images"

    rows: list[dict[str, Any]] = []
    for cls_num in range(1, 11):
        face_cls_dir = face_root / str(cls_num)
        skin_cls_dir = skin_root / str(cls_num)
        if not face_cls_dir.is_dir():
            continue

        skin_files_set = (
            set(os.listdir(skin_cls_dir)) if skin_cls_dir.is_dir() else set()
        )

        for fname in sorted(os.listdir(face_cls_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            person_id = extract_person_id_from_filename(fname)
            m = PERSON_PATTERN.match(fname)
            source_dataset = m.group(2) if m else "Unknown"

            rel_face_path = to_posix_relpath(face_cls_dir / fname)
            rel_skin_path = (
                to_posix_relpath(skin_cls_dir / fname)
                if fname in skin_files_set
                else ""
            )

            rows.append(
                {
                    "image": rel_face_path,
                    "skin_only_image": rel_skin_path,
                    "filename": fname,
                    "person_id": person_id,
                    "source_dataset": source_dataset,
                    "mst_class": cls_num,
                    "skin_tone": map_mst_to_skintone(cls_num),
                    "undertone": "",
                    "personal_color": "",
                }
            )

    df = pd.DataFrame(rows)
    df = assign_group_splits(df, stratify_col="skin_tone", group_col="person_id")

    manifest_path = MANIFEST_DIR / "skintone_manifest.csv"
    df.to_csv(manifest_path, index=False)
    return df, manifest_path


def build_personal_color_manifest(
    audit_csv_path: Path | None = None,
) -> tuple[pd.DataFrame, Path, dict[str, Any]]:
    """Build unified Personal Color manifest across PC Datasets 1, 2, and 3 from Stage 1 audit data."""
    if audit_csv_path is None:
        audit_csv_path = REPORTS_DIR / "stage1_image_audit_details.csv"

    if not audit_csv_path.is_file():
        if __package__:
            from .audit_datasets import run_full_audit
        else:
            from audit_datasets import run_full_audit
        run_full_audit()

    audit_df = pd.read_csv(audit_csv_path)
    pc_df = audit_df[
        audit_df["dataset_source"].isin(
            [
                "personal_color_dataset_1",
                "personal_color_dataset_2",
                "personal_color_dataset_3",
            ]
        )
    ].copy()
    pc_df = pc_df.reset_index(drop=True)

    # Determine how each person_group was formed (single source_group vs merged across prefixes/datasets)
    sg_per_pg = pc_df.groupby("person_group")["source_group"].nunique()
    ds_per_pg = pc_df.groupby("person_group")["dataset_source"].nunique()

    def _pg_method(pg: str) -> str:
        if ds_per_pg.get(pg, 1) > 1:
            return "cross_dataset_hash_merged"
        if sg_per_pg.get(pg, 1) > 1:
            return "intra_dataset_hash_merged"
        return "source_prefix_and_aug_group"

    pc_df["person_group_method"] = pc_df["person_group"].map(_pg_method)

    # Identify groups that cannot be safely placed into train/val/test due to corrupt files or class conflicts
    corrupt_pgs = set(pc_df.loc[~pc_df["readable"], "person_group"])
    cls_nunique_per_pg = pc_df.groupby("person_group")["canonical_class"].nunique()
    conflict_pgs = set(cls_nunique_per_pg[cls_nunique_per_pg > 1].index)
    invalid_class_pgs = set(
        pc_df.loc[
            ~pc_df["canonical_class"].isin(["Spring", "Summer", "Autumn", "Winter"]),
            "person_group",
        ]
    )
    excluded_pgs = corrupt_pgs | conflict_pgs | invalid_class_pgs

    valid_mask = ~pc_df["person_group"].isin(excluded_pgs)
    df_valid = pc_df[valid_mask].copy().reset_index(drop=True)
    df_excl = pc_df[~valid_mask].copy().reset_index(drop=True)

    # Composite stratification target keeps BOTH dataset_source and season class balanced across splits
    df_valid["_strat_key"] = (
        df_valid["dataset_source"].astype(str)
        + "__"
        + df_valid["canonical_class"].astype(str)
    )
    df_valid = assign_group_splits(
        df_valid, stratify_col="_strat_key", group_col="person_group", n_splits=7
    )
    df_valid = df_valid.drop(columns=["_strat_key"])

    if not df_excl.empty:
        df_excl["split"] = "excluded"
        combined = pd.concat([df_valid, df_excl], ignore_index=True)
    else:
        combined = df_valid

    # Order deterministically by dataset_source and image_path
    combined = combined.sort_values(["dataset_source", "image_path"]).reset_index(
        drop=True
    )

    manifest_df = pd.DataFrame(
        {
            "image_path": combined["image_path"],
            "dataset_source": combined["dataset_source"],
            "class": combined["canonical_class"],
            "source_group": combined["source_group"],
            "person_group": combined["person_group"],
            "split": combined["split"],
            "quality_status": combined["quality_status"],
            "personal_color_4season": combined["canonical_class"].map(
                SEASON_TO_4CLASS_DISPLAY
            ),
            "raw_label": combined["raw_label"],
            "orig_split": combined["orig_split"],
            "person_group_method": combined["person_group_method"],
            "quality_flags": combined["quality_flags"],
            "face_count": combined["face_count"],
            "orientation_status": combined["orientation_status"],
            "flip_suspect": combined["flip_suspect"],
            "watermark_suspect": combined["watermark_suspect"],
            "bg_solid_backdrop": combined["bg_solid_backdrop"],
            "sha256": combined["sha256"],
            "phash_orig": combined["phash_orig"],
        }
    )

    manifest_path = MANIFEST_DIR / "personal_color_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    leak_stats = verify_manifest_integrity(manifest_df)
    summary_path = REPORTS_DIR / "personal_color_manifest_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(leak_stats, f, indent=2, ensure_ascii=False)

    return manifest_df, manifest_path, leak_stats


def verify_zero_leakage(df: pd.DataFrame, group_col: str = "person_id") -> dict[str, int]:
    active = df[df["split"].isin(["train", "validation", "test"])]
    train_p = set(active[active["split"] == "train"][group_col])
    val_p = set(active[active["split"] == "validation"][group_col])
    test_p = set(active[active["split"] == "test"][group_col])

    return {
        "train_groups": len(train_p),
        "val_groups": len(val_p),
        "test_groups": len(test_p),
        "overlap_train_val": len(train_p & val_p),
        "overlap_train_test": len(train_p & test_p),
        "overlap_val_test": len(val_p & test_p),
    }


def verify_manifest_integrity(manifest_df: pd.DataFrame) -> dict[str, Any]:
    required_cols = [
        "image_path",
        "dataset_source",
        "class",
        "source_group",
        "person_group",
        "split",
        "quality_status",
    ]
    missing_cols = [c for c in required_cols if c not in manifest_df.columns]
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {missing_cols}")

    pg_leak = verify_zero_leakage(manifest_df, group_col="person_group")
    sg_leak = verify_zero_leakage(manifest_df, group_col="source_group")
    sha_leak = verify_zero_leakage(manifest_df, group_col="sha256")

    if (
        pg_leak["overlap_train_val"] != 0
        or pg_leak["overlap_train_test"] != 0
        or pg_leak["overlap_val_test"] != 0
    ):
        raise RuntimeError(f"Group leakage detected in person_group: {pg_leak}")
    if (
        sg_leak["overlap_train_val"] != 0
        or sg_leak["overlap_train_test"] != 0
        or sg_leak["overlap_val_test"] != 0
    ):
        raise RuntimeError(f"Group leakage detected in source_group: {sg_leak}")

    split_by_class = pd.crosstab(manifest_df["split"], manifest_df["class"]).to_dict()
    split_by_ds = pd.crosstab(manifest_df["split"], manifest_df["dataset_source"]).to_dict()
    quality_counts = {
        str(k): int(v) for k, v in manifest_df["quality_status"].value_counts().items()
    }
    method_counts = {
        str(k): int(v)
        for k, v in manifest_df["person_group_method"].value_counts().items()
    }

    return {
        "total_rows": int(len(manifest_df)),
        "unique_source_groups": int(manifest_df["source_group"].nunique()),
        "unique_person_groups": int(manifest_df["person_group"].nunique()),
        "person_group_leakage": pg_leak,
        "source_group_leakage": sg_leak,
        "sha256_leakage": sha_leak,
        "split_counts": {
            str(k): int(v) for k, v in manifest_df["split"].value_counts().items()
        },
        "class_counts": {
            str(k): int(v) for k, v in manifest_df["class"].value_counts().items()
        },
        "dataset_counts": {
            str(k): int(v)
            for k, v in manifest_df["dataset_source"].value_counts().items()
        },
        "quality_status_counts": quality_counts,
        "person_group_method_counts": method_counts,
        "crosstab_split_x_class": split_by_class,
        "crosstab_split_x_dataset": split_by_ds,
    }


if __name__ == "__main__":
    print("1. Memperbarui Manifest Skin Tone (dataset/manifests/skintone_manifest.csv)...")
    df_st, st_path = build_skintone_manifest()
    st_leak = verify_zero_leakage(df_st, group_col="person_id")
    print(f"   Tersimpan di: {to_posix_relpath(st_path)}")
    print(f"   Total gambar: {len(df_st)} | Unique person_id: {df_st['person_id'].nunique()}")
    print(f"   Leakage check: {st_leak}")

    print("\n" + "=" * 72 + "\n")
    print("2. Membangun Unified Personal Color Manifest (PC Dataset 1, 2, dan 3)...")
    df_pc, pc_path, pc_stats = build_personal_color_manifest()
    print(f"   Tersimpan di: {to_posix_relpath(pc_path)}")
    print(f"   Total gambar: {pc_stats['total_rows']}")
    print(f"   Unique source_group: {pc_stats['unique_source_groups']} | Unique person_group: {pc_stats['unique_person_groups']}")
    print(f"   Verifikasi Leakage person_group: {pc_stats['person_group_leakage']}")
    print(f"   Verifikasi Leakage source_group: {pc_stats['source_group_leakage']}")
    print(f"   Verifikasi Leakage sha256      : {pc_stats['sha256_leakage']}")
    print("\n   Distribusi Split x Class:")
    print(pd.crosstab(df_pc["split"], df_pc["class"], margins=True))
    print("\n   Distribusi Split x Dataset Source:")
    print(pd.crosstab(df_pc["split"], df_pc["dataset_source"], margins=True))
    print("\n   Distribusi Quality Status:")
    print(df_pc["quality_status"].value_counts())
