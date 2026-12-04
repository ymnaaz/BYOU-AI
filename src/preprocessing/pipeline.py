"""Stage 2 Batch Preprocessing Pipeline & Manifest Builder (`src/preprocessing/pipeline.py`).

Executes the non-destructive preprocessing pipeline across:
1. Personal Color (`dataset/manifests/personal_color_manifest.csv` -> 7,914 images):
   Original Image -> Face Detection -> Orientation Canonicalization -> Quality Gate
   -> Contextual Face Crop (Face + Eyes + Brows + Hair) + Diagnostic Skin ROI Audit.
2. Skin Tone (`dataset/manifests/skintone_manifest.csv` -> 14,278 images):
   Original Image -> Face Detection -> Orientation Canonicalization -> Quality Gate
   -> 4-Zone Skin ROI Extraction (`forehead`, `left_cheek`, `right_cheek`, `jaw`)
   -> Robust Median RGB / HSV / CIE-Lab / ITA Features + 2x2 Masked ROI Audit Tiles.

Preserves all original dataset files and Stage 1 group splits untouched.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

if __package__:
    from ..project_paths import PROJECT_ROOT, to_posix_relpath
    from .config import DEFAULT_PREPROCESSING_CONFIG, PreprocessingConfig
    from .face_crop import FaceCropper
    from .face_detector import FaceDetector
    from .orientation import OrientationCanonicalizer, load_bgr_with_exif_check
    from .quality_checker import QualityChecker
    from .skin_roi import ROI_ZONE_NAMES, SkinROIExtractor
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.project_paths import PROJECT_ROOT, to_posix_relpath
    from src.preprocessing.config import DEFAULT_PREPROCESSING_CONFIG, PreprocessingConfig
    from src.preprocessing.face_crop import FaceCropper
    from src.preprocessing.face_detector import FaceDetector
    from src.preprocessing.orientation import OrientationCanonicalizer, load_bgr_with_exif_check
    from src.preprocessing.quality_checker import QualityChecker
    from src.preprocessing.skin_roi import ROI_ZONE_NAMES, SkinROIExtractor

cv2.setNumThreads(1)

MANIFEST_COLUMN_ORDER = [
    # Required minimum fields (Section 9)
    "image_path",
    "processed_path",
    "dataset_source",
    "class",
    "person_group",
    "split",
    "face_count",
    "face_confidence",
    "orientation_status",
    "orientation_correction",
    "quality_status",
    "quality_flags",
    "blur_score",
    "brightness",
    "face_area_ratio",
    "skin_roi_status",
    # Helpful audit metadata fields
    "task",
    "source_group",
    "detection_status",
    "original_orientation",
    "corrected_orientation",
    "face_bbox",
    "crop_status",
    "eyes_and_brows_preserved",
    "valid_roi_zones",
    "forehead_valid",
    "left_cheek_valid",
    "right_cheek_valid",
    "jaw_valid",
    "black_border_ratio",
    "watermark_score",
]


class Stage2PipelineRunner:
    """Thread-safe batch runner for Personal Color and Skin Tone preprocessing."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or DEFAULT_PREPROCESSING_CONFIG
        self.detector = FaceDetector(self.config.face_detector)
        self.canonicalizer = OrientationCanonicalizer(self.detector, self.config.orientation)
        self.quality_checker = QualityChecker(self.config.quality_gate)
        self.face_cropper = FaceCropper(self.config.face_crop)
        self.skin_extractor = SkinROIExtractor(self.config.skin_roi)

    def process_personal_color_row(
        self, task_tuple: tuple[int, dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        idx, row = task_tuple
        rel_img = str(row["image_path"])
        abs_img = PROJECT_ROOT / rel_img
        ds_source = str(row["dataset_source"])
        cls_name = str(row["class"])
        source_group = str(row["source_group"])
        person_group = str(row["person_group"])
        split_name = str(row["split"])

        bgr, exif_applied, err = load_bgr_with_exif_check(str(abs_img))
        if bgr is None:
            manifest_rec = self._build_corrupt_record(
                rel_img=rel_img,
                ds_source=ds_source,
                cls_name=cls_name,
                source_group=source_group,
                person_group=person_group,
                split_name=split_name,
                task="personal_color",
                err_msg=err,
            )
            feat_rec = {"image_path": rel_img, "dataset_source": ds_source, "split": split_name, "class": cls_name, "skin_roi_status": "INVALID_CORRUPT"}
            return manifest_rec, feat_rec

        orient_res = self.canonicalizer.canonicalize(bgr, exif_transposed=exif_applied)
        qual_res = self.quality_checker.evaluate(orient_res, is_pre_cropped_dataset=False)
        crop_res = self.face_cropper.extract(orient_res)
        roi_res = self.skin_extractor.extract(orient_res, build_tile=False)

        processed_rel = ""
        if crop_res.success and crop_res.crop_bgr is not None:
            stem = Path(rel_img).stem
            out_name = f"pc_{idx:05d}_{stem[:48]}.jpg"
            dest_abs = (
                self.config.pc_crops_dir / ds_source / split_name / cls_name / out_name
            )
            self.face_cropper.save_crop(crop_res.crop_bgr, dest_abs)
            processed_rel = to_posix_relpath(dest_abs)

        det = orient_res.face_detection
        bbox_str = (
            f"{det.bbox[0]},{det.bbox[1]},{det.bbox[2]},{det.bbox[3]}"
            if det.bbox is not None
            else ""
        )

        # Propagate Stage 1 label-conflict flag if split == 'excluded'
        q_status = qual_res.quality_status
        q_flags = list(qual_res.quality_flags)
        if split_name == "excluded" and "stage1_label_conflict_excluded" not in q_flags:
            q_flags.insert(0, "stage1_label_conflict_excluded")
            q_status = "FAIL"

        manifest_rec = {
            "image_path": rel_img,
            "processed_path": processed_rel,
            "dataset_source": ds_source,
            "class": cls_name,
            "person_group": person_group,
            "split": split_name,
            "face_count": det.face_count,
            "face_confidence": round(det.confidence, 4),
            "orientation_status": orient_res.orientation_status,
            "orientation_correction": orient_res.correction_applied,
            "quality_status": q_status,
            "quality_flags": "|".join(q_flags) if q_flags else "clean",
            "blur_score": round(qual_res.blur_score, 2),
            "brightness": round(qual_res.brightness, 2),
            "face_area_ratio": round(qual_res.face_area_ratio, 4),
            "skin_roi_status": roi_res.skin_roi_status,
            "task": "personal_color",
            "source_group": source_group,
            "detection_status": det.detection_status,
            "original_orientation": orient_res.original_orientation,
            "corrected_orientation": orient_res.corrected_orientation,
            "face_bbox": bbox_str,
            "crop_status": crop_res.crop_status,
            "eyes_and_brows_preserved": crop_res.eyes_and_brows_preserved,
            "valid_roi_zones": roi_res.valid_zone_count,
            "forehead_valid": roi_res.zones["forehead"].valid if "forehead" in roi_res.zones else False,
            "left_cheek_valid": roi_res.zones["left_cheek"].valid if "left_cheek" in roi_res.zones else False,
            "right_cheek_valid": roi_res.zones["right_cheek"].valid if "right_cheek" in roi_res.zones else False,
            "jaw_valid": roi_res.zones["jaw"].valid if "jaw" in roi_res.zones else False,
            "black_border_ratio": round(qual_res.black_border_ratio, 4),
            "watermark_score": round(qual_res.watermark_score, 3),
        }

        feat_rec = {
            "image_path": rel_img,
            "processed_path": processed_rel,
            "dataset_source": ds_source,
            "class": cls_name,
            "person_group": person_group,
            "split": split_name,
            "quality_status": q_status,
            **roi_res.flat_feature_dict(),
        }
        return manifest_rec, feat_rec

    def process_skintone_row(
        self, task_tuple: tuple[int, dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        idx, row = task_tuple
        rel_img = str(row["image"])
        abs_img = PROJECT_ROOT / rel_img
        sub_source = str(row.get("source_dataset", "skintone_dataset_1"))
        ds_source = f"skintone_dataset_1:{sub_source}"
        cls_name = str(row["skin_tone"])
        mst_cls = int(row["mst_class"])
        person_group = str(row["person_id"])
        split_name = str(row["split"])

        bgr, exif_applied, err = load_bgr_with_exif_check(str(abs_img))
        if bgr is None:
            manifest_rec = self._build_corrupt_record(
                rel_img=rel_img,
                ds_source="skintone_dataset_1",
                cls_name=cls_name,
                source_group=person_group,
                person_group=person_group,
                split_name=split_name,
                task="skintone",
                err_msg=err,
            )
            feat_rec = {
                "image_path": rel_img,
                "dataset_source": "skintone_dataset_1",
                "source_subdataset": sub_source,
                "mst_class": mst_cls,
                "skin_tone": cls_name,
                "person_group": person_group,
                "split": split_name,
                "skin_roi_status": "INVALID_CORRUPT",
            }
            return manifest_rec, feat_rec

        orient_res = self.canonicalizer.canonicalize(bgr, exif_transposed=exif_applied)
        qual_res = self.quality_checker.evaluate(orient_res, is_pre_cropped_dataset=True)
        roi_res = self.skin_extractor.extract(orient_res, build_tile=True)

        processed_rel = ""
        if roi_res.is_usable and roi_res.audit_tile_bgr is not None:
            stem = Path(rel_img).stem
            out_name = f"st_{idx:05d}_mst{mst_cls}_{stem[:44]}.jpg"
            dest_abs = self.config.st_tiles_dir / split_name / cls_name / out_name
            self.skin_extractor.save_tile(roi_res.audit_tile_bgr, dest_abs)
            processed_rel = to_posix_relpath(dest_abs)

        # If Skin ROI failed completely on a Skin Tone sample, quality_status must reflect FAIL
        q_status = qual_res.quality_status
        q_flags = list(qual_res.quality_flags)
        if not roi_res.is_usable:
            if roi_res.skin_roi_status.lower() not in q_flags:
                q_flags.insert(0, roi_res.skin_roi_status.lower())
            q_status = "FAIL"
        elif roi_res.skin_roi_status == "PARTIAL" and q_status == "PASS":
            q_status = "REVIEW"
            q_flags.append("partial_skin_roi_single_zone")

        det = orient_res.face_detection
        bbox_str = (
            f"{det.bbox[0]},{det.bbox[1]},{det.bbox[2]},{det.bbox[3]}"
            if det.bbox is not None
            else ""
        )

        manifest_rec = {
            "image_path": rel_img,
            "processed_path": processed_rel,
            "dataset_source": "skintone_dataset_1",
            "class": cls_name,
            "person_group": person_group,
            "split": split_name,
            "face_count": det.face_count,
            "face_confidence": round(det.confidence, 4),
            "orientation_status": orient_res.orientation_status,
            "orientation_correction": orient_res.correction_applied,
            "quality_status": q_status,
            "quality_flags": "|".join(q_flags) if q_flags else "clean",
            "blur_score": round(qual_res.blur_score, 2),
            "brightness": round(qual_res.brightness, 2),
            "face_area_ratio": round(qual_res.face_area_ratio, 4),
            "skin_roi_status": roi_res.skin_roi_status,
            "task": "skintone",
            "source_group": ds_source,
            "detection_status": det.detection_status,
            "original_orientation": orient_res.original_orientation,
            "corrected_orientation": orient_res.corrected_orientation,
            "face_bbox": bbox_str,
            "crop_status": "roi_tile_saved" if processed_rel else "not_applicable_or_failed",
            "eyes_and_brows_preserved": False,
            "valid_roi_zones": roi_res.valid_zone_count,
            "forehead_valid": roi_res.zones["forehead"].valid if "forehead" in roi_res.zones else False,
            "left_cheek_valid": roi_res.zones["left_cheek"].valid if "left_cheek" in roi_res.zones else False,
            "right_cheek_valid": roi_res.zones["right_cheek"].valid if "right_cheek" in roi_res.zones else False,
            "jaw_valid": roi_res.zones["jaw"].valid if "jaw" in roi_res.zones else False,
            "black_border_ratio": round(qual_res.black_border_ratio, 4),
            "watermark_score": round(qual_res.watermark_score, 3),
        }

        feat_rec = {
            "image_path": rel_img,
            "processed_path": processed_rel,
            "dataset_source": "skintone_dataset_1",
            "source_subdataset": sub_source,
            "mst_class": mst_cls,
            "skin_tone": cls_name,
            "person_group": person_group,
            "split": split_name,
            "quality_status": q_status,
            **roi_res.flat_feature_dict(),
        }
        return manifest_rec, feat_rec

    def _build_corrupt_record(
        self,
        rel_img: str,
        ds_source: str,
        cls_name: str,
        source_group: str,
        person_group: str,
        split_name: str,
        task: str,
        err_msg: str,
    ) -> dict[str, Any]:
        return {
            "image_path": rel_img,
            "processed_path": "",
            "dataset_source": ds_source,
            "class": cls_name,
            "person_group": person_group,
            "split": split_name,
            "face_count": 0,
            "face_confidence": 0.0,
            "orientation_status": "uncertain",
            "orientation_correction": "none",
            "quality_status": "FAIL",
            "quality_flags": f"corrupt:{err_msg}",
            "blur_score": 0.0,
            "brightness": 0.0,
            "face_area_ratio": 0.0,
            "skin_roi_status": "INVALID_CORRUPT",
            "task": task,
            "source_group": source_group,
            "detection_status": "invalid_image",
            "original_orientation": "uncertain",
            "corrected_orientation": "uncertain",
            "face_bbox": "",
            "crop_status": "failed_corrupt",
            "eyes_and_brows_preserved": False,
            "valid_roi_zones": 0,
            "forehead_valid": False,
            "left_cheek_valid": False,
            "right_cheek_valid": False,
            "jaw_valid": False,
            "black_border_ratio": 0.0,
            "watermark_score": 0.0,
        }

    def run_all(self, max_workers: int | None = None) -> dict[str, Any]:
        t0 = time.time()
        workers = max_workers or min(8, (os.cpu_count() or 4))

        pc_src = pd.read_csv(self.config.pc_source_manifest)
        st_src = pd.read_csv(self.config.st_source_manifest)

        print(
            f"[Stage 2] Starting Personal Color preprocessing ({len(pc_src)} images) with {workers} workers...",
            flush=True,
        )
        pc_tasks = list(enumerate(pc_src.to_dict(orient="records")))
        pc_man_rows: list[dict[str, Any]] = []
        pc_feat_rows: list[dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_i, (m_rec, f_rec) in enumerate(
                pool.map(self.process_personal_color_row, pc_tasks, chunksize=32), start=1
            ):
                pc_man_rows.append(m_rec)
                pc_feat_rows.append(f_rec)
                if done_i % 2000 == 0 or done_i == len(pc_tasks):
                    print(
                        f"  [PC] Processed {done_i}/{len(pc_tasks)} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

        t_st = time.time()
        print(
            f"[Stage 2] Starting Skin Tone preprocessing ({len(st_src)} images) with {workers} workers...",
            flush=True,
        )
        st_tasks = list(enumerate(st_src.to_dict(orient="records")))
        st_man_rows: list[dict[str, Any]] = []
        st_feat_rows: list[dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_i, (m_rec, f_rec) in enumerate(
                pool.map(self.process_skintone_row, st_tasks, chunksize=64), start=1
            ):
                st_man_rows.append(m_rec)
                st_feat_rows.append(f_rec)
                if done_i % 3000 == 0 or done_i == len(st_tasks):
                    print(
                        f"  [ST] Processed {done_i}/{len(st_tasks)} ({time.time() - t_st:.1f}s)",
                        flush=True,
                    )

        pc_man_df = pd.DataFrame(pc_man_rows)[MANIFEST_COLUMN_ORDER]
        st_man_df = pd.DataFrame(st_man_rows)[MANIFEST_COLUMN_ORDER]
        unified_man_df = pd.concat([pc_man_df, st_man_df], ignore_index=True)

        pc_feat_df = pd.DataFrame(pc_feat_rows)
        st_feat_df = pd.DataFrame(st_feat_rows)

        # Ensure output directories exist and write manifests + feature tables
        self.config.pc_output_manifest.parent.mkdir(parents=True, exist_ok=True)
        self.config.pc_skin_features_csv.parent.mkdir(parents=True, exist_ok=True)
        self.config.st_skin_features_csv.parent.mkdir(parents=True, exist_ok=True)
        self.config.summary_json.parent.mkdir(parents=True, exist_ok=True)

        pc_man_df.to_csv(self.config.pc_output_manifest, index=False)
        st_man_df.to_csv(self.config.st_output_manifest, index=False)
        unified_man_df.to_csv(self.config.unified_output_manifest, index=False)

        pc_feat_df.to_csv(self.config.pc_skin_features_csv, index=False)
        st_feat_df.to_csv(self.config.st_skin_features_csv, index=False)

        summary = self._summarize_results(
            pc_man_df, st_man_df, st_feat_df, elapsed=time.time() - t0
        )
        with open(self.config.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(
            f"[Stage 2] Completed all {len(unified_man_df)} images in {summary['elapsed_seconds']}s.",
            flush=True,
        )
        return summary

    def _summarize_results(
        self,
        pc_df: pd.DataFrame,
        st_df: pd.DataFrame,
        st_feat_df: pd.DataFrame,
        elapsed: float,
    ) -> dict[str, Any]:
        def _quantiles(series: pd.Series) -> dict[str, float]:
            clean = series.dropna()
            if clean.empty:
                return {}
            q = clean.quantile([0.0, 0.05, 0.25, 0.50, 0.75, 0.95, 1.0])
            return {
                "min": round(float(q.loc[0.0]), 3),
                "p05": round(float(q.loc[0.05]), 3),
                "p25": round(float(q.loc[0.25]), 3),
                "median": round(float(q.loc[0.50]), 3),
                "p75": round(float(q.loc[0.75]), 3),
                "p95": round(float(q.loc[0.95]), 3),
                "max": round(float(q.loc[1.0]), 3),
                "mean": round(float(clean.mean()), 3),
            }

        def _top_flags(df_sub: pd.DataFrame) -> dict[str, int]:
            cnt: Counter[str] = Counter()
            for raw in df_sub["quality_flags"].dropna().astype(str):
                for tok in raw.split("|"):
                    if tok and tok != "clean" and not tok.startswith("orientation_corrected:"):
                        cnt[tok] += 1
            return dict(cnt.most_common(20))

        pc_by_ds = {}
        for ds_name, grp in pc_df.groupby("dataset_source"):
            pc_by_ds[str(ds_name)] = {
                "total": int(len(grp)),
                "quality_status": {str(k): int(v) for k, v in grp["quality_status"].value_counts().items()},
                "orientation_status": {str(k): int(v) for k, v in grp["orientation_status"].value_counts().items()},
                "crop_success": int((grp["processed_path"] != "").sum()),
            }

        st_total = len(st_df)
        roi_zone_rates = {
            z: {
                "valid_count": int(st_df[f"{z}_valid"].sum()),
                "success_rate_pct": round(float(st_df[f"{z}_valid"].mean() * 100.0), 2),
            }
            for z in ROI_ZONE_NAMES
        }

        return {
            "elapsed_seconds": round(elapsed, 2),
            "config_thresholds": self.config.to_dict(),
            "personal_color": {
                "total_images": int(len(pc_df)),
                "single_face_detected": int((pc_df["face_count"] == 1).sum()),
                "any_face_detected": int((pc_df["face_count"] >= 1).sum()),
                "no_face": int((pc_df["face_count"] == 0).sum()),
                "multi_face": int((pc_df["face_count"] > 1).sum()),
                "orientation_upright": int((pc_df["orientation_status"] == "upright").sum()),
                "orientation_corrected": int((pc_df["orientation_status"] == "corrected").sum()),
                "orientation_uncertain": int((pc_df["orientation_status"] == "uncertain").sum()),
                "orientation_correction_breakdown": {
                    str(k): int(v)
                    for k, v in pc_df["orientation_correction"].value_counts().items()
                },
                "quality_status": {
                    str(k): int(v) for k, v in pc_df["quality_status"].value_counts().items()
                },
                "quality_by_split": pd.crosstab(
                    pc_df["split"], pc_df["quality_status"]
                ).to_dict(),
                "successful_face_crop": int((pc_df["processed_path"] != "").sum()),
                "failed_face_crop": int((pc_df["processed_path"] == "").sum()),
                "crop_status_breakdown": {
                    str(k): int(v) for k, v in pc_df["crop_status"].value_counts().items()
                },
                "eyes_and_brows_preserved_count": int(pc_df["eyes_and_brows_preserved"].sum()),
                "skin_roi_status_diagnostic": {
                    str(k): int(v) for k, v in pc_df["skin_roi_status"].value_counts().items()
                },
                "by_dataset_source": pc_by_ds,
                "blur_distribution": _quantiles(pc_df["blur_score"]),
                "brightness_distribution": _quantiles(pc_df["brightness"]),
                "face_area_ratio_distribution": _quantiles(pc_df["face_area_ratio"]),
                "major_flag_counts": _top_flags(pc_df),
            },
            "skintone": {
                "total_images": int(st_total),
                "single_face_detected": int((st_df["face_count"] == 1).sum()),
                "no_face": int((st_df["face_count"] == 0).sum()),
                "multi_face": int((st_df["face_count"] > 1).sum()),
                "orientation_upright": int((st_df["orientation_status"] == "upright").sum()),
                "orientation_corrected": int((st_df["orientation_status"] == "corrected").sum()),
                "orientation_uncertain": int((st_df["orientation_status"] == "uncertain").sum()),
                "valid_skin_roi_full": int((st_df["skin_roi_status"] == "VALID").sum()),
                "partial_skin_roi": int((st_df["skin_roi_status"] == "PARTIAL").sum()),
                "usable_skin_roi_total": int(
                    st_df["skin_roi_status"].isin(["VALID", "PARTIAL"]).sum()
                ),
                "invalid_skin_roi": int(
                    (~st_df["skin_roi_status"].isin(["VALID", "PARTIAL"])).sum()
                ),
                "skin_roi_status_breakdown": {
                    str(k): int(v) for k, v in st_df["skin_roi_status"].value_counts().items()
                },
                "per_roi_success_rate": roi_zone_rates,
                "quality_status": {
                    str(k): int(v) for k, v in st_df["quality_status"].value_counts().items()
                },
                "quality_by_split": pd.crosstab(
                    st_df["split"], st_df["quality_status"]
                ).to_dict(),
                "usable_by_class_and_split": pd.crosstab(
                    st_df[st_df["skin_roi_status"].isin(["VALID", "PARTIAL"])]["split"],
                    st_df[st_df["skin_roi_status"].isin(["VALID", "PARTIAL"])]["class"],
                ).to_dict(),
                "blur_distribution": _quantiles(st_df["blur_score"]),
                "brightness_distribution": _quantiles(st_df["brightness"]),
                "face_area_ratio_distribution": _quantiles(st_df["face_area_ratio"]),
                "ita_by_class_median": {
                    str(k): round(float(v), 2)
                    for k, v in st_feat_df.groupby("skin_tone")["ITA"].median().dropna().items()
                },
                "major_flag_counts": _top_flags(st_df),
            },
        }


if __name__ == "__main__":
    runner = Stage2PipelineRunner()
    res = runner.run_all()
    print(json.dumps(res, indent=2, ensure_ascii=False))
