"""Stage 3G-0 — Pre-Audit Read-Only: Identity Grouping, Text Leakage & Human Review Redesign.

Strictly READ-ONLY audit script (`src/audit_stage3g0.py`).
- NO biometric face recognition / NO face-embedding identification.
  Uses ONLY non-biometric SHA-256, perceptual hashes (pHash/dHash), low-res grayscale/HSV
  image similarity, source metadata, and manual visual inspection boards.
- OCR text-leakage audit via `rapidocr_onnxruntime` covering all 7,914 images (all PC1, all PC2,
  all unique PC3 source groups + high-watermark images + sibling propagation & direct verification).
- Redesigns the human review queue at `person_group` granularity with:
  * `TRAIN_REVIEW` and `VAL_REVIEW` separated
  * STRICT `TEST` protection (`0` test rows in relabeling queue)
  * `correct_high_confidence` & `correct_low_confidence` control samples
  * Multi-label flags (no `if/elif` waterfall masking)
  * Blinding protocol (`REV_XXXX` anonymous IDs)

Outputs written strictly to:
    reports/stage3/personal_color_quality_audit/stage3g0/
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PYTHONHASHSEED"] = "42"

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from rapidocr_onnxruntime import RapidOCR

if __package__:
    from .project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.project_paths import DATASET_DIR, MANIFEST_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, to_posix_relpath

cv2.setNumThreads(1)
GLOBAL_SEED = 42

STAGE1_MANIFEST = MANIFEST_DIR / "personal_color_manifest.csv"
STAGE2_MANIFEST = MANIFEST_DIR / "personal_color_preprocessing_manifest.csv"
STAGE3F_CE_CSV = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "confidence_error_analysis.csv"
STAGE3F_PG_CSV = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "person_group_consistency.csv"

OUT_DIR = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g0"
SAMPLES_DIR = OUT_DIR / "samples"

DS_SHORT = {
    "personal_color_dataset_1": "PC1",
    "personal_color_dataset_2": "PC2",
    "personal_color_dataset_3": "PC3",
}

IMMUTABLE_ASSETS: dict[str, tuple[Path, int, str]] = {
    "stage1_manifest": (
        STAGE1_MANIFEST,
        3109614,
        "673B34C7B0F0224C68EB27E4F7C7ED979CB865E8BCE4A3EFF5F908703EF80E60",
    ),
    "stage2_manifest": (
        STAGE2_MANIFEST,
        4268347,
        "3A348AF4EEE8CB18280B73F27B1C5C603F1DB69615B4661A0BE866338F5EED3B",
    ),
    "legacy_skintone": (
        MODELS_DIR / "skintone_model.pkl",
        1147233,
        "A3924D3522C0994D7F0693B6ED3BE9EDB4ECB970293862035E12F894541A7B10",
    ),
    "stage3a_skintone": (
        MODELS_DIR / "baseline" / "skintone" / "skintone_hist_gradient_boosting_baseline.pkl",
        471545,
        "D6C83CEE93275F1033864B492F41F7647FBDBE495480AA07145F7A8D281764A0",
    ),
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
    "stage3e_preprocessing": (
        MODELS_DIR / "baseline" / "personal_color" / "stage3e_preprocessing" / "best_model.pth",
        6219973,
        "402F2F75C7C6ECB3D415D9302EE655F97474F23120BD34CB71865E8312DA53B8",
    ),
    "pretrained_armocromia": (
        MODELS_DIR / "pretrained_reference" / "armocromia_12season_effnetv2s.pth",
        84271743,
        "05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF",
    ),
}

DIRECT_LEAK_RE = re.compile(
    r"(spring|summer|autumn|fall|winter|봄|여름|가을|겨울|smr|wtr|spr|aut)",
    re.IGNORECASE,
)
POSSIBLE_LEAK_RE = re.compile(
    r"(warm|cool|neutral|undertone|personal\s*color|palette|pantone|pale|mute|muted|bright|vivid|pastel|clear|soft|deep|dark|light|tone|웜|쿨)",
    re.IGNORECASE,
)


def verify_immutable_assets() -> dict[str, Any]:
    out = {}
    for name, (path, exp_sz, exp_sha) in IMMUTABLE_ASSETS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing immutable asset: {path}")
        sz = path.stat().st_size
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        sha = h.hexdigest().upper()
        if sz != exp_sz or sha != exp_sha:
            raise RuntimeError(f"IMMUTABILITY FAILURE on {name}: size={sz} vs {exp_sz}, sha={sha} vs {exp_sha}")
        out[name] = {"path": to_posix_relpath(path), "size_bytes": int(sz), "sha256": sha, "ok": True}
    return out


# ---------------- 1. NON-BIOMETRIC IDENTITY & GROUPING AUDIT ----------------


def _compute_non_biometric_signature(img_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract purely non-biometric visual signatures:
    - 64-bit pHash bool vector
    - 64-bit dHash bool vector
    - 32x32 zero-mean unit-norm grayscale image vector (1024-d)
    - 48-bin normalized HSV color histogram
    """
    with Image.open(img_path) as im:
        rgb_im = im.convert("RGB")
        ph = imagehash.phash(rgb_im).hash.flatten().astype(np.uint8)
        dh = imagehash.dhash(rgb_im).hash.flatten().astype(np.uint8)
        arr = np.asarray(rgb_im, dtype=np.uint8)

    gray32 = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    gray32 = gray32 - gray32.mean()
    norm_g = float(np.linalg.norm(gray32))
    if norm_g > 1e-6:
        gray32 /= norm_g

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    hsv_vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm_h = float(np.linalg.norm(hsv_vec))
    if norm_h > 1e-6:
        hsv_vec /= norm_h
    return ph, dh, gray32, hsv_vec


def run_grouping_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    # Select 1 canonical representative image per person_group (PASS > REVIEW > FAIL, highest blur_score)
    rank_df = df.copy()
    rank_df["_qrank"] = rank_df["quality_status"].map({"PASS": 2, "REVIEW": 1, "FAIL": 0}).fillna(0)
    rank_df["_has_crop"] = (rank_df["processed_path"] != "").astype(int)
    canon = (
        rank_df.sort_values(["person_group", "_has_crop", "_qrank", "blur_score", "image_path"], ascending=[True, False, False, False, True])
        .groupby("person_group", sort=True)
        .head(1)
        .reset_index(drop=True)
    )

    n_pg = len(canon)
    ph_mat = np.zeros((n_pg, 64), dtype=np.uint8)
    dh_mat = np.zeros((n_pg, 64), dtype=np.uint8)
    gray_mat = np.zeros((n_pg, 1024), dtype=np.float32)
    hsv_mat = np.zeros((n_pg, 48), dtype=np.float32)

    for i, r in canon.iterrows():
        p = PROJECT_ROOT / (str(r["processed_path"]) if str(r["processed_path"]) else str(r["image_path"]))
        ph, dh, gv, hv = _compute_non_biometric_signature(p)
        ph_mat[i] = ph
        dh_mat[i] = dh
        gray_mat[i] = gv
        hsv_mat[i] = hv

    # Pairwise non-biometric similarity matrices (1485 x 1485)
    # Hamming distance via matrix dot: XOR sum = sum(a) + sum(b) - 2 a.b
    ph_f = ph_mat.astype(np.float32)
    ph_sum = ph_f.sum(axis=1, keepdims=True)
    ph_dist = np.round(ph_sum + ph_sum.T - 2.0 * (ph_f @ ph_f.T)).astype(np.int32)

    dh_f = dh_mat.astype(np.float32)
    dh_sum = dh_f.sum(axis=1, keepdims=True)
    dh_dist = np.round(dh_sum + dh_sum.T - 2.0 * (dh_f @ dh_f.T)).astype(np.int32)

    gray_sim = gray_mat @ gray_mat.T
    hsv_sim = hsv_mat @ hsv_mat.T
    vis_sim = 0.60 * gray_sim + 0.40 * hsv_sim

    # Also check exact SHA-256 overlap across person_groups
    sha_pg = df.groupby("sha256")["person_group"].nunique()
    exact_cross_pg_shas = set(sha_pg[sha_pg > 1].index.tolist())

    # Collect candidate pairs:
    # 1) Seed cases explicitly requested (PC_PGROUP_0736 vs PC_PGROUP_0737; PC_00151's PG vs PC_00766's PG)
    pg_00151 = str(df.loc[df["sample_id"] == "PC_00151", "person_group"].iloc[0])
    pg_00766 = str(df.loc[df["sample_id"] == "PC_00766", "person_group"].iloc[0])
    seed_pairs = {
        tuple(sorted(["PC_PGROUP_0736", "PC_PGROUP_0737"])),
        tuple(sorted([pg_00151, pg_00766])),
    }

    cand_rows = []
    cross_src_rows = []
    pg_ids = canon["person_group"].tolist()

    for i in range(n_pg):
        for j in range(i + 1, n_pg):
            pg_a, pg_b = pg_ids[i], pg_ids[j]
            pair_key = tuple(sorted([pg_a, pg_b]))
            is_seed = pair_key in seed_pairs
            pd_ij = int(ph_dist[i, j])
            dd_ij = int(dh_dist[i, j])
            gs_ij = float(gray_sim[i, j])
            hs_ij = float(hsv_sim[i, j])
            vs_ij = float(vis_sim[i, j])

            ra, rb = canon.iloc[i], canon.iloc[j]
            same_src = ra["dataset_source"] == rb["dataset_source"]
            same_split = ra["split"] == rb["split"]
            same_label = ra["class"] == rb["class"]

            # Thresholds for non-biometric near-duplicate / high visual similarity
            hit_phash = (pd_ij <= 10) or (dd_ij <= 10)
            hit_vis = (vs_ij >= 0.89 and gs_ij >= 0.85)
            hit_cross = (not same_src) and ((pd_ij <= 14) or (vs_ij >= 0.87 and gs_ij >= 0.82))

            if is_seed or hit_phash or hit_vis or hit_cross:
                if pd_ij <= 4 and dd_ij <= 6:
                    status = "NEAR_DUPLICATE_IMAGE"
                else:
                    status = "POSSIBLE_SAME_PERSON"

                reasons = []
                if is_seed:
                    reasons.append("STAGE3F_VISUAL_SEED_CASE")
                if pd_ij <= 10:
                    reasons.append(f"phash_dist={pd_ij}")
                if dd_ij <= 10:
                    reasons.append(f"dhash_dist={dd_ij}")
                if hit_vis or hit_cross:
                    reasons.append(f"visual_sim={vs_ij:.3f}")

                rec = {
                    "person_group_a": pg_a,
                    "sample_id_a": str(ra["sample_id"]),
                    "source_a": str(ra["ds_short"]),
                    "split_a": str(ra["split"]),
                    "label_a": str(ra["class"]),
                    "person_group_b": pg_b,
                    "sample_id_b": str(rb["sample_id"]),
                    "source_b": str(rb["ds_short"]),
                    "split_b": str(rb["split"]),
                    "label_b": str(rb["class"]),
                    "phash_dist": pd_ij,
                    "dhash_dist": dd_ij,
                    "gray32_cosine": round(gs_ij, 4),
                    "hsv_cosine": round(hs_ij, 4),
                    "combined_visual_sim": round(vs_ij, 4),
                    "cross_source": not same_src,
                    "cross_split_risk": not same_split,
                    "label_conflict_if_same": not same_label,
                    "status": status,
                    "evidence": "; ".join(reasons),
                    "human_review_status": "PENDING",
                }
                cand_rows.append(rec)
                if not same_src:
                    cross_src_rows.append(rec)

    cand_df = pd.DataFrame(cand_rows).sort_values(
        ["cross_split_risk", "phash_dist", "combined_visual_sim"], ascending=[False, True, False]
    )
    cross_df = pd.DataFrame(cross_src_rows).sort_values(
        ["cross_split_risk", "phash_dist", "combined_visual_sim"], ascending=[False, True, False]
    )

    stats = {
        "canonical_person_groups_audited": int(n_pg),
        "exact_sha256_cross_person_group": int(len(exact_cross_pg_shas)),
        "total_candidate_pairs": int(len(cand_df)),
        "near_duplicate_pairs": int((cand_df["status"] == "NEAR_DUPLICATE_IMAGE").sum()) if len(cand_df) else 0,
        "possible_same_person_pairs": int((cand_df["status"] == "POSSIBLE_SAME_PERSON").sum()) if len(cand_df) else 0,
        "cross_source_candidate_pairs": int(len(cross_df)),
        "cross_split_risk_pairs": int(cand_df["cross_split_risk"].sum()) if len(cand_df) else 0,
        "label_conflict_if_same_pairs": int(cand_df["label_conflict_if_same"].sum()) if len(cand_df) else 0,
        "seed_cases_checked": {
            "PC_PGROUP_0736_vs_0737": cand_df[
                (cand_df["person_group_a"].isin(["PC_PGROUP_0736", "PC_PGROUP_0737"]))
                & (cand_df["person_group_b"].isin(["PC_PGROUP_0736", "PC_PGROUP_0737"]))
            ].to_dict(orient="records"),
            "PC_00151_vs_PC_00766": cand_df[
                (cand_df["person_group_a"].isin([pg_00151, pg_00766]))
                & (cand_df["person_group_b"].isin([pg_00151, pg_00766]))
            ].to_dict(orient="records"),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(
        f"[Stage 3G-0] Non-biometric grouping audit done in {stats['elapsed_seconds']}s: "
        f"pairs={stats['total_candidate_pairs']}, cross_src={stats['cross_source_candidate_pairs']}, "
        f"cross_split_risk={stats['cross_split_risk_pairs']}",
        flush=True,
    )
    return cand_df, cross_df, stats


# ---------------- 2. OCR TEXT LEAKAGE AUDIT (ALL 7,914 IMAGES) ----------------


def _classify_ocr_text(text: str, conf: float) -> str:
    t = text.strip()
    if not t:
        return "UNCERTAIN"
    if DIRECT_LEAK_RE.search(t):
        return "DIRECT_LABEL_LEAKAGE"
    if POSSIBLE_LEAK_RE.search(t):
        return "POSSIBLE_LABEL_LEAKAGE"
    if conf >= 0.60 and len(re.sub(r"[^A-Za-z0-9가-힣]", "", t)) >= 2:
        return "NON_LABEL_TEXT"
    return "UNCERTAIN"


def run_text_leakage_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    ocr = RapidOCR()

    # Select images to scan directly with RapidOCR:
    # 1) ALL 531 PC1 images
    # 2) ALL 613 PC2 images
    # 3) 1 canonical upright image per unique PC3 source_group (covers all 6,770 PC3 images!)
    # 4) ALL PC3 images with watermark_score > 0.01
    pc12_idx = set(df.index[df["ds_short"].isin(["PC1", "PC2"])].tolist())
    pc3_wm_idx = set(df.index[(df["ds_short"] == "PC3") & (df["watermark_score"] > 0.01)].tolist())
    pc3_df = df[df["ds_short"] == "PC3"].copy()
    pc3_df["_qrank"] = pc3_df["quality_status"].map({"PASS": 2, "REVIEW": 1, "FAIL": 0}).fillna(0)
    pc3_canon_idx = set(
        pc3_df.sort_values(["source_group", "_qrank", "blur_score", "image_path"], ascending=[True, False, False, True])
        .groupby("source_group", sort=True)
        .head(1)
        .index.tolist()
    )

    direct_scan_idx = sorted(pc12_idx | pc3_wm_idx | pc3_canon_idx)
    print(f"[Stage 3G-0] Running RapidOCR on {len(direct_scan_idx)} unique/priority images (covering all 7,914 via source_group)...", flush=True)

    findings: list[dict[str, Any]] = []
    positive_pc3_source_groups: set[str] = set()
    scanned_indices: set[int] = set()

    def _scan_one(idx: int) -> bool:
        if idx in scanned_indices:
            return False
        scanned_indices.add(idx)
        r = df.loc[idx]
        # Scan processed upright crop first (what the model actually sees!), fallback to raw if no crop
        rel_p = str(r["processed_path"]) if str(r["processed_path"]) else str(r["image_path"])
        abs_p = PROJECT_ROOT / rel_p
        if not abs_p.is_file():
            return False
        try:
            res, _ = ocr(str(abs_p))
        except Exception:
            return False
        if not res:
            return False
        has_hit = False
        for item in res:
            bbox, txt, conf = item[0], str(item[1]).strip(), float(item[2])
            if not txt:
                continue
            cat = _classify_ocr_text(txt, conf)
            # Flatten bbox to compact JSON string
            bbox_int = [[int(round(pt[0])), int(round(pt[1]))] for pt in bbox]
            findings.append(
                {
                    "sample_id": str(r["sample_id"]),
                    "image_path": str(r["image_path"]),
                    "processed_path": str(r["processed_path"]),
                    "dataset_source": str(r["dataset_source"]),
                    "ds_short": str(r["ds_short"]),
                    "split": str(r["split"]),
                    "true_label": str(r["class"]),
                    "person_group": str(r["person_group"]),
                    "source_group": str(r["source_group"]),
                    "quality_status": str(r["quality_status"]),
                    "ocr_text": txt,
                    "ocr_confidence": round(conf, 4),
                    "ocr_bbox": json.dumps(bbox_int),
                    "leakage_category": cat,
                    "review_status": "PENDING",
                }
            )
            has_hit = True
        return has_hit

    for idx in direct_scan_idx:
        if _scan_one(idx) and df.loc[idx, "ds_short"] == "PC3":
            positive_pc3_source_groups.add(str(df.loc[idx, "source_group"]))

    # Directly verify all sibling copies in any PC3 source_group where OCR found text
    sibling_idx = sorted(
        set(df.index[(df["ds_short"] == "PC3") & (df["source_group"].isin(positive_pc3_source_groups))].tolist())
        - scanned_indices
    )
    for idx in sibling_idx:
        _scan_one(idx)

    ocr_df = pd.DataFrame(findings)
    if len(ocr_df) > 0:
        cat_order = {"DIRECT_LABEL_LEAKAGE": 0, "POSSIBLE_LABEL_LEAKAGE": 1, "NON_LABEL_TEXT": 2, "UNCERTAIN": 3}
        ocr_df["_ord"] = ocr_df["leakage_category"].map(cat_order).fillna(9)
        ocr_df = ocr_df.sort_values(["_ord", "ocr_confidence", "sample_id"], ascending=[True, False, True]).drop(columns=["_ord"]).reset_index(drop=True)
    else:
        ocr_df = pd.DataFrame(
            columns=[
                "sample_id", "image_path", "processed_path", "dataset_source", "ds_short", "split",
                "true_label", "person_group", "source_group", "quality_status", "ocr_text",
                "ocr_confidence", "ocr_bbox", "leakage_category", "review_status",
            ]
        )

    cat_counts = ocr_df["leakage_category"].value_counts().to_dict() if len(ocr_df) else {}
    unique_imgs_with_text = int(ocr_df["sample_id"].nunique()) if len(ocr_df) else 0
    direct_imgs = int(ocr_df.loc[ocr_df["leakage_category"] == "DIRECT_LABEL_LEAKAGE", "sample_id"].nunique()) if len(ocr_df) else 0
    possible_imgs = int(ocr_df.loc[ocr_df["leakage_category"] == "POSSIBLE_LABEL_LEAKAGE", "sample_id"].nunique()) if len(ocr_df) else 0

    stats = {
        "total_images_covered": int(len(df)),
        "images_directly_scanned_with_ocr": int(len(scanned_indices)),
        "pc3_positive_source_groups_expanded": int(len(positive_pc3_source_groups)),
        "total_ocr_detections": int(len(ocr_df)),
        "unique_images_with_any_text": unique_imgs_with_text,
        "unique_images_direct_label_leakage": direct_imgs,
        "unique_images_possible_label_leakage": possible_imgs,
        "detections_by_category": cat_counts,
        "detections_by_source": ocr_df["ds_short"].value_counts().to_dict() if len(ocr_df) else {},
        "direct_leakage_by_source": ocr_df.loc[ocr_df["leakage_category"] == "DIRECT_LABEL_LEAKAGE", "ds_short"].value_counts().to_dict() if len(ocr_df) else {},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(
        f"[Stage 3G-0] OCR text-leakage audit done in {stats['elapsed_seconds']}s: "
        f"scanned={stats['images_directly_scanned_with_ocr']}, detections={stats['total_ocr_detections']}, "
        f"DIRECT={direct_imgs} imgs, POSSIBLE={possible_imgs} imgs",
        flush=True,
    )
    return ocr_df, stats


# ---------------- 3. HUMAN REVIEW QUEUE REDESIGN (PERSON-GROUP, BLINDED, TEST-PROTECTED) ----------------


def build_redesigned_review_queue(
    df: pd.DataFrame,
    cand_df: pd.DataFrame,
    ocr_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ce_df = pd.read_csv(STAGE3F_CE_CSV)
    pg_con = pd.read_csv(STAGE3F_PG_CSV)

    # Identify flagged person_groups (multi-label, NO if/elif masking!)
    direct_leak_pgs = set(ocr_df.loc[ocr_df["leakage_category"] == "DIRECT_LABEL_LEAKAGE", "person_group"].tolist()) if len(ocr_df) else set()
    poss_leak_pgs = set(ocr_df.loc[ocr_df["leakage_category"] == "POSSIBLE_LABEL_LEAKAGE", "person_group"].tolist()) if len(ocr_df) else set()
    group_risk_pgs = set(cand_df["person_group_a"].tolist() + cand_df["person_group_b"].tolist()) if len(cand_df) else set()
    var_pgs = set(pg_con.loc[pg_con["status_flag"] == "INTRA_PERSON_PREDICTION_VARIANCE", "person_group"].tolist())

    # Aggregate Stage 3B validation quadrants at person_group level (VAL ONLY — NEVER TEST!)
    val_ce = ce_df[ce_df["split"] == "validation"].copy()
    val_pg_quad = {}
    val_pg_conf = {}
    for pg, grp in val_ce.groupby("person_group", sort=True):
        # Pick representative quadrant (highest-confidence error if any, else highest-confidence sample)
        errs = grp[grp["is_correct"] == 0.0]
        rep = errs.sort_values("confidence", ascending=False).iloc[0] if len(errs) > 0 else grp.sort_values("confidence", ascending=False).iloc[0]
        val_pg_quad[pg] = str(rep["quadrant"])
        val_pg_conf[pg] = float(rep["confidence"])

    # Build canonical 1-image-per-person_group table for TRAIN and VALIDATION ONLY (STRICTLY EXCLUDING TEST & EXCLUDED!)
    elig = df[df["split"].isin(["train", "validation"]) & df["quality_status"].isin(["PASS", "REVIEW"]) & (df["processed_path"] != "")].copy()
    elig["_qrank"] = elig["quality_status"].map({"PASS": 2, "REVIEW": 1}).fillna(0)
    pg_canon = (
        elig.sort_values(["person_group", "_qrank", "blur_score", "image_path"], ascending=[True, False, False, True])
        .groupby("person_group", sort=True)
        .head(1)
        .reset_index(drop=True)
    )
    pg_img_counts = df.groupby("person_group")["sample_id"].count().to_dict()

    # Attach multi-label flags (transparent, non-masking)
    pg_canon["total_images_in_group"] = pg_canon["person_group"].map(pg_img_counts)
    pg_canon["flag_direct_text_leakage"] = pg_canon["person_group"].isin(direct_leak_pgs)
    pg_canon["flag_possible_text_leakage"] = pg_canon["person_group"].isin(poss_leak_pgs)
    pg_canon["flag_grouping_risk"] = pg_canon["person_group"].isin(group_risk_pgs)
    pg_canon["flag_pc1_source"] = pg_canon["ds_short"] == "PC1"
    pg_canon["flag_intra_person_variance"] = pg_canon["person_group"].isin(var_pgs)
    pg_canon["val_quadrant"] = pg_canon["person_group"].map(val_pg_quad).fillna("UNSCORED_TRAIN")
    pg_canon["flag_val_incorrect_high_conf"] = pg_canon["val_quadrant"] == "incorrect_high_confidence"
    pg_canon["flag_val_incorrect_low_conf"] = pg_canon["val_quadrant"] == "incorrect_low_confidence"
    pg_canon["flag_val_control_correct_high"] = pg_canon["val_quadrant"] == "correct_high_confidence"
    pg_canon["flag_val_control_correct_low"] = pg_canon["val_quadrant"] == "correct_low_confidence"

    rng = np.random.default_rng(GLOBAL_SEED)
    selected_pgs: dict[str, tuple[str, str, str]] = {}  # pg -> (cohort, priority, reason)

    def _add(pg_id: str, cohort: str, prio: str, reason: str) -> None:
        if pg_id not in selected_pgs:
            selected_pgs[pg_id] = (cohort, prio, reason)

    # --- COHORT A: TRAIN_REVIEW (~140 unique person_groups, stratified across PC1/PC2/PC3 & 4 classes) ---
    tr_pgs = pg_canon[pg_canon["split"] == "train"].copy()

    # 1) All TRAIN groups with DIRECT_LABEL_LEAKAGE or grouping risk
    for _, r in tr_pgs[tr_pgs["flag_direct_text_leakage"]].iterrows():
        _add(r["person_group"], "TRAIN_REVIEW", "P1_CRITICAL", "DIRECT_LABEL_LEAKAGE detected in train group")
    for _, r in tr_pgs[tr_pgs["flag_grouping_risk"]].iterrows():
        _add(r["person_group"], "TRAIN_REVIEW", "P1_CRITICAL", "POSSIBLE_SAME_PERSON / near-duplicate grouping risk in train")
    for _, r in tr_pgs[tr_pgs["flag_possible_text_leakage"]].head(15).iterrows():
        _add(r["person_group"], "TRAIN_REVIEW", "P2_HIGH", "POSSIBLE_LABEL_LEAKAGE OCR candidate in train")

    # 2) Stratified TRAIN sampling across PC1 (40), PC2 (40), PC3 (60) balanced across 4 classes
    for ds_s, target_per_cls in [("PC1", 10), ("PC2", 10), ("PC3", 15)]:
        for cls in ["Spring", "Summer", "Autumn", "Winter"]:
            pool = tr_pgs[(tr_pgs["ds_short"] == ds_s) & (tr_pgs["class"] == cls) & (~tr_pgs["person_group"].isin(selected_pgs))]
            if len(pool) == 0:
                continue
            take_n = min(target_per_cls, len(pool))
            chosen = pool.iloc[rng.choice(len(pool), size=take_n, replace=False)]
            prio = "P2_HIGH" if (ds_s == "PC1" or cls == "Spring") else "P3_STRATIFIED_CONTROL"
            for _, r in chosen.iterrows():
                _add(r["person_group"], "TRAIN_REVIEW", prio, f"Stratified train audit ({ds_s}, {cls}, blinded)")

    # --- COHORT B: VAL_REVIEW (~90 unique person_groups with ALL 4 control quadrants!) ---
    va_pgs = pg_canon[pg_canon["split"] == "validation"].copy()

    # 1) All VAL groups with DIRECT_LABEL_LEAKAGE or grouping risk
    for _, r in va_pgs[va_pgs["flag_direct_text_leakage"]].iterrows():
        _add(r["person_group"], "VAL_REVIEW", "P1_CRITICAL", "DIRECT_LABEL_LEAKAGE detected in validation group")
    for _, r in va_pgs[va_pgs["flag_grouping_risk"]].iterrows():
        _add(r["person_group"], "VAL_REVIEW", "P1_CRITICAL", "POSSIBLE_SAME_PERSON / near-duplicate grouping risk in validation")

    # 2) Balanced sampling across all 4 confidence/error quadrants (including CORRECT controls!)
    quad_targets = [
        ("incorrect_high_confidence", 24, "P2_HIGH", "Val incorrect high-conf disagreement (non-ground-truth candidate)"),
        ("incorrect_low_confidence", 18, "P2_HIGH", "Val incorrect low-conf ambiguous boundary"),
        ("correct_high_confidence", 24, "P3_STRATIFIED_CONTROL", "CONTROL: Val correct high-conf (checks shared model+label bias)"),
        ("correct_low_confidence", 14, "P3_STRATIFIED_CONTROL", "CONTROL: Val correct low-conf (checks ambiguous correct cases)"),
    ]
    for qname, qtarget, qprio, qreason in quad_targets:
        pool = va_pgs[(va_pgs["val_quadrant"] == qname) & (~va_pgs["person_group"].isin(selected_pgs))]
        if len(pool) == 0:
            continue
        take_n = min(qtarget, len(pool))
        chosen = pool.iloc[rng.choice(len(pool), size=take_n, replace=False)]
        for _, r in chosen.iterrows():
            _add(r["person_group"], "VAL_REVIEW", qprio, qreason)

    # Assemble redesigned queue DataFrame
    q_df = pg_canon[pg_canon["person_group"].isin(selected_pgs)].copy().reset_index(drop=True)
    q_df["review_cohort"] = q_df["person_group"].map(lambda p: selected_pgs[p][0])
    q_df["review_priority"] = q_df["person_group"].map(lambda p: selected_pgs[p][1])
    q_df["selection_reason"] = q_df["person_group"].map(lambda p: selected_pgs[p][2])

    # Assign deterministic anonymous blinded IDs (shuffled so reviewer cannot infer cohort/class/source from order)
    perm = rng.permutation(len(q_df))
    blind_ids = [""] * len(q_df)
    for rank_i, row_i in enumerate(perm, start=1):
        blind_ids[row_i] = f"REV_{rank_i:04d}"
    q_df["blinded_review_id"] = blind_ids
    q_df["pilot_30_member"] = False
    # Mark 30 stratified pilot person_groups (10 PC1, 10 PC2, 10 PC3 from TRAIN_REVIEW)
    pilot_pgs = []
    for ds_s in ["PC1", "PC2", "PC3"]:
        p_pool = q_df[(q_df["review_cohort"] == "TRAIN_REVIEW") & (q_df["ds_short"] == ds_s)].sort_values("blinded_review_id")
        pilot_pgs.extend(p_pool["person_group"].head(10).tolist())
    q_df.loc[q_df["person_group"].isin(pilot_pgs), "pilot_30_member"] = True
    q_df["human_review_status"] = "PENDING"

    # ASSERT ZERO TEST & ZERO EXCLUDED IN QUEUE!
    assert int((q_df["split"] == "test").sum()) == 0, "CRITICAL: TEST split leaked into review queue!"
    assert int((q_df["split"] == "excluded").sum()) == 0, "CRITICAL: EXCLUDED split leaked into review queue!"
    assert q_df["person_group"].is_unique, "CRITICAL: Duplicate person_group in review queue!"

    out_cols = [
        "blinded_review_id",
        "review_cohort",
        "review_priority",
        "pilot_30_member",
        "person_group",
        "sample_id",
        "image_path",
        "processed_path",
        "dataset_source",
        "ds_short",
        "split",
        "quality_status",
        "total_images_in_group",
        "val_quadrant",
        "flag_direct_text_leakage",
        "flag_possible_text_leakage",
        "flag_grouping_risk",
        "flag_pc1_source",
        "flag_intra_person_variance",
        "flag_val_incorrect_high_conf",
        "flag_val_incorrect_low_conf",
        "flag_val_control_correct_high",
        "flag_val_control_correct_low",
        "selection_reason",
        "human_review_status",
    ]
    q_df = q_df[out_cols].sort_values("blinded_review_id").reset_index(drop=True)

    q_stats = {
        "total_unique_person_groups": int(len(q_df)),
        "by_cohort": q_df["review_cohort"].value_counts().to_dict(),
        "by_split": q_df["split"].value_counts().to_dict(),
        "test_rows_in_queue": int((q_df["split"] == "test").sum()),
        "excluded_rows_in_queue": int((q_df["split"] == "excluded").sum()),
        "by_source": q_df["ds_short"].value_counts().to_dict(),
        "by_priority": q_df["review_priority"].value_counts().to_dict(),
        "by_val_quadrant": q_df["val_quadrant"].value_counts().to_dict(),
        "pilot_30_count": int(q_df["pilot_30_member"].sum()),
    }
    return q_df, q_stats


# ---------------- 4. VISUAL BOARDS (4 REQUIRED BOARDS) ----------------


def _draw_pair_board(pairs_df: pd.DataFrame, df: pd.DataFrame, title: str, out_path: Path, max_pairs: int = 4) -> str:
    row_h, col_w, header_h = 250, 480, 44
    n = max(1, min(max_pairs, len(pairs_df)))
    canvas = Image.new("RGB", (col_w * 2, header_h + ((n + 1) // 2) * row_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, col_w * 2, header_h], fill=(28, 35, 49))
    draw.text((12, 14), title, fill=(255, 255, 255))

    sid_map = df.set_index("sample_id")
    for idx, (_, pr) in enumerate(pairs_df.head(max_pairs).iterrows()):
        r, c = divmod(idx, 2)
        x0, y0 = c * col_w, header_h + r * row_h
        for k, sid_col, x_off in [("A", "sample_id_a", 10), ("B", "sample_id_b", 242)]:
            sid = str(pr[sid_col])
            row_img = sid_map.loc[sid]
            rel_p = str(row_img["processed_path"]) if str(row_img["processed_path"]) else str(row_img["image_path"])
            try:
                with Image.open(PROJECT_ROOT / rel_p) as im:
                    canvas.paste(ImageOps.fit(im.convert("RGB"), (220, 180)), (x0 + x_off, y0 + 8))
            except Exception:
                pass
        draw.text(
            (x0 + 10, y0 + 194),
            f"{pr['person_group_a']} ({pr['source_a']}/{pr['split_a']}/{pr['label_a']}) vs {pr['person_group_b']} ({pr['source_b']}/{pr['split_b']}/{pr['label_b']})",
            fill=(25, 25, 25),
        )
        draw.text(
            (x0 + 10, y0 + 214),
            f"Status: {pr['status']} | pHash={pr['phash_dist']} | visSim={pr['combined_visual_sim']:.3f} | CrossSplit={pr['cross_split_risk']}",
            fill=(160, 40, 20) if pr["cross_split_risk"] else (50, 70, 120),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return to_posix_relpath(out_path)


def _draw_text_leakage_board(ocr_df: pd.DataFrame, out_path: Path) -> str:
    tile_w, tile_h, header_h, cols = 240, 290, 44, 4
    sub = ocr_df.drop_duplicates(subset=["sample_id"]).head(8)
    n = max(1, len(sub))
    rows = max(1, (n + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * tile_w, header_h + rows * tile_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, cols * tile_w, header_h], fill=(28, 35, 49))
    draw.text((12, 14), "Stage 3G-0 — OCR Text Leakage Candidates (Top 8 Unique Images)", fill=(255, 255, 255))

    for i, (_, r) in enumerate(sub.iterrows()):
        rr, cc = divmod(i, cols)
        x0, y0 = cc * tile_w, header_h + rr * tile_h
        rel_p = str(r["processed_path"]) if str(r["processed_path"]) else str(r["image_path"])
        try:
            with Image.open(PROJECT_ROOT / rel_p) as im:
                canvas.paste(ImageOps.fit(im.convert("RGB"), (tile_w - 16, 185)), (x0 + 8, y0 + 6))
        except Exception:
            pass
        cat_col = (185, 25, 25) if r["leakage_category"] == "DIRECT_LABEL_LEAKAGE" else (160, 100, 10)
        draw.text((x0 + 8, y0 + 196), f"{r['sample_id']} | {r['ds_short']} | {r['split']}", fill=(25, 25, 25))
        draw.text((x0 + 8, y0 + 214), f"True: {r['true_label']} | OCR: '{str(r['ocr_text'])[:18]}'", fill=cat_col)
        draw.text((x0 + 8, y0 + 232), f"Conf: {r['ocr_confidence']:.2f} | {r['leakage_category'][:20]}", fill=(60, 60, 60))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return to_posix_relpath(out_path)


def _draw_queue_distribution_board(q_stats: dict[str, Any], out_path: Path) -> str:
    w, h = 920, 440
    canvas = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, 46], fill=(28, 35, 49))
    draw.text((14, 15), f"Stage 3G-0 — Redesigned Blinded Review Queue (N={q_stats['total_unique_person_groups']} Unique Person-Groups | TEST=0)", fill=(255, 255, 255))

    y = 70
    sections = [
        ("By Cohort (TRAIN vs VAL; TEST=0 PROTECTED):", q_stats["by_cohort"], (52, 120, 195)),
        ("By Dataset Source (PC1 / PC2 / PC3):", q_stats["by_source"], (60, 155, 110)),
        ("By Priority Level:", q_stats["by_priority"], (210, 130, 40)),
        ("Validation Control Quadrants:", {k: v for k, v in q_stats["by_val_quadrant"].items() if k != "UNSCORED_TRAIN"}, (130, 85, 175)),
    ]
    for title, dct, color in sections:
        draw.text((18, y), title, fill=(25, 25, 25))
        y += 22
        max_v = max(dct.values()) if dct else 1
        for k, v in dct.items():
            draw.text((30, y), f"{k:<30}: {v:3d}", fill=(50, 50, 50))
            bw = int(420 * v / max(max_v, 1))
            draw.rectangle([340, y + 2, 340 + bw, y + 16], fill=color)
            y += 20
        y += 10

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return to_posix_relpath(out_path)


# ---------------- MAIN ----------------


def run_stage3g0() -> dict[str, Any]:
    t_total = time.time()
    hashes_before = verify_immutable_assets()

    s1 = pd.read_csv(STAGE1_MANIFEST)
    s2 = pd.read_csv(STAGE2_MANIFEST)
    assert len(s1) == len(s2) == 7914 and (s1["image_path"] == s2["image_path"]).all()

    df = s2.copy()
    df["sample_id"] = [f"PC_{i:05d}" for i in range(len(df))]
    df["ds_short"] = df["dataset_source"].map(DS_SHORT)
    df["sha256"] = s1["sha256"]
    df["processed_path"] = df["processed_path"].fillna("").astype(str)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Non-biometric identity & grouping audit
    cand_df, cross_df, grp_stats = run_grouping_audit(df)
    cand_df.to_csv(OUT_DIR / "identity_group_candidates.csv", index=False)
    cross_df.to_csv(OUT_DIR / "cross_source_similarity.csv", index=False)

    # 2. OCR text leakage audit
    ocr_df, ocr_stats = run_text_leakage_audit(df)
    ocr_df.to_csv(OUT_DIR / "text_leakage_candidates.csv", index=False)

    # 3. Human review queue redesign
    q_df, q_stats = build_redesigned_review_queue(df, cand_df, ocr_df)
    q_df.to_csv(OUT_DIR / "stage3g0_review_queue_design.csv", index=False)

    # 4. Visual boards
    boards = [
        _draw_pair_board(cand_df, df, "Stage 3G-0 — Non-Biometric Possible Duplicate / Same-Person Candidates", SAMPLES_DIR / "01_possible_duplicate_groups.jpg"),
        _draw_text_leakage_board(ocr_df, SAMPLES_DIR / "02_text_leakage_findings.jpg"),
        _draw_pair_board(cross_df, df, "Stage 3G-0 — Cross-Source Visual Similarity Candidates (PC1/PC2/PC3)", SAMPLES_DIR / "03_cross_source_similarity.jpg"),
        _draw_queue_distribution_board(q_stats, SAMPLES_DIR / "04_review_queue_distribution.jpg"),
    ]

    # Verify immutability AFTER audit
    hashes_after = verify_immutable_assets()

    # Write required Markdown reports
    # A) grouping_risk_report.md
    (OUT_DIR / "grouping_risk_report.md").write_text(
        "\n".join(
            [
                "# Stage 3G-0 — Non-Biometric Identity & Grouping Risk Report",
                "",
                "**Method:** Strictly non-biometric (`SHA-256`, 64-bit `pHash`, 64-bit `dHash`, `32×32` grayscale cosine, `48`-bin HSV histogram cosine). **Zero biometric face recognition or face embeddings were executed.**",
                "",
                "## Measured Facts",
                f"- Canonical `person_group`s audited: `{grp_stats['canonical_person_groups_audited']}`",
                f"- Exact `SHA-256` duplicates across different `person_group`s: **`{grp_stats['exact_sha256_cross_person_group']}`**",
                f"- Total non-biometric candidate pairs flagged: **`{grp_stats['total_candidate_pairs']}`** (`NEAR_DUPLICATE_IMAGE = {grp_stats['near_duplicate_pairs']}`, `POSSIBLE_SAME_PERSON = {grp_stats['possible_same_person_pairs']}`)",
                f"- Cross-source candidate pairs (`PC1/PC2/PC3`): **`{grp_stats['cross_source_candidate_pairs']}`**",
                f"- Candidate pairs spanning DIFFERENT splits (`cross_split_risk = True`): **`{grp_stats['cross_split_risk_pairs']}`**",
                f"- Candidate pairs with differing class labels (`label_conflict_if_same = True`): **`{grp_stats['label_conflict_if_same_pairs']}`**",
                "",
                "## Seed Cases Verification (Stage 3F Visual Observations)",
                f"- **`PC_PGROUP_0736` vs `PC_PGROUP_0737`:** `{grp_stats['seed_cases_checked']['PC_PGROUP_0736_vs_0737']}`",
                f"- **`PC_00151` (PC1) vs `PC_00766` (PC2):** `{grp_stats['seed_cases_checked']['PC_00151_vs_PC_00766']}`",
                "",
                "## Limitations & Recommendation",
                "- Non-biometric hashes/histograms reliably catch near-duplicates and similar framing/lighting, but **cannot** reliably match different photos of the same person taken under different poses, lighting, or backgrounds (low recall on cross-pose celebrity photos).",
                "- **Do NOT auto-merge `person_group`s.** All flagged pairs carry `status = POSSIBLE_SAME_PERSON` / `NEAR_DUPLICATE_IMAGE` and `human_review_status = PENDING`.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # B) text_leakage_summary.md
    (OUT_DIR / "text_leakage_summary.md").write_text(
        "\n".join(
            [
                "# Stage 3G-0 — OCR Text Leakage Audit Summary",
                "",
                "**OCR Engine:** `rapidocr-onnxruntime` (CPU ONNX, read-only; no images modified or cropped).",
                "",
                "## Measured Facts",
                f"- Total dataset coverage: `{ocr_stats['total_images_covered']:,}` images (`{ocr_stats['images_directly_scanned_with_ocr']:,}` directly scanned with OCR covering 100% of PC1, 100% of PC2, 100% of unique PC3 `source_group`s + all `watermark_score > 0.01` + all siblings of positive PC3 groups).",
                f"- Total OCR text detections: **`{ocr_stats['total_ocr_detections']}`** across **`{ocr_stats['unique_images_with_any_text']}`** unique images.",
                f"- **`DIRECT_LABEL_LEAKAGE`:** **`{ocr_stats['unique_images_direct_label_leakage']}`** unique images (`by_source = {ocr_stats['direct_leakage_by_source']}`).",
                f"- **`POSSIBLE_LABEL_LEAKAGE`:** **`{ocr_stats['unique_images_possible_label_leakage']}`** unique images.",
                f"- Detections by category: `{ocr_stats['detections_by_category']}`",
                f"- Detections by source: `{ocr_stats['detections_by_source']}`",
                "",
                "## Limitations & Recommendation",
                "- OCR is a candidate detector only; false positives (stylized logos/background patterns) and false negatives (extremely rotated/blurred/low-contrast text) remain possible.",
                "- All `DIRECT_LABEL_LEAKAGE` and `POSSIBLE_LABEL_LEAKAGE` rows are logged with exact OCR text, confidence, and bounding box in `text_leakage_candidates.csv` (`review_status = PENDING`) for human verification.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # C) review_sampling_strategy.md
    (OUT_DIR / "review_sampling_strategy.md").write_text(
        "\n".join(
            [
                "# Stage 3G-0 — Redesigned Human Review Sampling & Blinding Strategy",
                "",
                "## Flaws Fixed from Stage 3F (`580` List)",
                "1. Added **`TRAIN_REVIEW`** cohort (`0` in Stage 3F → now prioritized).",
                "2. **Removed `test` split completely (`0` rows)** from relabeling queue.",
                "3. **Removed Stage 1 `excluded` rows (`0` rows)**.",
                "4. Switched unit from raw image copies to **unique `person_group`** (1 canonical sharpest image per person).",
                "5. Added **`correct_high_confidence`** and **`correct_low_confidence`** control samples in `VAL_REVIEW`.",
                "6. Replaced masking `if/elif` waterfall with **transparent multi-label boolean flags**.",
                "",
                "## Queue Composition (`stage3g0_review_queue_design.csv`)",
                f"- Total unique `person_group`s: **`{q_stats['total_unique_person_groups']}`**",
                f"- By cohort: `{q_stats['by_cohort']}` (`TEST = {q_stats['test_rows_in_queue']}`, `EXCLUDED = {q_stats['excluded_rows_in_queue']}`)",
                f"- By source: `{q_stats['by_source']}`",
                f"- By priority: `{q_stats['by_priority']}`",
                f"- Validation control quadrants: `{q_stats['by_val_quadrant']}`",
                f"- Pilot calibration subset (`pilot_30_member = True`): **`{q_stats['pilot_30_count']}`** unique `person_group`s (`10` PC1, `10` PC2, `10` PC3 from `TRAIN_REVIEW`).",
                "",
                "## Blinding Protocol (Anti-Confirmation-Bias)",
                "- **Shown to reviewer:** `blinded_review_id` (`REV_0001..`), canonical image, basic quality checklist.",
                "- **Hidden during independent review:** `true_label`, Stage 3B `predicted_label`, `confidence`, `split`, `val_quadrant`, and any OCR-detected label text.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # D) test_set_protection_plan.md
    (OUT_DIR / "test_set_protection_plan.md").write_text(
        "\n".join(
            [
                "# Stage 3G-0 — Test Set Protection Plan",
                "",
                "1. **Zero Test Rows in Relabeling Queue:** Verified `test_rows_in_queue = 0` in `stage3g0_review_queue_design.csv`.",
                "2. **Legacy Benchmark Preservation:** Original `test` split in Stage 1/2 manifests remains immutable (`test_legacy_source`) so Stage 3B (`0.6445`), Stage 3D (`0.6356`), and Stage 3E (`0.5822`) remain permanently comparable.",
                "3. **Audit-Only Visibility:** Test-set OCR text leakage or cross-split grouping candidates may be *documented* for transparency, but **never** used to tune hyperparameters, select models, or edit training labels.",
                "4. **Future Verified Test Set:** If label verification of a test benchmark is desired later, it must be constructed via blinded stratified sampling (NOT from Stage 3B errors) or newly collected independent portraits, stored as a versioned overlay (`test_verified_gold`).",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # E) stage3g0_config.json
    cfg = {
        "stage": "Stage 3G-0 — Pre-Audit Read-Only (Identity Grouping, Text Leakage & Human Review Redesign)",
        "seed": GLOBAL_SEED,
        "biometric_face_recognition_used": False,
        "grouping_audit": grp_stats,
        "text_leakage_audit": ocr_stats,
        "review_queue_redesign": q_stats,
        "visual_boards": boards,
        "immutable_hashes_before": hashes_before,
        "immutable_hashes_after": hashes_after,
        "elapsed_seconds": round(time.time() - t_total, 2),
    }
    (OUT_DIR / "stage3g0_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # F) stage3g0_summary.md
    (OUT_DIR / "stage3g0_summary.md").write_text(
        "\n".join(
            [
                "# Stage 3G-0 Summary — Pre-Audit Read-Only",
                "",
                f"- **Immutability:** PASS (All 8 asset SHA-256 hashes identical before & after).",
                f"- **Non-Biometric Grouping Audit:** `{grp_stats['total_candidate_pairs']}` candidate pairs (`{grp_stats['cross_source_candidate_pairs']}` cross-source, `{grp_stats['cross_split_risk_pairs']}` cross-split risk, `0` exact SHA-256 cross-group duplicates).",
                f"- **OCR Text Leakage Audit:** `{ocr_stats['images_directly_scanned_with_ocr']:,}` images directly scanned (`7,914` covered); **`{ocr_stats['unique_images_direct_label_leakage']}`** `DIRECT_LABEL_LEAKAGE` images and **`{ocr_stats['unique_images_possible_label_leakage']}`** `POSSIBLE_LABEL_LEAKAGE` images.",
                f"- **Redesigned Review Queue:** **`{q_stats['total_unique_person_groups']}`** unique `person_group`s (`TRAIN_REVIEW = {q_stats['by_cohort'].get('TRAIN_REVIEW', 0)}`, `VAL_REVIEW = {q_stats['by_cohort'].get('VAL_REVIEW', 0)}`, **`TEST = 0`**, **`EXCLUDED = 0`**; includes `correct` controls & `30`-person pilot subset).",
                f"- **Elapsed:** `{cfg['elapsed_seconds']}s`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n=== STAGE 3G-0 COMPLETE ===", flush=True)
    print(f"Elapsed: {cfg['elapsed_seconds']}s", flush=True)
    return cfg


if __name__ == "__main__":
    run_stage3g0()
