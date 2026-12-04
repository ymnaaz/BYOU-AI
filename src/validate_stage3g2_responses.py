"""Stage 3G-2 Phase 2 — Reviewer Response Validator (`src/validate_stage3g2_responses.py`).

Validates `reviewer_a/annotations.csv` and `reviewer_b/annotations.csv` strictly against:
- `stage3g1/annotation_codebook.md` (exact 27 columns, allowed values, conditional/missing rules)
- `stage3g2/coordinator/anonymous_id_mapping.csv` (exact 30 pilot anonymous IDs)
- Protected research asset immutability (8 SHA-256 hashes)

Status reporting:
- `PASS`: Both reviewers have 30/30 valid, codebook-compliant responses ready for Phase 2 analysis.
- `NOT READY`: One or both annotation files are empty or incomplete (WAITING FOR HUMAN ANNOTATION).
- `FAIL`: Schema violation, invalid category values, duplicate/unknown IDs, or broken conditional rules.
- `WARNING`: Minor non-blocking issues (e.g., optional notes missing on borderline cases).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __package__:
    from .audit_stage3g0 import verify_immutable_assets
    from .project_paths import REPORTS_DIR
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.audit_stage3g0 import verify_immutable_assets
    from src.project_paths import REPORTS_DIR

STAGE3G2_DIR = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g2"
MAPPING_CSV = STAGE3G2_DIR / "coordinator" / "anonymous_id_mapping.csv"

EXPECTED_COLUMNS = [
    "reviewer_id",
    "review_id",
    "annotation_date",
    "dataset_source_visible",
    "section_a_notes",
    "face_clarity",
    "lighting_adequacy",
    "filter_color_shift",
    "makeup_strength",
    "visual_usability",
    "multiple_faces",
    "text_present",
    "text_types",
    "text_label_leakage_risk",
    "text_language",
    "observed_text_transcript",
    "leakage_flag_action",
    "personal_color_category",
    "observed_color_dimensions",
    "visual_evidence_notes",
    "difficulty_factors",
    "difficulty_notes",
    "confidence_score",
    "confidence_reason",
    "final_decision",
    "final_decision_reason",
    "adjudication_status",
]

ALLOWED_SINGLE: dict[str, set[str]] = {
    "dataset_source_visible": {"HIDDEN_BLINDED", "PC1", "PC2", "PC3"},
    "face_clarity": {"Sangat jelas", "Cukup jelas", "Kurang jelas", "Tidak terlihat"},
    "lighting_adequacy": {"Memadai", "Terlalu terang", "Terlalu gelap", "Tidak merata", "Tidak dapat dinilai"},
    "filter_color_shift": {"Tidak terlihat", "Kemungkinan ada", "Terlihat jelas", "Tidak dapat dipastikan"},
    "makeup_strength": {"Tidak ada/tidak terlihat", "Ringan", "Cukup kuat", "Sangat kuat", "Tidak dapat dipastikan"},
    "visual_usability": {"Layak", "Layak dengan catatan", "Tidak layak", "Tidak dapat dipastikan"},
    "multiple_faces": {"Tidak", "Ya"},
    "text_present": {"Tidak ada", "Ada"},
    "text_label_leakage_risk": {"Ya", "Tidak", "Tidak dapat dipastikan", "NA"},
    "leakage_flag_action": {"NONE", "FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE"},
    "personal_color_category": {
        "Spring",
        "Summer",
        "Autumn",
        "Winter",
        "Ambiguous / Tidak cukup bukti",
        "Cannot Assess / Tidak dapat dinilai",
    },
    "confidence_score": {"1", "2", "3", "4", "5"},
    "final_decision": {"Accept", "Needs Review", "Reject", "Cannot Assess"},
}

ALLOWED_MULTI: dict[str, set[str]] = {
    "text_types": {
        "Nama kategori Personal Color",
        "Deskripsi warna/musim",
        "Watermark",
        "Teks dekoratif",
        "Teks lainnya",
        "Tidak dapat dipastikan",
        "NA",
    },
    "text_language": {"Latin/Inggris", "Korea/Hangul", "Bahasa lain", "Tidak dapat dikenali", "NA"},
    "observed_color_dimensions": {
        "Temperature: Warm-leaning",
        "Temperature: Cool-leaning",
        "Temperature: Unclear",
        "Value: Light",
        "Value: Medium",
        "Value: Deep",
        "Chroma: Clear/Bright",
        "Chroma: Muted/Soft",
        "Contrast: High",
        "Contrast: Low-Medium",
        "Cannot determine from photo",
    },
    "difficulty_factors": {
        "Tidak ada kendala berarti",
        "Pencahayaan/white balance tidak netral",
        "Makeup/kontur/lipstik kuat",
        "Filter/color grading",
        "Rambut diwarnai/bleaching",
        "Batas antar dua musim sangat tipis",
        "Resolusi/blur/kompresi",
        "Teks bocoran label mengganggu objektivitas",
        "Lainnya",
    },
}


def _norm_str(val: Any) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def validate_one_reviewer(
    csv_path: Path, expected_rev_id: str, expected_ids: set[str]
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if not csv_path.is_file():
        return {
            "reviewer": expected_rev_id,
            "status": "FAIL",
            "row_count": 0,
            "errors": [f"Missing file: {csv_path}"],
            "warnings": [],
        }

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if list(df.columns) != EXPECTED_COLUMNS:
        errors.append(f"Column mismatch: got {len(df.columns)} cols, expected exact 27 codebook cols.")
        return {
            "reviewer": expected_rev_id,
            "status": "FAIL",
            "row_count": int(len(df)),
            "errors": errors,
            "warnings": warnings,
        }

    n = len(df)
    if n == 0:
        return {
            "reviewer": expected_rev_id,
            "status": "NOT READY",
            "reviewer_progress": "NOT_STARTED",
            "row_count": 0,
            "valid_ids": set(),
            "errors": [],
            "warnings": ["File has 0 responses (NOT_STARTED — awaiting human annotation)."],
        }

    # Check IDs: missing, duplicate, unknown
    ids = [_norm_str(x) for x in df["review_id"].tolist()]
    id_set = set(ids)
    dups = sorted({x for x in ids if ids.count(x) > 1})
    unknown = sorted(id_set - expected_ids)
    missing = sorted(expected_ids - id_set)

    if dups:
        errors.append(f"Duplicate review_id(s): {dups}")
    if unknown:
        errors.append(f"Unknown review_id(s) not in pilot 30: {unknown}")
    if missing:
        warnings.append(f"Missing {len(missing)} pilot review_id(s): {missing[:5]}{'...' if len(missing) > 5 else ''}")

    # Row-by-row codebook & conditional validation
    for i, r in df.iterrows():
        rid = _norm_str(r["review_id"]) or f"row_{i}"
        if _norm_str(r["reviewer_id"]) != expected_rev_id:
            errors.append(f"[{rid}] reviewer_id='{_norm_str(r['reviewer_id'])}' != '{expected_rev_id}'")
        if not _norm_str(r["annotation_date"]):
            errors.append(f"[{rid}] annotation_date is empty")
        if _norm_str(r["adjudication_status"]) != "":
            warnings.append(f"[{rid}] adjudication_status should be blank during independent review")

        # Single-choice checks
        for col, allowed in ALLOWED_SINGLE.items():
            v = _norm_str(r[col])
            if v not in allowed:
                errors.append(f"[{rid}] Invalid {col}='{v}'")

        # Multi-choice checks
        for col, allowed in ALLOWED_MULTI.items():
            raw_v = _norm_str(r[col])
            if col == "difficulty_factors" and raw_v == "":
                continue
            parts = [p.strip() for p in raw_v.split(";") if p.strip()]
            if not parts:
                errors.append(f"[{rid}] Empty required multi-select {col}")
            bad = [p for p in parts if p not in allowed]
            if bad:
                errors.append(f"[{rid}] Invalid {col} token(s): {bad}")
            if col == "difficulty_factors" and "Tidak ada kendala berarti" in parts and len(parts) > 1:
                errors.append(f"[{rid}] Rule #6 violation: 'Tidak ada kendala berarti' combined with other difficulty_factors")

        # Required free-text checks
        for req_txt in ("visual_evidence_notes", "confidence_reason", "final_decision_reason"):
            if not _norm_str(r[req_txt]):
                errors.append(f"[{rid}] Required text field '{req_txt}' is empty")

        # Conditional rules #1-#5
        tp = _norm_str(r["text_present"])
        tlr = _norm_str(r["text_label_leakage_risk"])
        lfa = _norm_str(r["leakage_flag_action"])
        if tp == "Tidak ada":
            for c_col in ("text_types", "text_label_leakage_risk", "text_language", "observed_text_transcript"):
                if _norm_str(r[c_col]) != "NA":
                    errors.append(f"[{rid}] Rule #1 violation: text_present='Tidak ada' requires {c_col}='NA'")
            if lfa != "NONE":
                errors.append(f"[{rid}] Rule #1 violation: text_present='Tidak ada' requires leakage_flag_action='NONE'")
        elif tp == "Ada":
            if tlr in ("Ya", "Tidak dapat dipastikan") and lfa != "FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE":
                errors.append(f"[{rid}] Rule #2 violation: leakage risk '{tlr}' requires FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE")
            if not _norm_str(r["observed_text_transcript"]):
                errors.append(f"[{rid}] text_present='Ada' requires observed_text_transcript (or UNREADABLE)")

        if _norm_str(r["visual_usability"]) == "Tidak layak" and _norm_str(r["final_decision"]) == "Accept":
            errors.append(f"[{rid}] Rule #3 violation: visual_usability='Tidak layak' cannot have final_decision='Accept'")
        if _norm_str(r["personal_color_category"]) == "Cannot Assess / Tidak dapat dinilai" and _norm_str(r["final_decision"]) not in ("Cannot Assess", "Reject"):
            errors.append(f"[{rid}] Rule #4 violation: Cannot Assess category requires final_decision in {{Cannot Assess, Reject}}")
        if _norm_str(r["personal_color_category"]) == "Ambiguous / Tidak cukup bukti":
            if _norm_str(r["final_decision"]) not in ("Needs Review", "Cannot Assess"):
                errors.append(f"[{rid}] Rule #5 violation: Ambiguous category requires final_decision in {{Needs Review, Cannot Assess}}")
            if not _norm_str(r["difficulty_notes"]):
                errors.append(f"[{rid}] Rule #5 violation: Ambiguous category requires difficulty_notes")

    if errors:
        status = "FAIL"
        prog = "NEEDS_CORRECTION"
    elif missing:
        status = "NOT READY"
        prog = "SUBMITTED"
    else:
        status = "PASS" if not warnings else "WARNING"
        prog = "VALIDATED"

    return {
        "reviewer": expected_rev_id,
        "status": status,
        "reviewer_progress": prog,
        "row_count": int(n),
        "valid_ids": id_set & expected_ids,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    # 1. Verify protected research asset immutability
    hashes = verify_immutable_assets()
    print(f"IMMUTABILITY [PASS]: All {len(hashes)} protected assets SHA-256 bit-identical.")

    # 2. Load expected 30 pilot IDs
    m = pd.read_csv(MAPPING_CSV)
    expected_ids = set(m["blinded_review_id"].astype(str).tolist())
    assert len(expected_ids) == 30, f"Expected 30 pilot IDs, found {len(expected_ids)}"

    res_a = validate_one_reviewer(STAGE3G2_DIR / "reviewer_a" / "annotations.csv", "REV_A", expected_ids)
    res_b = validate_one_reviewer(STAGE3G2_DIR / "reviewer_b" / "annotations.csv", "REV_B", expected_ids)

    for res in (res_a, res_b):
        print(
            f"REVIEWER {res['reviewer']} [{res['status']}]: rows={res['row_count']}/30, "
            f"progress={res.get('reviewer_progress', 'UNKNOWN')}, errors={len(res['errors'])}, warnings={len(res['warnings'])}"
        )
        for e in res["errors"][:10]:
            print(f"  ERROR: {e}")
        for w in res["warnings"][:5]:
            print(f"  WARN:  {w}")

    # 3. Cross-reviewer readiness decision
    if res_a["status"] == "FAIL" or res_b["status"] == "FAIL":
        overall = "FAIL"
        exit_code = 1
    elif res_a["row_count"] == 0 and res_b["row_count"] == 0:
        overall = "NOT READY — WAITING FOR HUMAN ANNOTATION (0/60 responses)"
        exit_code = 0
    elif res_a["status"] == "NOT READY" or res_b["status"] == "NOT READY":
        overall = f"NOT READY — PARTIALLY COMPLETED ({res_a['row_count'] + res_b['row_count']}/60 responses)"
        exit_code = 0
    else:
        shared = len(res_a["valid_ids"] & res_b["valid_ids"])
        if shared == 30:
            overall = "PASS — READY FOR PHASE 2 AGREEMENT ANALYSIS (60/60 responses validated)"
            exit_code = 0
        else:
            overall = f"FAIL — Cross-reviewer overlap mismatch ({shared}/30)"
            exit_code = 1

    print(f"OVERALL STAGE 3G-2 PHASE 2 READINESS: {overall}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
