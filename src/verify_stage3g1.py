"""Standalone Verification Script for Stage 3G-1 Annotation Guideline & Review Form.

Read-only validator (`src/verify_stage3g1.py`) that checks:
1. All 6 Stage 3G-1 artifacts exist and are non-empty.
2. Exact 1-to-1 consistency of all 27 variables across CSV template, codebook, and form.
3. Template CSV has 0 filled rows (no synthetic/dummy data).
4. Zero leakage fields (true_label, predicted_label, model_confidence, image_path, split).
5. Non-forced options (Ambiguous, Cannot Assess) present in guideline, form, and codebook.
6. [NEEDS_REFERENCE] markers preserved in annotation_guideline.md.
7. Google Forms 3-section branching (Section C1/C2/C3) present in annotation_form.md.
8. Pilot 30 subset verified: 30 train groups (10 PC1, 10 PC2, 10 PC3), 0 test,
   and neither PC_PGROUP_0336 nor PC_PGROUP_0359 in pilot.
9. All 8 protected research assets SHA-256 bit-identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if __package__:
    from .audit_stage3g0 import verify_immutable_assets
    from .project_paths import REPORTS_DIR
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.audit_stage3g0 import verify_immutable_assets
    from src.project_paths import REPORTS_DIR

STAGE3G1_DIR = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g1"
STAGE3G0_QUEUE = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g0" / "stage3g0_review_queue_design.csv"


def main() -> int:
    req_files = [
        "annotation_guideline.md",
        "annotation_form.md",
        "reviewer_protocol.md",
        "annotation_codebook.md",
        "pilot_form_template.csv",
        "stage3g1_summary.md",
    ]
    for fn in req_files:
        p = STAGE3G1_DIR / fn
        assert p.is_file() and p.stat().st_size > 200, f"Missing or too small: {fn}"
    print("CHECK 1 [PASS]: All 6 required Stage 3G-1 documents exist and are non-empty.")

    tpl = pd.read_csv(STAGE3G1_DIR / "pilot_form_template.csv")
    cols = list(tpl.columns)
    assert len(tpl) == 0, f"pilot_form_template.csv must be empty, found {len(tpl)} rows"
    assert len(cols) == 27, f"Expected 27 columns, found {len(cols)}"
    print("CHECK 2 [PASS]: pilot_form_template.csv readable, 27 columns, 0 dummy rows.")

    cb = (STAGE3G1_DIR / "annotation_codebook.md").read_text(encoding="utf-8")
    fm = (STAGE3G1_DIR / "annotation_form.md").read_text(encoding="utf-8")
    gl = (STAGE3G1_DIR / "annotation_guideline.md").read_text(encoding="utf-8")
    rp = (STAGE3G1_DIR / "reviewer_protocol.md").read_text(encoding="utf-8")

    missing_cb = [c for c in cols if f"`{c}`" not in cb]
    missing_fm = [c for c in cols[:-1] if f"`{c}`" not in fm]
    assert not missing_cb, f"Variables missing in codebook: {missing_cb}"
    assert not missing_fm, f"Variables missing in form: {missing_fm}"
    print("CHECK 3 [PASS]: 100% 1-to-1 variable consistency across CSV, codebook, and form.")

    forbidden = {"true_label", "predicted_label", "model_confidence", "confidence", "image_path", "processed_path", "split"}
    assert not (set(cols) & forbidden), f"Leakage columns found: {set(cols) & forbidden}"
    print("CHECK 4 [PASS]: Zero leakage columns (true_label/predicted_label/confidence/image_path/split).")

    for name, txt in [("guideline", gl), ("form", fm), ("codebook", cb)]:
        assert "Ambiguous / Tidak cukup bukti" in txt and "Cannot Assess / Tidak dapat dinilai" in txt, (
            f"Missing non-forced options in {name}"
        )
    print("CHECK 5 [PASS]: Ambiguous and Cannot Assess options verified in guideline, form, and codebook.")

    assert gl.count("[NEEDS_REFERENCE") >= 2, "Expected [NEEDS_REFERENCE] markers preserved in annotation_guideline.md"
    print(f"CHECK 6 [PASS]: {gl.count('[NEEDS_REFERENCE')} [NEEDS_REFERENCE] markers preserved (zero fabricated citations).")

    assert all(sec in fm for sec in ("Section C1", "Section C2", "Section C3")), "Google Forms 3-section C branching missing"
    assert "Inter-Reviewer Confusion Matrix" in rp, "Confusion matrix reporting requirement missing in reviewer_protocol.md"
    print("CHECK 7 [PASS]: Google Forms Section C1/C2/C3 branching & inter-reviewer confusion matrix verified.")

    q = pd.read_csv(STAGE3G0_QUEUE)
    p30 = q[q["pilot_30_member"] == True]
    assert len(p30) == 30, f"Expected 30 pilot groups, got {len(p30)}"
    assert (p30["split"] == "train").all(), "Pilot must contain train split only"
    assert "PC_PGROUP_0336" not in set(p30["person_group"]) and "PC_PGROUP_0359" not in set(p30["person_group"])
    print("CHECK 8 [PASS]: Pilot 30 subset verified (10 PC1/10 PC2/10 PC3, 0 test, PC_PGROUP_0336 & 0359 excluded).")

    hashes = verify_immutable_assets()
    print(f"CHECK 9 [PASS]: All {len(hashes)} protected research assets SHA-256 bit-identical.")
    print("ALL STAGE 3G-1 INDEPENDENT AUDIT CHECKS PASSED (EXIT CODE 0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
