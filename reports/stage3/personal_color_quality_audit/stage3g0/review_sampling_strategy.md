# Stage 3G-0 — Redesigned Human Review Sampling & Blinding Strategy

## Flaws Fixed from Stage 3F (`580` List)
1. Added **`TRAIN_REVIEW`** cohort (`0` in Stage 3F → now prioritized).
2. **Removed `test` split completely (`0` rows)** from relabeling queue.
3. **Removed Stage 1 `excluded` rows (`0` rows)**.
4. Switched unit from raw image copies to **unique `person_group`** (1 canonical sharpest image per person).
5. Added **`correct_high_confidence`** and **`correct_low_confidence`** control samples in `VAL_REVIEW`.
6. Replaced masking `if/elif` waterfall with **transparent multi-label boolean flags**.

## Queue Composition (`stage3g0_review_queue_design.csv`)
- Total unique `person_group`s: **`929`**
- By cohort: `{'TRAIN_REVIEW': 752, 'VAL_REVIEW': 177}` (`TEST = 0`, `EXCLUDED = 0`)
- By source: `{'PC3': 596, 'PC1': 169, 'PC2': 164}`
- By priority: `{'P1_CRITICAL': 744, 'P3_STRATIFIED_CONTROL': 100, 'P2_HIGH': 85}`
- Validation control quadrants: `{'UNSCORED_TRAIN': 752, 'correct_high_confidence': 77, 'incorrect_high_confidence': 71, 'incorrect_low_confidence': 14, 'incorrect_mid_confidence': 10, 'correct_mid_confidence': 4, 'correct_low_confidence': 1}`
- Pilot calibration subset (`pilot_30_member = True`): **`30`** unique `person_group`s (`10` PC1, `10` PC2, `10` PC3 from `TRAIN_REVIEW`).

## Blinding Protocol (Anti-Confirmation-Bias)
- **Shown to reviewer:** `blinded_review_id` (`REV_0001..`), canonical image, basic quality checklist.
- **Hidden during independent review:** `true_label`, Stage 3B `predicted_label`, `confidence`, `split`, `val_quadrant`, and any OCR-detected label text.
