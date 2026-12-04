# Stage 3G-0 — Test Set Protection Plan

1. **Zero Test Rows in Relabeling Queue:** Verified `test_rows_in_queue = 0` in `stage3g0_review_queue_design.csv`.
2. **Legacy Benchmark Preservation:** Original `test` split in Stage 1/2 manifests remains immutable (`test_legacy_source`) so Stage 3B (`0.6445`), Stage 3D (`0.6356`), and Stage 3E (`0.5822`) remain permanently comparable.
3. **Audit-Only Visibility:** Test-set OCR text leakage or cross-split grouping candidates may be *documented* for transparency, but **never** used to tune hyperparameters, select models, or edit training labels.
4. **Future Verified Test Set:** If label verification of a test benchmark is desired later, it must be constructed via blinded stratified sampling (NOT from Stage 3B errors) or newly collected independent portraits, stored as a versioned overlay (`test_verified_gold`).
