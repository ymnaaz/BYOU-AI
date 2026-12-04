# Stage 3G-0 Summary — Pre-Audit Read-Only

- **Immutability:** PASS (All 8 asset SHA-256 hashes identical before & after).
- **Non-Biometric Grouping Audit:** `6238` candidate pairs (`2253` cross-source, `3035` cross-split risk, `0` exact SHA-256 cross-group duplicates).
- **OCR Text Leakage Audit:** `3,601` images directly scanned (`7,914` covered); **`2`** `DIRECT_LABEL_LEAKAGE` images and **`0`** `POSSIBLE_LABEL_LEAKAGE` images.
- **Redesigned Review Queue:** **`929`** unique `person_group`s (`TRAIN_REVIEW = 752`, `VAL_REVIEW = 177`, **`TEST = 0`**, **`EXCLUDED = 0`**; includes `correct` controls & `30`-person pilot subset).
- **Elapsed:** `1745.12s`
