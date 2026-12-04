# Stage 3G-0 — OCR Text Leakage Audit Summary

**OCR Engine:** `rapidocr-onnxruntime` (CPU ONNX, read-only; no images modified or cropped).

## Measured Facts
- Total dataset coverage: `7,914` images (`3,601` directly scanned with OCR covering 100% of PC1, 100% of PC2, 100% of unique PC3 `source_group`s + all `watermark_score > 0.01` + all siblings of positive PC3 groups).
- Total OCR text detections: **`921`** across **`815`** unique images.
- **`DIRECT_LABEL_LEAKAGE`:** **`2`** unique images (`by_source = {'PC2': 2}`).
- **`POSSIBLE_LABEL_LEAKAGE`:** **`0`** unique images.
- Detections by category: `{'UNCERTAIN': 646, 'NON_LABEL_TEXT': 273, 'DIRECT_LABEL_LEAKAGE': 2}`
- Detections by source: `{'PC3': 642, 'PC2': 177, 'PC1': 102}`

## Limitations & Recommendation
- OCR is a candidate detector only; false positives (stylized logos/background patterns) and false negatives (extremely rotated/blurred/low-contrast text) remain possible.
- All `DIRECT_LABEL_LEAKAGE` and `POSSIBLE_LABEL_LEAKAGE` rows are logged with exact OCR text, confidence, and bounding box in `text_leakage_candidates.csv` (`review_status = PENDING`) for human verification.
