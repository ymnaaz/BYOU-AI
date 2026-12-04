# Stage 2 Report — Face Detection, Orientation Canonicalization, Quality Gate & ROI Extraction

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Stage:** Tahap 2 — Preprocessing Pipeline & Derived Clean Dataset Generation  
**Training Performed:** **NO**  
**Original Dataset Modified / Deleted:** **NO**

---

## 1. Architecture & Task Separation

```text
Original Image (Read-Only in dataset/)
    ↓
FaceDetector (src/preprocessing/face_detector.py — YuNet 5-point landmarks, strict multi-face refusal)
    ↓
OrientationCanonicalizer (src/preprocessing/orientation.py — 4-angle cardinal probe + T-symmetry check)
    ↓
QualityChecker (src/preprocessing/quality_checker.py — configurable PASS / REVIEW / FAIL + artifact flags)
    ↓
    ├── Personal Color Task → FaceCropper (256x256 contextual crop: Face + Eyes + Brows + Hair)
    │                         Saved to: dataset/processed/personal_color/face_crops/
    │
    └── Skin Tone Task      → SkinROIExtractor (4 anatomical zones: Forehead, Left Cheek, Right Cheek, Jaw)
                              Excludes eyes, brows, nose tip, lips, hair, glare & shadows; robust MEDIAN RGB/HSV/Lab/ITA
                              Saved to: dataset/processed/skintone/roi_tiles/ + skin_roi_features.csv
```

All configurable thresholds are centralized in [config.py](file:///d:/Semester%205/IPPL/BYOU-AI/src/preprocessing/config.py).

---

## 2. Quantitative Results Summary

### 2.1 Personal Color (`7,914` images from `personal_color_manifest.csv`)
- **Face Detection:** `7,883` single-face (`99.61%`), `0` no-face (`0.00%`), `31` multi-face (`0.39%` — never silently selected).
- **Orientation Canonicalization:**
  - `upright` (`none`): `4,202` (`53.10%`)
  - `corrected`: **`3,703` (`46.79%`)** — `rotate_90_cw`: `1,552`, `rotate_90_ccw`: `1,531`, `rotate_180`: `620`
  - `uncertain`: `9` (`0.11%` — left unassumed and rejected from cropping)
- **Quality Gate (`PASS` / `REVIEW` / `FAIL`):**
  - `PASS`: `2,612` (`33.00%` — `849` train / `163` val / `166` test `person_group`s)
  - `REVIEW`: `2,777` (`35.09%`) -> **Total Usable (`PASS + REVIEW` with valid crop):** **`5,389` images (`68.09%`, covering `1,423` of `1,484` active `person_group`s)**
  - `FAIL`: `2,525` (`31.91%` — dominated by `2,332` `severe_black_border` from double-rotated PC3 outer frames & dark night backgrounds, `199` `severe_watermark_artifact`, `31` `multi_face`, `12` Stage-1 label conflicts, `9` `orientation_uncertain`)
- **Contextual Face Crop (`256×256`):**
  - Successful crops: **`7,874 / 7,914` (`99.49%`)** (`7,873` verified preserving eyes + eyebrow band + hair context)
  - Failed / refused crops: **`40` (`0.51%`)** (`31` `failed_multi_face` + `9` `failed_orientation_uncertain`)

### 2.2 Skin Tone (`14,278` images from `skintone_manifest.csv`)
- **Face Detection:** `14,265` single-face (`99.91%`), `6` no-face (`0.04%`), `7` multi-face (`0.05%`).
- **Orientation Canonicalization:** `14,266` `upright` (`99.92%`), `2` `corrected`, `10` `uncertain` (`0.07%`).
- **4-Zone Skin ROI Extraction:**
  - `VALID` (`>=2` valid zones & `>=80` clean skin pixels): **`14,221` (`99.60%`)**
  - `PARTIAL` (`1` valid zone): **`18` (`0.13%`)** -> **Total Usable Skin ROI:** **`14,239 / 14,278` (`99.73%`)**
  - `INVALID`: **`39` (`0.27%`)** (`22` `INVALID_NO_SKIN_PIXELS`, `10` `INVALID_ORIENTATION`, `7` `INVALID_MULTI_FACE`)
  - **Per-Zone Success Rates:**
    - `jaw`: `14,093 / 14,278` (**`98.70%`**)
    - `left_cheek`: `14,090 / 14,278` (**`98.68%`**)
    - `forehead`: `14,066 / 14,278` (**`98.52%`**)
    - `right_cheek`: `13,452 / 14,278` (**`94.21%`** — lower due to left-facing profile poses in *Brazilian Faces* naturally occluding the far cheek)
  - **Physical Monotonicity Check (Median ITA by Target Class):**
    - `Light` (MST 1–3): **`+16.21°`**
    - `Medium` (MST 4–7): **`-8.84°`**
    - `Deep` (MST 8–10): **`-83.23°`** (`146 / 146` Deep samples preserved 100% across `train=104`, `val=21`, `test=21`)

---

## 3. Output Artifacts & Visual Validation Boards

- **Manifests:**
  - [personal_color_preprocessing_manifest.csv](file:///d:/Semester%205/IPPL/BYOU-AI/dataset/manifests/personal_color_preprocessing_manifest.csv) (`7,914` rows)
  - [skintone_preprocessing_manifest.csv](file:///d:/Semester%205/IPPL/BYOU-AI/dataset/manifests/skintone_preprocessing_manifest.csv) (`14,278` rows)
  - [preprocessing_manifest.csv](file:///d:/Semester%205/IPPL/BYOU-AI/dataset/manifests/preprocessing_manifest.csv) (`22,192` unified rows)
- **Extracted Skin Features:**
  - `dataset/processed/skintone/skin_roi_features.csv` (`14,278` rows)
  - `dataset/processed/personal_color/skin_roi_audit_features.csv` (`7,914` rows)
- **Visual Samples (`reports/preprocessing_samples/`):**
  1. [01_normal_image_pipeline.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/01_normal_image_pipeline.jpg)
  2. [02_rotated_before_after.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/02_rotated_before_after.jpg)
  3. [03_personal_color_face_crops_grid.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/03_personal_color_face_crops_grid.jpg)
  4. [04_skintone_4zone_roi_extraction.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/04_skintone_4zone_roi_extraction.jpg)
  5. [05_watermark_detected_samples.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/05_watermark_detected_samples.jpg)
  6. [06_black_border_samples.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/06_black_border_samples.jpg)
  7. [07_multi_face_rejected_samples.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/07_multi_face_rejected_samples.jpg)
  8. [08_low_quality_blur_exposure_samples.jpg](file:///d:/Semester%205/IPPL/BYOU-AI/reports/preprocessing_samples/08_low_quality_blur_exposure_samples.jpg)
