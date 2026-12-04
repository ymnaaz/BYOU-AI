# Audit Report — Personal Color Dataset 3 (`dataset/personal color_dataset 3`)

**Stage:** Tahap 1 — Dataset Audit & Technical Foundation  
**Target Directory:** `dataset/personal color_dataset 3`  
**Total Images Audited:** **6,770** (`6,465` in `train/`, `201` in `valid/`, `104` in `test/`)  
**Dataset Modification / Deletion:** **None** (100% non-destructive audit)

---

## 1. File Integrity, Format, Resolution & Class Distribution

| Metric | Value | Notes |
|---|---|---|
| Total image files | **6,770** | Matches `README.roboflow.txt` (`Eyes, skin and hair colors - v1`, CC BY 4.0) |
| Readable / Corrupt | **6,770 readable / 0 corrupt** | Verified via `PIL.Image.verify()` + full RGB decode |
| Format & Color Mode | **JPEG (`RGB`) — 6,770 (100%)** | Uniform `640×640` stretched resolution |
| Non-default EXIF orientation | **0** | EXIF stripped by Roboflow |

### Class Distribution (Folder-Format Spanish Labels -> Canonical Seasons)

| Canonical Season | Folder Label | `train` | `valid` | `test` | Total Images | Share (%) | Root Source Prefixes |
|---|---|---:|---:|---:|---:|---:|---:|
| **Winter** | `Invierno` | 2,586 | 75 | 48 | **2,709** | 40.01% | 409 |
| **Summer** | `Verano` | 1,617 | 62 | 21 | **1,700** | 25.11% | 261 |
| **Autumn** | `Otono` | 1,353 | 42 | 23 | **1,418** | 20.95% | 211 |
| **Spring** | `Primavera` | 909 | 22 | 12 | **943** | 13.93% | 139 |
| **Total** | — | **6,465** | **201** | **104** | **6,770** | **100.00%** | **1,020** |

> [!IMPORTANT]
> **Class Imbalance:** `Winter` (`Invierno`, `40.01%`) has nearly **2.9×** as many images as `Spring` (`Primavera`, `13.93%`). Future training stages must apply class-balanced loss or group-balanced sampling.

---

## 2. Source Grouping Forensics: Resolving the "~2,256 Source Images" Hypothesis

A central objective of Stage 1 was to verify whether Dataset 3 consists of roughly **~2,256 source images** with `3×` augmentation. Our structural and filename forensics reveal a **two-stage Roboflow export hierarchy** that makes the true unique source count **even smaller (`1,020` root sources)**:

### Level A — Why `6,770 / 3 ≈ 2,256.67` Appears at First Glance (Stage-2 Export)
- `README.roboflow.txt` states: *"The dataset includes 6770 images... The following augmentation was applied to create 3 versions of each source image: Randomly crop between 0 and 16 percent of the image."*
- Dividing `6,770 / 3` yields **`2,256.67`** (~2,256 source images).
- However, Roboflow only applies `3×` augmentation to the **`train`** split:
  - `train`: `6,465` images = **`2,155` pre-crop inputs × 3** (`Invierno`: `862×3`, `Verano`: `539×3`, `Otono`: `451×3`, `Primavera`: `303×3`).
  - `valid`: `201` images = **`201` pre-crop inputs × 1** (unaugmented in Export 2).
  - `test`: `104` images = **`104` pre-crop inputs × 1** (unaugmented in Export 2).
  - Exact Stage-2 pre-crop input count = `2,155 + 201 + 104` = **`2,460` intermediate images** (`2,402` distinct `pHash` orientation sub-clusters).

### Level B — Proof of Double Roboflow Augmentation (`1,020` True Root Source Images!)
- Almost every filename ends with **`_png_jpg.rf.<hash>.jpg`** (`6,760` `Captura-de-pantalla-2025-09-..._png_jpg.rf.*` + `10` `IMG_*`).
- Across all `6,770` files, there are **only `1,020` unique root prefixes** (`base_prefix` before `.rf.`):
  - **`713` prefixes** appear **9 times each** (`713 × 9 = 6,417` images = **94.8%** of the entire dataset!).
  - Remaining prefixes appear `7×` (`4`), `5×` (`3`), `3×` (`5`), or `1×` (`295`, mostly placed in `valid`/`test`).
- Visual & `D4` perceptual hash inspection confirms that within each 9-image prefix (e.g., `Captura-de-pantalla-2025-09-05-a-la-s-16-28-05_png_jpg`), the 9 files are **the exact same photograph of the same person**:
  1. **Export 1 (`_png` -> `_jpg`):** Applied `3×` geometric rotation/flip + rotation jitter (`-15°..+15°`), producing ~3 rotated variants (upright, 90° sideways, tilted/inverted with black border triangles).
  2. **Export 2 (`_png_jpg.rf.`):** Re-imported those rotated images, re-split `train`/`valid`/`test`, and applied another `3×` `0–16%` random crop (`3 × 3 = 9` images per root photo)!
- **Critical Split Leakage in Original Dataset 3:** Because Export 2 re-split the intermediate rotated variants, **7 root prefixes** straddled `train/` and `valid/` or `test/` (e.g., `Captura-de-pantalla-2025-09-08-a-la-s-19-02-13_png_jpg` had copies in `train`, `valid`, AND `test` simultaneously!).

---

## 3. Exact & Near-Duplicate Analysis Within Dataset 3

1. **Exact Byte (`SHA-256`) & Exact Pixel (`MD5`) Duplicates:**
   - **`138` redundant exact-byte copies** (`142` exact pairs) exist inside `train/`, caused by Roboflow `0–16%` random crop occasionally sampling `0%` crop twice on the same intermediate image.
2. **Cross-Timestamp Duplicate Screenshots (`5` Verified Same-Person Pairs Across Different `Captura-de-pantalla` Timestamps):**
   - The dataset creator captured screenshots of several identical source photos at different times, creating separate filenames:
     1. `19-36-05` (`train/Invierno`) == `19-48-01` (`valid/Invierno`) — `rgb_corr = 0.9589` (**Train–Valid Leakage** in original split!)
     2. `16-54-05` (`train/Invierno`) == `17-24-14` (`valid/Invierno`) — `rgb_corr = 0.9024` (**Train–Valid Leakage** in original split!)
     3. `16-54-45` (`train/Otono`) == `17-19-53` (`train/Otono`, rotated 180°) — `rgb_corr = 0.9274`
     4. `15-20-17` (`train/Invierno`) == `15-21-51` (`train/Invierno`) — `rgb_corr = 0.9283`, `phash_distance = 2`
     5. **Contradictory Label Conflict (`12` images excluded in manifest):**  
        `Captura-de-pantalla-2025-09-05-a-la-s-16-28-05_png_jpg` (`9` images in `train/Invierno` = **Winter**) and `Captura-de-pantalla-2025-09-05-a-la-s-17-23-24_png_jpg` (`3` images in `train/Otono` = **Autumn**) are **the exact same Pantone portrait of the same woman** (`rgb_corr = 0.9237`, `phash_distance = 6`) placed into two opposing undertone/season classes!
   - Consolidating these 5 pairs reduces `1,020` `source_group` IDs to **`1,015` `person_group` IDs** in Dataset 3, with the 12 label-conflicted images safely marked `split = 'excluded'` and `quality_status = 'flagged_label_conflict'`.

---

## 4. Face Detection, Orientation, Irrelevant/Composite Images & Quality

| Audit Dimension | Count | Share (%) | Key Observations |
|---|---:|---:|---|
| **No face (after 4-angle probe)** | **0** | 0.00% | All 6,770 images contain human/portrait faces |
| **Single face (`1`)** | **6,733** | 99.45% | Clean single-subject framing in almost all samples |
| **Multiple faces (`>=2`)** | **37** | 0.55% | Minor multi-face frames; flagged `flagged_multi_face` |
| **`upright` orientation** | **3,565** | 52.66% | Roughly half of Dataset 3 is upright |
| **`rotated_90_ccw` / `rotated_90_cw`** | **2,816** | **41.59%** | `1,781` CCW + `1,035` CW from Stage-1 Roboflow export! |
| **`upside_down` (180°)** | **368** | 5.44% | Inverted portraits from Stage-1 export |
| **`tilted` (`22°..55°`)** | **21** | 0.31% | Moderate head/image roll |
| **`flip_suspect` (`D4` reflection/inv.)** | **1,182** | 17.46% | `transpose` (`665`), `flip_h` (`456`), `flip_v` (`288`) |
| **Black rotation borders (`>2%` rim)** | **4,579** | **67.64%** | Pervasive black corner wedges from Stage-1 rotation |
| **Blurry / soft (`Laplacian < 22`)** | **824** | 12.17% | Double resize/re-compression (`PNG -> JPG -> JPG`) degrades sharpness |
| **Corner UI / text artifacts (`watermark_suspect`)** | **616** | 9.10% | Cropped screenshot UI buttons, window corners, or partial `PANTONE` text at bottom edges |

### Note on Synthetic / Symmetrized Archetype Portraits
Visual inspection of screenshot samples (e.g., `Captura-de-pantalla-2025-09-05-a-la-s-17-03-31_png_jpg` in `Verano`) reveals a subset of **mirror-symmetrized / composite seasonal archetype faces** alongside real Pantone SkinTone Guide studio portraits and real selfies. While they contain valid facial skin regions, they are smoother than in-the-wild mobile selfies.

---

## 5. Background / Class Shortcut Analysis

Many Dataset 3 images originate from **Pantone SkinTone Guide** portrait cards featuring a flat, uniform skin-swatch backdrop behind bare shoulders:

| Season Class | Total Images | Solid Backdrop Count | Solid Backdrop (%) | Mean Upper-Corner RGB |
|---|---:|---:|---:|---|
| **Autumn (`Otono`)** | 1,418 | 368 | **25.95%** | `[155.2, 137.3, 126.5]` |
| **Winter (`Invierno`)** | 2,709 | 659 | **24.33%** | `[143.2, 130.4, 123.2]` |
| **Summer (`Verano`)** | 1,700 | 306 | **18.00%** | `[141.1, 129.6, 120.0]` |
| **Spring (`Primavera`)** | 943 | 167 | **17.71%** | `[149.5, 134.8, 122.4]` |
| **Overall** | **6,770** | **1,500** | **22.16%** | — |

### Diagnostic Background-Only Probe Result
To test whether background color alone leaks the class label, a non-production diagnostic probe (5-fold `StratifiedGroupKFold` by `source_group`) was evaluated using **only** upper-corner background RGB + uniformity:
- **Majority-class baseline (`Winter`):** `40.01%`
- **Background-only probe accuracy:** **`39.93%`**

**Conclusion on Shortcut Risk:**
1. **Direct Seasonal Drape Color Leakage is Low (`39.93%` vs `40.01%` baseline):** Unlike datasets where subjects wear seasonal color drapes or sit in front of season-coded backgrounds, the solid backdrops in Dataset 3 represent *Pantone skin-tone swatches* or neutral studio walls rather than 4-season palette colors.
2. **Indirect Domain / Framing Shortcut Risk is HIGH if Trained Full-Frame:** Because `22.16%` of images have flat Pantone skin-colored backgrounds (with higher prevalence in `Autumn` `25.95%` and warmer RGB `[155.2, 137.3, 126.5]`) and `67.64%` have black rotation wedges, a full-frame CNN could latch onto Pantone background swatches or rotation borders instead of facial skin. **Stage 2 Face Detection + Skin/Face ROI cropping and canonical de-rotation are mandatory before any model training.**
