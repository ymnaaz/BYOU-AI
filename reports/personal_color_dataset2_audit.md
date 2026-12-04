# Audit Report — Personal Color Dataset 2 (`dataset/personal color_dataset 2`)

**Stage:** Tahap 1 — Dataset Audit & Technical Foundation  
**Target Directory:** `dataset/personal color_dataset 2`  
**Total Images Audited:** **613** (`558` in `train/`, `55` in `valid/`, `0` in `test/`)  
**Dataset Modification / Deletion:** **None** (100% non-destructive audit)

---

## 1. File Integrity, Format & Resolution

| Metric | Value | Notes |
|---|---|---|
| Total image files | **613** | Matches `_classes.csv` (`558` train + `55` valid) |
| Readable / Corrupt | **613 readable / 0 corrupt** | Verified via `PIL.Image.verify()` + full RGB decode |
| File format & mode | **JPEG (`RGB`) — 613 (100%)** | Exported by Roboflow (`personalcolor - v2`, MIT License) |
| Resolution | **`640×640` — 613 (100%)** | Pre-processed with Stretch resize to `640×640` |
| Non-default EXIF orientation | **0** | EXIF orientation stripped during Roboflow export |

---

## 2. Class Distribution

Labels in `_classes.csv` use four one-hot columns (`fallWarm`, `springWarm`, `summerCool`, `winterCool`) with **0** multi-label or unlabeled rows:

| Canonical Season | Raw CSV Column | `train` | `valid` | Total Images | Share (%) | Unique Source Groups |
|---|---|---:|---:|---:|---:|---:|
| **Summer** | `summerCool` | 149 | 17 | **166** | 27.08% | 65 |
| **Spring** | `springWarm` | 140 | 12 | **152** | 24.80% | 59 |
| **Winter** | `winterCool` | 133 | 18 | **151** | 24.63% | 61 |
| **Autumn** | `fallWarm` | 136 | 8 | **144** | 23.49% | 56 |
| **Total** | — | **558** | **55** | **613** | **100.00%** | **241** |

Class balance across the four seasonal classes is relatively even (`23.5%`–`27.1%`).

---

## 3. Source Grouping & Duplicate / Near-Duplicate Findings

1. **Roboflow Pre-Augmentation Structure:**
   - All `558` images in `train/` are exact `3×` pre-augmented groups derived from **`186` source images** (`186 × 3 = 558`).
   - All `55` images in `valid/` are unaugmented singletons derived from **`55` source images** (`55 × 1 = 55`).
   - Total `base_prefix` (`source_group`) count: **`241`**.
   - Overlap of `base_prefix` between original `train/` and `valid/`: **`0`**.
   - Label conflicts within the same `base_prefix`: **`0`**.
2. **Exact & Perceptual Duplicates:**
   - **Exact byte (`SHA-256`) / pixel (`MD5`) duplicates:** **`0`** (because random shear/rotation/exposure jitter alters every augmented output).
   - **Verified Cross-Prefix Same-Person Frame Pair (`1` pair -> merges `241` source groups into `240` person groups):**
     - `train/spr-8-_PNG.rf.daa5b9b9523c70c2f2509a04c0dbc2b7.jpg` (`PC2_SRC_0184`) and `train/spr-9-_PNG.rf.9d2b479f1c00a18a942e3beec018403b.jpg` (`PC2_SRC_0186`) are consecutive frames of the **exact same subject and consultation session** (wearing red vs dark drape in front of the same consultant in yellow), verified with central RGB correlation `0.9166`. Both are now locked into the same `person_group` in `personal_color_manifest.csv`.

---

## 4. Orientation, Upside-Down & Suspicious Flip Audit

Per `README.roboflow.txt`, Dataset 2 was exported with aggressive geometric augmentations that are **destructive for face-landmark / skin-ROI pipelines if uncorrected**:
- 50% horizontal flip, 50% vertical flip
- Equal probability of 90° rotations (`none`, `clockwise`, `counter-clockwise`, `upside-down`)
- Random rotation `-15°..+15°` and random shear `-10°..+10°`

### 4.1 Detected Face Orientation Across All 613 Images (4-Angle YuNet Landmark Probe)

| Orientation Status | Image Count | Share (%) | Pipeline Impact |
|---|---:|---:|---|
| `upright` | **372** | 60.69% | Directly usable by standard upright face detectors |
| `rotated_90_ccw` | **121** | 19.74% | Fails upright face detection unless de-rotated +90° CW |
| `rotated_90_cw` | **62** | 10.11% | Fails upright face detection unless de-rotated -90° CCW |
| `upside_down` (180° / v-flip) | **49** | 7.99% | Inverted facial geometry (mouth above eyes); fails standard landmarking |
| `tilted` (`22° < |roll| <= 55°`) | **9** | 1.47% | Moderate roll from combined random rotation + shear |

> [!WARNING]
> **232 out of 613 images (37.85%)** are rotated 90° (`183`) or upside-down (`49`). Standard upright-only detectors fail to locate faces on these images until canonical orientation normalization is applied in Stage 2.

### 4.2 Suspicious Flip Analysis (`D4` Dihedral Comparison Against Group Reference)

Comparing each augmented image in `train/` against its group reference across all 8 dihedral symmetries (`D4`):
- **Total images flagged as `flip_suspect`:** **`156` images (25.45%)**
  - Vertical / diagonal reflections (`transpose`: `48`, `flip_v`: `41`) and `upside_down` inversions create unnatural top-down lighting inversion (shadows appear above cheekbones/nose instead of below), which can distort shading cues on facial skin.
  - Horizontal flips (`flip_h`: `45`) preserve vertical lighting direction for symmetric faces, **except** when text/watermarks are mirrored or lighting is strongly directional.

---

## 5. Face Count, Watermark & Image Quality Findings

| Audit Check | Count | Share (%) | Details & Examples |
|---|---:|---:|---|
| **No face (all 4 angles)** | **0** | 0.00% | Every image contains at least one real human face once rotation is accounted for |
| **Single face (`1`)** | **606** | 98.86% | Primary target face present |
| **Multiple faces (`>=2`)** | **7** | 1.14% | Background bystanders/consultants or group press photos; requires largest/central face selection in Stage 2 |
| **Watermark / press logo suspect** | **131** | 21.37% | Korean entertainment press & blog logos in corners (e.g., `Dispatch`, `STAR 스타저널`, `topstarnews` on `smr-8-_jpg`, `wnt-17-_jpg`, `spr-14-_jpg`) |
| **Black rotation/shear borders (`>2%` rim)** | **270** | 44.05% | Black corner triangles introduced by Roboflow `-15°..+15°` rotation and `±10°` shear |
| **Low sharpness / blurry (`Laplacian < 22`)** | **123** | 20.07% | Soft-focus selfies or upscaled crops stretched to `640×640` |
| **Underexposed / dark** | **9** | 1.47% | Low mean luminance (`<40`) |
| **Overexposed / stage flash** | **5** | 0.82% | High specular/stage lighting (common in idol press photos, e.g. fansign lighting) |

---

## 6. Recommendations for Stage 2+

1. **Do NOT train directly on raw full-frame Dataset 2 images:** Press watermarks (`21.4%`), stage lighting on K-pop press photos, and `37.8%` 90°/180° rotations will corrupt full-image CNN training.
2. **Orientation Canonicalization in Stage 2:** Apply 4-angle face landmark orientation recovery (or restrict evaluation/test usage to `orientation_status == 'upright'`) before extracting cheek/forehead Skin ROI.
3. **Exclude / Down-weight Stage-Flash Press Photos & Multi-Face Frames:** Use `quality_status` and `quality_flags` in `dataset/manifests/personal_color_manifest.csv` so skin ROI extraction ignores corner watermarks and black shear borders completely.
4. **Keep Group Integrity:** All 3 versions of each `PC2_SRC_*` (plus merged `spr-8`/`spr-9`) must remain locked in the same split (`person_group`), as enforced in the updated manifest.
