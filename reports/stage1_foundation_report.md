# Stage 1 Master Summary — Dataset Audit, Manifest & Technical Foundation

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Stage:** Tahap 1 — Dataset Audit & Technical Foundation  
**Execution Mode:** Non-destructive audit, path modernization, dependency setup, and leak-free manifest generation (Zero model training, zero asset deletion)

---

## 1. Consolidated Dataset Audit Overview

| Dataset | Location | Files | Corrupt | Resolution & Format | Source / Person Groups | Key Audit Findings |
|---|---|---:|---:|---|---|---|
| **PC Dataset 1** | `dataset/personal color_dataset 1` | **531** | 0 | `416×416` JPEG | `230` source / `230` person (`93` reused prefixes) | Upright faces (`100%`), `2` multi-face, `29` watermark suspects; original split had `43` leaking prefixes -> **fixed in manifest** |
| **PC Dataset 2** | `dataset/personal color_dataset 2` | **613** | 0 | `640×640` JPEG | `241` source / `240` person | **`37.85%` rotated 90°/180°** (`183` rot90, `49` upside-down), **`25.45%` flip suspects (`156`)**, **`21.37%` press watermarks (`131`)**, `7` multi-face, `0` test split originally |
| **PC Dataset 3** | `dataset/personal color_dataset 3` | **6,770** | 0 | `640×640` JPEG | `2,460` Stage-2 pre-crop -> `1,020` root prefixes -> **`1,015` person groups** | **Double Roboflow export (`_png_jpg.rf.`)**: `713` prefixes have `9×` copies; `138` exact byte duplicates; **`47.03%` rotated 90°/180°**; `22.16%` solid Pantone/studio backdrops; `12` images excluded for `Winter` vs `Autumn` same-photo conflict |
| **Undertone Dataset 1** | `dataset/undertone_dataset 1` | **4** | 0 | `158×346`–`208×490` PNG | `4` screenshot crops | Only `2` `cool` + `2` `warm` cropped illustration screenshots, **`0` `neutral`**. **Not usable for ML training** |
| **Skin Tone Dataset 1** *(inventory)* | `dataset/skintone_dataset 1` | **14,278** face / **14,205** skin | 0 | Cropped JPEG | `1,878` `person_id` | Existing `skintone_manifest.csv` refreshed with dynamic project paths (`0` person overlap across splits) |

---

## 2. Unified Personal Color Manifest Summary

- **Manifest Path:** [personal_color_manifest.csv](file:///d:/Semester%205/IPPL/BYOU-AI/dataset/manifests/personal_color_manifest.csv)
- **Total Records:** **7,914** (`531` PC1 + `613` PC2 + `6,770` PC3)
- **Core Schema:** `image_path`, `dataset_source`, `class`, `source_group`, `person_group`, `split`, `quality_status` (+ auxiliary diagnostic columns)
- **Zero-Leakage Verification:**
  - `train ∩ validation` (`person_group` / `source_group` / `sha256`): **`0` / `0` / `0`**
  - `train ∩ test` (`person_group` / `source_group` / `sha256`): **`0` / `0` / `0`**
  - `validation ∩ test` (`person_group` / `source_group` / `sha256`): **`0` / `0` / `0`**

| Split | `Spring` | `Summer` | `Autumn` | `Winter` | Total Images | Share (%) | Unique `person_group` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 920 | 1,378 | 1,224 | 2,122 | **5,644** | 71.32% | 1,063 |
| `validation` | 183 | 275 | 245 | 426 | **1,129** | 14.27% | 210 |
| `test` | 185 | 275 | 245 | 424 | **1,129** | 14.27% | 211 |
| `excluded` | 0 | 0 | 3 | 9 | **12** | 0.15% | 1 *(label conflict)* |
| **Total** | **1,288** | **1,928** | **1,717** | **2,981** | **7,914** | **100.00%** | **1,485** |

---

## 3. Candidates for Future Cleanup (Documented Only — NOT Deleted)

Per Stage 1 safety rules, **zero existing files were deleted**. The following items are documented as **candidates for cleanup or archival** in a future approved maintenance pass:

1. `dataset/manifests/personal_color_all_audit.csv` — Legacy Stage-0 audit CSV covering only the 531 images of PC Dataset 1; superseded by `reports/stage1_image_audit_details.csv` (7,918 images) and the unified `dataset/manifests/personal_color_manifest.csv` (7,914 images).
2. `images_train_test_splits-20261123T120118Z-1-001/` — Legacy image-level split CSV archive from the upstream skin-tone dataset (image-level splits allow subject leakage; superseded by `individuals_train_test_splits-...` and `dataset/manifests/skintone_manifest.csv`).
3. `Cocokin_AI_Training.ipynb` — Early 16-image Unsplash prototype notebook containing pre-split augmentation leakage (retained solely as historical reference).
4. `dataset/undertone_dataset 1/cool/*.png` & `warm/*.png` — Four cropped UI/illustration screenshots unsuitable for real-photo training once a genuine Undertone dataset is acquired.
