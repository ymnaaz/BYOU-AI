# Stage 3A Training Summary — Skin Tone Baseline (`Light`, `Medium`, `Deep`)

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Sub-Stage:** Stage 3A — Skin Tone Tabular Baseline  
**Primary Selected Model:** `hist_gradient_boosting__class_weighted`  
**Saved Artifact:** [skintone_hist_gradient_boosting_baseline.pkl](file:///d:/Semester%205/IPPL/BYOU-AI/models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl)  
**Undertone Status:** **NOT READY** (No Undertone training or synthetic `Neutral` labeling performed)

---

## 1. Dataset & Input Sources Used
- **Preprocessing Manifest:** [skintone_preprocessing_manifest.csv](file:///d:/Semester%205/IPPL/BYOU-AI/dataset/manifests/skintone_preprocessing_manifest.csv)
- **Extracted ROI Feature Table:** [skin_roi_features.csv](file:///d:/Semester%205/IPPL/BYOU-AI/dataset/processed/skintone/skin_roi_features.csv)
- **Origin Sub-Datasets:** *LFW*, *Faces 94*, *Brazilian Faces*, *Faces 95*, and *FairFace* mapped from Monk Skin Tone (MST 1–10) into `Light` (MST 1–3), `Medium` (MST 4–7), and `Deep` (MST 8–10).
- **Input Representation:** `27` tabular colorimetric & multi-zone consistency features (`RGB`, `HSV`, `CIE-L*a*b*`, `ITA`, `mad_luma`, `chroma_C`, `hue_angle_hab`, `r_over_g`, `b_over_r`, `valid_zone_count`, `log_valid_pixels`, per-zone `L*` & `ITA` across `forehead`, `left_cheek`, `right_cheek`, `jaw`, plus `zone_L_spread` and `zone_ITA_spread`). Raw image pixels were **not** used.

---

## 2–5. Sample Counts, Unique `person_group`, Class Distribution & Filtering

### Filtering Rules Applied
- **Primary Baseline Filter:** `skin_roi_status == 'VALID'` (`>=2` valid anatomical skin zones and `>=80` clean skin pixels) -> **`14,221` / `14,278` images (`99.60%`)**.
- **Excluded from Primary Baseline:**
  - `PARTIAL` (`18` images — evaluated only in a separate sensitivity experiment)
  - `INVALID_NO_SKIN_PIXELS` (`22`), `INVALID_ORIENTATION` (`10`), `INVALID_MULTI_FACE` (`7`)

### Split, Class & `person_group` Distribution (`VALID` Subset, Zero Leakage)

| Split | `Light` Images (`Groups`) | `Medium` Images (`Groups`) | `Deep` Images (`Groups`) | Total Images | Unique `person_group` | Group Overlap with Other Splits |
|---|---:|---:|---:|---:|---:|---:|
| **`train`** | 7,877 (`598`) | 2,168 (`738`) | 104 (`20`) | **10,149** | **1,356** | **`0`** |
| **`validation`** | 1,583 (`118`) | 433 (`149`) | 21 (`2`) | **2,037** | **269** | **`0`** |
| **`test`** | 1,581 (`103`) | 433 (`145`) | 21 (`2`) | **2,035** | **250** | **`0`** |
| **Total `VALID`** | **11,041 (`819`)** | **3,034 (`1,032`)** | **146 (`24`)** | **14,221** | **1,875** | **`0`** |

- Image-level class shares: `Light = 77.64%`, `Medium = 21.33%`, `Deep = 1.03%`.

---

## 6–7. Models, Imbalance Strategies & Hyperparameters Evaluated

All experiments used deterministic seeds (`PYTHONHASHSEED=42`, `random.seed(42)`, `np.random.seed(42)`, `random_state=42`):

### Model Families & Hyperparameters
1. **Logistic Regression (`logistic_regression`):** `Pipeline([StandardScaler(), LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, random_state=42)])`
2. **Random Forest (`random_forest`):** `RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=4, max_features='sqrt', random_state=42, n_jobs=1)`
3. **Histogram Gradient Boosting (`hist_gradient_boosting`):** `HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.06, min_samples_leaf=15, l2_regularization=1.0, random_state=42)`

### Imbalance Handling Strategies (Applied to `train` ONLY)
1. `unweighted` — Reference baseline without balancing.
2. `class_weighted` — Inverse class frequency sample weights (`compute_sample_weight('balanced', y_train)`).
3. `person_group_class_weighted` — Joint inverse `class × person_group_size` sample weights so each unique person within each class contributes equally.
4. `group_capped_undersample_cw` — Caps `Light` and `Medium` training images at max `5` per `person_group` (retaining 100% of `Deep`) + inverse class weights.

---

## 8. Experimental Results Across All 12 Runs

Model selection used **validation Macro-F1** (requiring `Validation Deep Recall >= 0.60`), without inspecting `test`:

| Experiment (`model__strategy`) | Val Acc | Val Bal Acc | Val Macro-F1 | Val Deep Rec / F1 | Test Acc | Test Bal Acc | Test Macro-F1 | Test Weighted-F1 | Test Deep Rec / F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression__unweighted` | 0.8036 | 0.5304 | 0.5811 | 0.3810 / 0.5000 | 0.8270 | 0.6994 | 0.6759 | 0.7904 | 0.8571 / 0.7347 |
| `logistic_regression__class_weighted` | 0.6770 | 0.7138 | 0.5512 | 0.8095 / 0.4096 | 0.6776 | 0.7572 | 0.4990 | 0.7116 | 1.0000 / 0.2545 |
| `logistic_regression__person_group_class_weighted` | 0.6843 | 0.6862 | 0.4696 | 0.8571 / 0.1875 | 0.6767 | 0.7221 | 0.4608 | 0.7117 | 1.0000 / 0.1772 |
| `logistic_regression__group_capped_undersample_cw` | 0.6834 | 0.7277 | 0.5351 | 0.8571 / 0.3495 | 0.6796 | 0.7569 | 0.5001 | 0.7126 | 1.0000 / 0.2561 |
| `random_forest__unweighted` | 0.7997 | 0.5080 | 0.5720 | **0.2857** / 0.4444 | 0.8398 | 0.7289 | 0.7440 | 0.8160 | 0.8571 / 0.8372 |
| `random_forest__class_weighted` | 0.7570 | 0.4891 | 0.5167 | **0.1429** / 0.2400 | 0.7975 | 0.7946 | 0.6824 | 0.8023 | 0.9524 / 0.6250 |
| `random_forest__person_group_class_weighted` | 0.7933 | 0.7016 | 0.6872 | 0.8095 / 0.7391 | 0.8211 | 0.7432 | 0.6288 | 0.8141 | 0.8571 / 0.4675 |
| `random_forest__group_capped_undersample_cw` | 0.7599 | 0.5855 | 0.6101 | 0.4286 / 0.5143 | 0.7985 | 0.7872 | 0.6588 | 0.8019 | 0.9524 / 0.5634 |
| `hist_gradient_boosting__unweighted` | 0.7938 | 0.5419 | 0.6024 | **0.3810** / 0.5333 | 0.8305 | 0.7489 | 0.6966 | 0.8130 | 0.9048 / 0.6909 |
| **`hist_gradient_boosting__class_weighted` (SELECTED)** | **0.7398** | **0.7010** | **0.7005** | **0.7619 / 0.8000** | **0.7661** | **0.7878** | **0.6571** | **0.7780** | **0.9524 / 0.5970** |
| `hist_gradient_boosting__person_group_class_weighted` | 0.7663 | 0.6660 | 0.6310 | 0.7143 / 0.6000 | 0.7882 | 0.7621 | 0.5985 | 0.7892 | 0.9524 / 0.4348 |
| `hist_gradient_boosting__group_capped_undersample_cw` | 0.7629 | 0.6399 | 0.6554 | 0.6190 / 0.6667 | 0.7916 | 0.7899 | 0.6427 | 0.7935 | 1.0000 / 0.5455 |

- **Separate `PARTIAL` Sensitivity Run (`VALID + PARTIAL`, `14,239` rows):** Validation Macro-F1 dropped from `0.7005` to `0.6682` (Test Macro-F1 `0.6559`), confirming that excluding noisy single-zone `PARTIAL` ROIs from the primary baseline improves calibration.

---

## 9–10. Selected Baseline Detailed Metrics, Confusion Matrix & Per-Class Performance

### Summary Metrics (`hist_gradient_boosting__class_weighted`)

| Metric | Validation (`2,037` imgs / `269` groups) | Test (`2,035` imgs / `250` groups) |
|---|---:|---:|
| **Accuracy** | `0.7398` | `0.7661` |
| **Balanced Accuracy** | `0.7010` | `0.7878` |
| **Macro Precision** | `0.7084` | `0.5983` |
| **Macro Recall** | `0.7010` | `0.7878` |
| **Macro F1** | **`0.7005`** | **`0.6571`** |
| **Weighted F1** | `0.7515` | `0.7780` |
| **Person-Group Aggregated Macro F1** | `0.7056` | `0.6707` |

### Per-Class Performance (Image-Level)

| Class | Val Precision | Val Recall | Val F1 | Val Support | Test Precision | Test Recall | Test F1 | Test Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Light`** | 0.8647 | 0.7915 | 0.8265 | 1,583 | 0.8956 | 0.8083 | 0.8497 | 1,581 |
| **`Medium`** | 0.4183 | 0.5497 | 0.4750 | 433 | 0.4644 | 0.6028 | 0.5246 | 433 |
| **`Deep`** | 0.8421 | 0.7619 | 0.8000 | 21 | 0.4348 | **0.9524** | 0.5970 | 21 |

### Confusion Matrices (`Actual` rows × `Predicted` columns)

**Validation Split (`2,037` images):**
| Actual \ Predicted | `Pred Light` | `Pred Medium` | `Pred Deep` | Row Recall |
|---|---:|---:|---:|---:|
| **`Actual Light`** | **1,253** | 329 | 1 | `79.15%` |
| **`Actual Medium`** | 193 | **238** | 2 | `54.97%` |
| **`Actual Deep`** | 3 | 2 | **16** | `76.19%` |

**Test Split (`2,035` images):**
| Actual \ Predicted | `Pred Light` | `Pred Medium` | `Pred Deep` | Row Recall |
|---|---:|---:|---:|---:|
| **`Actual Light`** | **1,278** | 300 | 3 | `80.83%` |
| **`Actual Medium`** | 149 | **261** | 23 | `60.28%` |
| **`Actual Deep`** | 0 | 1 | **20** | **`95.24%`** |

### Top Drivers (`Permutation Macro-F1 Drop` on Validation)
1. `jaw_L_filled` (`0.2020`)
2. `right_cheek_ITA_filled` (`0.1508`)
3. `a` (`0.0967`)
4. `ITA` (`0.0943`)
5. `right_cheek_L_filled` (`0.0692`)
6. `forehead_L_filled` (`0.0587`)
7. `zone_L_spread` (`0.0518` — captures uneven shadow gradients across the face)

---

## 11. Key Problems & Limitations Discovered
1. **Severe Scarcity of Unique `Deep` Individuals:** Although `146` `Deep` images exist, they belong to **only `24` unique `person_group`s across the entire dataset** (`20` in `train`, **`2` in `validation`**, **`2` in `test`**). In `test`, `20` images come from one *Faces 94* subject (`20/20` predicted `Deep`) and `1` image from *FairFace* (`predicted Medium`), causing `image-level Deep recall = 95.24%` while `person-group Deep recall = 50.0% (1/2)`.
2. **Prolific Celebrity Skew in LFW:** Single individuals in *LFW* have hundreds of photos (e.g., `George_W_Bush_LFW = 530` images in `test`, `Colin_Powell_LFW = 235` in `train`). Reporting person-group aggregated metrics alongside image-level metrics was essential to avoid over-interpreting single-subject accuracy.
3. **Adjacent Boundary Overlap (`Light` $\leftrightarrow$ `Medium` $\leftrightarrow$ `Deep`) Under Uncalibrated Lighting:** Because *LFW* and *FairFace* lack white-balance reference cards, `Light` (MST 3) subjects in dim indoor shadow overlap in `L*`/`ITA` with `Medium` (MST 4), and dark-lit `Medium` (MST 6–7) subjects produce `23` false-positive `Deep` predictions in `test` (`Deep` precision `43.48%`).

---

## 12–14. Baseline Viability, Production Improvements Needed & Stage Readiness

- **12. Is the model viable as a Stage 3A Baseline? — `YES`:**  
  `hist_gradient_boosting__class_weighted` (alongside `random_forest__person_group_class_weighted`) is leak-free, reproducible, physically interpretable (driven by `L*`, `ITA`, `a*`, and multi-zone spread), and dramatically outperforms unweighted models on `Balanced Accuracy` (`+15.9%` on validation) and `Deep` recall (`76.2%` val / `95.2%` test vs `28.6%–38.1%` val unweighted). It is **strictly a benchmark baseline, NOT a production model**.
- **13. What must be improved before a Production Model?**
  1. Expand verified unique subjects in `Deep` (MST 8–10) and dark `Medium` (MST 6–7) to at least `100+` unique individuals per split.
  2. Add gray-world / sclera / background illumination normalization features so shadowed `Light`/`Medium` faces are not shifted toward darker classes.
  3. Calibrate probability decision thresholds (`predict_proba`) on expanded validation groups to improve `Medium`/`Deep` precision while maintaining high `Deep` recall.
- **14. Readiness to Proceed to Next Sub-Stage (Stage 3B — Personal Color Baseline): — `READY`**  
  Stage 3A Skin Tone baseline artifacts, metrics, and safety verifications are complete. Execution now pauses per protocol awaiting approval for Stage 3B.
