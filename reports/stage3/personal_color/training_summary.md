# Stage 3B Training Summary — Personal Color 4-Class Baseline (`Spring`, `Summer`, `Autumn`, `Winter`)

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Sub-Stage:** Stage 3B — Independent Personal Color Baseline Training  
**Selected Overall Baseline:** `exp_b_pass_review__modelB_mobilenet_v3_small__group_capped_sampling_cw`  
**Saved Artifacts:**
- Image CNN Baseline (Selected Overall Best): [personal_color_mobilenet_baseline.pth](file:///d:/Semester%205/IPPL/BYOU-AI/models/baseline/personal_color/personal_color_mobilenet_baseline.pth)
- Feature-Based Baseline (Best Model A): [personal_color_feature_baseline.pkl](file:///d:/Semester%205/IPPL/BYOU-AI/models/baseline/personal_color/personal_color_feature_baseline.pkl)

**Pretrained Reference `.pth` Used:** **NO** (`models/pretrained_reference/armocromia_12season_effnetv2s.pth` untouched)  
**Undertone Status:** **NOT READY** (No Undertone training or synthetic labels performed)

---

## 1–5. Pre-Training Data Audit, Groups, Class Distribution & Quality Counts

### Inventory & Quality Gate Breakdown (`7,914` Total Rows in Stage 2 Manifest)
1. **Total Data Audited:** `7,914` rows (`PC3 = 6,770` [85.5%], `PC2 = 613` [7.7%], `PC1 = 531` [6.7%]).
   - **Data Used in Experiment A (`PASS only`):** **`2,612`** images (`train = 1,882`, `validation = 365`, `test = 365`).
   - **Data Used in Experiment B (`PASS + REVIEW`):** **`5,389`** images (`train = 3,861`, `validation = 769`, `test = 759`).
   - **Excluded (`FAIL`):** `2,525` images (including `12` Stage-1 label-conflict rows in `split='excluded'`).
2. **Unique `person_group`:** `1,485` total (`1,063` train / `210` validation / `211` test / `1` excluded).
   - In Experiment A (`PASS`): `849` train / `163` validation / `166` test (`1,178` unique `person_group`s).
   - In Experiment B (`PASS + REVIEW`): `1,018` train / `201` validation / `204` test (`1,423` unique `person_group`s).
3. **Unique `source_group`:** `1,491` total (`1,066` train / `211` validation / `212` test / `2` excluded).
   - Group size thresholds (confirming PC3 9× double-augmentation dominance):
     - `source_group`: `>1`: `1,066` | `>3`: `720` | `>5`: `717` | `==9`: **`713`** | `>9`: `0`.
     - `person_group`: `>1`: `1,062` | `>3`: `719` | `>5`: `716` | `==9`: `706` | `>9`: **`5`** (largest: `PC_PGROUP_0787` = `18`, `PC_PGROUP_0736` = `18`, `PC_PGROUP_0471` = `12` [excluded], `PC_PGROUP_0499` = `10`, `PC_PGROUP_0635` = `10`).
4. **Class Distribution:**
   - Full Manifest (`7,914`): `Winter = 2,981` (37.7%), `Summer = 1,928` (24.4%), `Autumn = 1,717` (21.7%), `Spring = 1,288` (16.3%).
   - Experiment A (`PASS`, `2,612`): `Spring = 439` (`320 / 58 / 61`), `Summer = 620` (`456 / 82 / 82`), `Autumn = 593` (`422 / 81 / 90`), `Winter = 960` (`684 / 144 / 132`).
   - Experiment B (`PASS + REVIEW`, `5,389`): `Spring = 865` (`608 / 124 / 133`), `Summer = 1,292` (`939 / 185 / 168`), `Autumn = 1,201` (`854 / 175 / 172`), `Winter = 2,031` (`1,460 / 285 / 286`).
5. **Quality Gate Counts:** `PASS = 2,612` (33.0%), `REVIEW = 2,777` (35.1%), `FAIL = 2,525` (31.9%).
- **Leakage Verification (`PASS`):** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` across **`person_group`**, **`source_group`**, **`sha256`**, and all `713` PC3 9× augmentation groups.

---

## 6–9. PC3 Augmentation Control, Class Imbalance, Models & Sampling Strategies

- **6. How PC3 9× Duplication Was Controlled:**
  - **Strategy 1 (`group_aware_class_weighted`):** Per-sample loss/training weight $w_i \propto \frac{1}{4 \cdot N_{\text{persons\_in\_class}}(y_i) \cdot |G_{\text{person}}(g_i)|}$ normalized to mean `1.0`, so a 9× or 18× PC3 person group carries the same total weight as a single-photo subject.
  - **Strategy 2 (`group_capped_sampling_cw`):** Deterministic training-only cap of **`max 2` cleanest/sharpest images per `person_group`** (prioritizing `PASS` over `REVIEW`, then highest `blur_score`) combined with inverse class weighting. Reduces Exp B training rows from `3,861` -> `1,748` while keeping **100% of `1,018` unique training `person_group`s**. Validation and test splits were **never** resampled.
- **7. How Class Imbalance Was Controlled:** Compared `unweighted`, `class_weighted`, `group_aware_class_weighted`, and `group_capped_sampling_cw` using **Validation Macro-F1** as the primary metric.
- **8–9. Models & Strategies Evaluated (`28` Total Runs, `seed = 42`):**
  - **Model A (Feature-Based, `33` contextual Skin + Hair + Eye/Brow + Contrast features):** `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` across all 4 strategies on Exp A and Exp B (`24` runs).
  - **Model B (Lightweight Image CNN on `256×256` face crops):** `MobileNetV3-Small` (`IMAGENET1K_V1` backbone; `features[0..7]` frozen in eval mode, `features[8..12] + classifier` trained with `AdamW(lr=8e-4, wd=1e-2)`, `CosineAnnealingLR`, `batch_size=32`, `epochs=8`, `RandomHorizontalFlip(p=0.5)` ONLY — no color jitter to preserve Warm/Cool hue) across Strategy 1 and Strategy 2 on Exp A and Exp B (`4` runs).

---

## 10. Validation Macro-F1 Comparison Across All Experiments

Model selection used **Validation Macro-F1 on the common clean `PASS` benchmark (`365` images)** (with `PASS+REVIEW` and person-group Macro-F1 as tie-breakers), without inspecting `test`:

| Regime | Model Group & Family | Strategy | Val Native Macro-F1 | Val Native PG Macro-F1 | Val Common `PASS` Macro-F1 |
|---|---|---|---:|---:|---:|
| **Exp A (`PASS`)** | Model A — Logistic Regression | `unweighted` | 0.4755 | 0.4585 | 0.4755 |
| **Exp A (`PASS`)** | Model A — Logistic Regression | `class_weighted` | 0.5388 | 0.5177 | 0.5388 |
| **Exp A (`PASS`)** | Model A — Logistic Regression | `group_aware_class_weighted` | 0.5242 | 0.5139 | 0.5242 |
| **Exp A (`PASS`)** | Model A — Logistic Regression *(Best Model A)* | `group_capped_sampling_cw` | 0.5577 | 0.5300 | **0.5577** |
| **Exp A (`PASS`)** | Model A — Random Forest | `unweighted` | 0.5164 | 0.4799 | 0.5164 |
| **Exp A (`PASS`)** | Model A — Random Forest | `class_weighted` | 0.5533 | 0.5141 | 0.5533 |
| **Exp A (`PASS`)** | Model A — Random Forest | `group_aware_class_weighted` | 0.5203 | 0.4519 | 0.5203 |
| **Exp A (`PASS`)** | Model A — Random Forest | `group_capped_sampling_cw` | 0.5083 | 0.4584 | 0.5083 |
| **Exp A (`PASS`)** | Model A — HistGradientBoosting | `unweighted` | 0.4863 | 0.4648 | 0.4863 |
| **Exp A (`PASS`)** | Model A — HistGradientBoosting | `class_weighted` | 0.4904 | 0.4824 | 0.4904 |
| **Exp A (`PASS`)** | Model A — HistGradientBoosting | `group_aware_class_weighted` | 0.5199 | 0.5379 | 0.5199 |
| **Exp A (`PASS`)** | Model A — HistGradientBoosting | `group_capped_sampling_cw` | 0.5253 | 0.5043 | 0.5253 |
| **Exp A (`PASS`)** | Model B — MobileNetV3-Small | `group_aware_class_weighted` | 0.5348 | 0.5205 | 0.5348 |
| **Exp A (`PASS`)** | Model B — MobileNetV3-Small | `group_capped_sampling_cw` | 0.5121 | 0.4959 | 0.5121 |
| **Exp B (`PASS+REV`)** | Model A — Logistic Regression | `group_aware_class_weighted` | 0.5330 | 0.4908 | 0.5142 |
| **Exp B (`PASS+REV`)** | Model A — Random Forest | `group_aware_class_weighted` | 0.5343 | 0.5002 | 0.5249 |
| **Exp B (`PASS+REV`)** | Model A — HistGradientBoosting | `group_aware_class_weighted` | 0.5485 | 0.5221 | 0.5220 |
| **Exp B (`PASS+REV`)** | Model B — MobileNetV3-Small | `group_aware_class_weighted` | 0.5671 | 0.5373 | 0.5259 |
| **Exp B (`PASS+REV`)** | **Model B — MobileNetV3-Small *(SELECTED OVERALL)*** | **`group_capped_sampling_cw`** | **0.5689** | **0.5397** | **0.5603** |

---

## 11–14. Final Test Performance, Per-Class Metrics, Confusion Matrix & Person-Group Metrics

**Selected Overall Baseline:** `exp_b_pass_review__modelB_mobilenet_v3_small__group_capped_sampling_cw` (Best Epoch `6/8`)

### Overall & Person-Group Metrics Comparison (Model B Selected vs Best Model A)

| Evaluation Split | Image Accuracy | Image Balanced Acc | Image Macro-F1 | Image Weighted-F1 | Person-Group Macro-F1 (`Unique Groups`) |
|---|---:|---:|---:|---:|---:|
| **Selected Model B — Val (`PASS+REV`, 769)** | 0.6060 | 0.5729 | **0.5689** | 0.6053 | **0.5397** (`201`) |
| **Selected Model B — Val (`PASS`, 365)** | 0.6027 | 0.5681 | **0.5603** | 0.6044 | **0.5544** (`163`) |
| **Selected Model B — Test (`PASS`, 365)** | **0.6438** | **0.6487** | **0.6373** | **0.6430** | **0.6191** (`166`) |
| **Selected Model B — Test (`PASS+REV`, 759)** | **0.6509** | **0.6533** | **0.6445** | **0.6511** | **0.6027** (`204`) |
| *Best Model A (LogReg) — Test (`PASS`, 365)* | *0.5178* | *0.5056* | *0.4925* | *0.5124* | *0.4898* (`166`) |
| *Best Model A (LogReg) — Test (`PASS+REV`, 759)* | *0.5072* | *0.4907* | *0.4803* | *0.5046* | *0.4615* (`204`) |

- **Why Image-Level Macro-F1 (`0.6445`) exceeds Person-Group Macro-F1 (`0.6027`) by `~0.042`:** Multi-crop PC3 studio groups (`2–9` consistent images per person) are classified more accurately than single-image PC1/PC2 in-the-wild portraits, slightly lifting image-weighted metrics relative to equal-per-person metrics.

### Per-Class Performance of Selected Model B (`Test PASS+REVIEW`, `759` images / `Test PASS`, `365` images)

| Class | Test `PASS+REV` Prec | Test `PASS+REV` Rec | Test `PASS+REV` F1 | Support | Test `PASS` Prec | Test `PASS` Rec | Test `PASS` F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Spring`** | 0.6410 | 0.5639 | **0.6000** | 133 | 0.5738 | 0.5738 | **0.5738** | 61 |
| **`Summer`** | 0.5769 | 0.7143 | **0.6383** | 168 | 0.6020 | 0.7195 | **0.6556** | 82 |
| **`Autumn`** | 0.6158 | 0.7267 | **0.6667** | 172 | 0.6226 | 0.7333 | **0.6735** | 90 |
| **`Winter`** | 0.7532 | 0.6084 | **0.6731** | 286 | 0.7500 | 0.5682 | **0.6466** | 132 |

### Confusion Matrix — Selected Model B (`Test PASS+REVIEW`, `759` images)

| Actual \ Predicted | `Pred Spring` | `Pred Summer` | `Pred Autumn` | `Pred Winter` | Row Recall |
|---|---:|---:|---:|---:|---:|
| **`Actual Spring`** | **75** | 30 | 19 | 9 | `56.39%` |
| **`Actual Summer`** | 29 | **120** | 5 | 14 | `71.43%` |
| **`Actual Autumn`** | 8 | 5 | **125** | 34 | `72.67%` |
| **`Actual Winter`** | 5 | 53 | 54 | **174** | `60.84%` |

*(Confusion patterns are physically coherent: light seasons `Spring <-> Summer` and deep seasons `Autumn <-> Winter` account for most off-diagonal errors, while opposite value+temperature pairs `Spring <-> Winter` and `Summer <-> Autumn` have very low confusion.)*

---

## 15–19. Dataset Shortcut Audit, Baseline Viability, Weaknesses & Stage 3C Readiness

- **15. Is there evidence of a dataset shortcut?**
  - **Moderate domain imbalance, NOT pure background shortcut:** On `test_pass_only`, the CNN achieves `PC3 Macro-F1 = 0.6765` (`n=280`), **`PC2 Macro-F1 = 0.6461` (`n=38`)**, and `PC1 Macro-F1 = 0.2959` (`n=47`). Strong generalization to PC2 (Korean portraits with real backgrounds) proves the CNN learned genuine facial/hair/eye seasonal cues rather than memorizing PC3 Pantone backdrops alone. However, poor performance on PC1 reflects severe stage-lighting / heavy-makeup / crowdsourced label noise in PC1 combined with PC3's `83.3%` share of training samples.
- **16. Is the baseline viable? — `YES`:**  
  `MobileNetV3-Small` (`group_capped_sampling_cw` on `PASS + REVIEW`) is reproducible, zero-leakage, outperforms both random chance (`0.25`) and contextual feature baselines (`+14.5%–16.4%` Test Macro-F1 over Model A), and yields balanced per-class F1 (`0.60–0.67`) across all 4 seasons on test. It is an **independent Stage 3B baseline, NOT a production model**.
- **17. Key Baseline Weaknesses:**
  1. Weakest class on validation is `Spring` (`Val F1 = 0.369`, improving to `0.600` on test), due to `Spring` having the fewest unique subjects (`16.3%`).
  2. Low generalization on heavily lit / stage-makeup portraits (`PC1 Macro-F1 = 0.296`).
  3. Only upper blocks (`features[8:]`) of a small `1.5M`-parameter ImageNet CNN were adapted for `8` epochs on CPU without domain-specific color-constancy preprocessing.
- **18. Required Improvements Before Production:**
  1. Audit and evaluate whether a domain-pretrained seasonal backbone (Stage 3C checkpoint audit) or full fine-tuning with white-balance normalization closes the `Spring <-> Summer` and `Autumn <-> Winter` boundaries.
  2. Clean or re-weight noisy stage-lit portraits (PC1) and expand natural-light `Spring` subjects.
  3. Add temperature calibration & confidence abstention when lighting is colored/stage-lit.
- **19. Ready for Stage 3C (Pretrained Checkpoint Audit)? — `READY`:**  
  Independent Stage 3B Personal Color baselines (Model A + Model B) and all 10 input visual inspection boards in `reports/stage3/personal_color/samples/` are complete and verified. Execution stops here pending approval to begin Stage 3C.
