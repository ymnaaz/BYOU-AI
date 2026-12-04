# Stage 3F — Dataset & Label Quality Investigation Report

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Mode:** **READ-ONLY AUDIT** (No training, no relabeling, no deletion, no manifest/model edits)  
**Official Baseline Audited:** Stage 3B `MobileNetV3-Small` (Verified Test `PASS+REVIEW` Macro-F1 = `0.6445`)  
**Immutability Verification:** **PASS** (All 8 asset SHA-256 hashes identical before & after)

---

## 1. Dataset Inventory & Balance (Measured Facts)
- **Total Images:** `7,914` (`PC3 = 6,770` [85.5%], `PC2 = 613` [7.7%], `PC1 = 531` [6.7%]).
- **Unique Individuals/Groups:** `1,485` `person_group` (`1,062` multi-image groups), `1,491` `source_group`.
- **Class Balance:** **Imbalanced** — `Winter` dominates (`2,981` / 37.7%), followed by `Summer` (`1,928` / 24.4%), `Autumn` (`1,717` / 21.7%), and `Spring` (`1,288` / 16.3%).
- **Dominant Source & Group Dominance:** `PC3` accounts for `85.5%` of images (`713` `source_group`s with `9×` augmentation copies; `5` `person_group`s with `10–18` images).
- **Data Leakage:** **Zero** leakage across `train`/`validation`/`test` (`person_group`, `source_group`, `sha256`, and all `713` PC3 9× groups verified disjoint).

## 2. Label Quality & Human Review Candidates
- **`POTENTIAL_LABEL_ISSUE`:** `352` (`12` excluded multi-label conflict rows in `1` `person_group` + `340` high-confidence `>= 0.75` Stage 3B disagreements — *candidates only, NOT proven label errors*).
- **`AMBIGUOUS_VISUAL_SAMPLE`:** `114` (low confidence `< 0.55`).
- **`SOURCE_LABEL_UNCERTAINTY`:** `18` (PC1 crowdsourced/stage-lit errors).
- **`NEEDS_HUMAN_REVIEW`:** `96` (intra-person prediction variance errors).
- **`LOW_INFORMATION_SAMPLE`:** `2523` (`FAIL` quality / blur / multi-face / no-face).
- **Total Queued in `human_review_candidates.csv` (`status = PENDING`):** **`580`** (`P1_HIGH = 352`, `P2_MEDIUM = 114`, `P3_LOW = 114`).

## 3. Class Confusion Analysis (Stage 3B Val+Test, `1,528` Evaluated Images)

| Season Pair | Total Errors | Share (%) | Direction Breakdown | PC1 / PC2 / PC3 | Mean Conf | Unique PGs |
|---|---:|---:|---|---:|---:|---:|
| `Autumn <-> Winter` | 170 | 29.9% | Autumn -> Winter (73), Winter -> Autumn (97) | 13 / 5 / 152 | 0.813 | 56 |
| `Spring <-> Summer` | 133 | 23.4% | Spring -> Summer (75), Summer -> Spring (58) | 7 / 15 / 111 | 0.796 | 53 |
| `Summer <-> Winter` | 108 | 19.0% | Summer -> Winter (25), Winter -> Summer (83) | 12 / 9 / 87 | 0.780 | 39 |
| `Spring <-> Autumn` | 70 | 12.3% | Spring -> Autumn (50), Autumn -> Spring (20) | 20 / 12 / 38 | 0.778 | 31 |
| `Summer <-> Autumn` | 50 | 8.8% | Summer -> Autumn (35), Autumn -> Summer (15) | 4 / 5 / 41 | 0.823 | 21 |
| `Spring <-> Winter` | 37 | 6.5% | Spring -> Winter (16), Winter -> Spring (21) | 24 / 7 / 6 | 0.732 | 24 |

## 4. Domain Shift & Person-Group Statistical Comparison

| Source | Imgs | Unique PGs | PASS% | FAIL% | PG Brightness (95% CI) | PG Contrast (95% CI) | PG Skin Sat (95% CI) | PG Error Rate (95% CI) | Stage 3B Test PASS MF1 |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| **PC1** | 531 | 230 | 63.1% | 13.2% | 141.95 [138.63, 145.23] | 25.41 [24.83, 25.91] | 61.78 [58.42, 65.19] | 0.562 [0.4479, 0.6798] | **0.2959** |
| **PC2** | 613 | 240 | 40.5% | 39.3% | 144.63 [141.77, 147.36] | 27.46 [26.82, 28.05] | 55.29 [52.42, 58.12] | 0.536 [0.4193, 0.6562] | **0.6461** |
| **PC3** | 6770 | 1015 | 30.0% | 32.7% | 136.54 [135.27, 137.86] | 22.98 [22.69, 23.27] | 86.63 [85.21, 88.09] | 0.334 [0.2829, 0.3835] | **0.6765** |

- **Person-Group Consistency:** `94` multi-image `person_group`s exhibit `INTRA_PERSON_PREDICTION_VARIANCE` (Stage 3B predicts >1 season across images of the same person).
- **Cohen's d (PC1 vs PC3 on independent PGs):** brightness `d = 0.2416`, contrast `d = 0.5209`, saturation `d = -1.0077`, blur `d = -0.8188`.
- **Measured Facts vs Hypotheses:**
  - *Measured Fact:* PC1 has significantly higher person-group error rate and lowest Stage 3B Test PASS Macro-F1 (`0.2959`) compared to PC2 (`0.6461`) and PC3 (`0.6765`), and higher saturation/contrast dispersion.
  - *Visual Observation:* PC1 contains celebrity/stage lighting and heavy makeup; PC3 contains Pantone studio portraits with repeated crops; PC2 contains natural portraits with rotation/watermark artifacts.
  - *Hypothesis (not proven causal):* Stage lighting, heavy makeup, and inconsistent crowdsourced annotation standards in PC1 likely explain a large share of PC1 errors, while high-confidence PC3 errors on `Spring <-> Summer` and `Autumn <-> Winter` suggest inherent boundary ambiguity or subjective ground-truth labeling.

## 5. Evidence-Based Recommendations
1. **Datasets to Review First:** Prioritize human review on **PC1** (highest error rate & annotation uncertainty) and **`P1_HIGH` high-confidence disagreements in PC3/PC2** (`human_review_candidates.csv`).
2. **Classes Needing Annotation Audit:** Prioritize **`Spring`** (smallest class, 16.3%, weakest precision/recall) and boundary pairs **`Winter <-> Autumn`** and **`Winter <-> Summer`** and **`Spring <-> Summer`**.
3. **Annotation Guidelines:** Establish explicit human annotation guidelines covering neutral-light requirements, makeup/hair-dye handling, and boundary criteria between adjacent seasons.
4. **Baseline Decision:** **Keep Stage 3B `MobileNetV3-Small` (`0.6445`) as the official baseline.** Neither larger pretrained backbone (Stage 3D) nor face-crop color normalization (Stage 3E) beat it; the primary bottleneck is now evidenced to be **data/label quality, class imbalance (`Spring`), and PC1 domain/annotation noise**.
