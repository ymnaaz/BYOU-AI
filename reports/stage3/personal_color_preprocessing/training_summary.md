# Stage 3E Training Summary — Personal Color Preprocessing & Robustness Experiment

**Architecture:** `MobileNetV3-Small` (identical to Stage 3B)  
**Baseline P0 Reproduction:** `Test PASS+REV Macro-F1 = 0.6445` (Expected `0.6445`, diff `0.000000` — **PASS**)  
**Selected Stage 3E Candidate (via Validation ONLY):** `exp_b_pass_review__P1_gray_world_wb__group_capped_sampling_cw`  
**Decision:** **`NOT BETTER`** — Test PASS+REVIEW Macro-F1 (0.5822) did not beat Stage 3B baseline (0.6445, delta=-0.0623; PG=0.5457 vs 0.6027).

## Preprocessing Ablation Table (P0–P4)

| Preprocessing | Val Common `PASS` MF1 | Test `PASS+REV` MF1 | PG MF1 | PC1 (`PASS`) | PC2 (`PASS`) | PC3 (`PASS`) | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `P0_baseline` | 0.5603 | 0.6445 | 0.6027 | 0.2959 | 0.6461 | 0.6765 | Stage 3B Benchmark |
| `P1_gray_world_wb` | 0.5867 | 0.5822 | 0.5457 | 0.1947 | 0.5771 | 0.6326 | Selected Final Stage 3E |
| `P2_mild_contrast` | 0.5702 | — | — | — | — | — | Not selected via Val (Test locked) |
| `P3_wb_plus_contrast` | 0.5839 | — | — | — | — | — | Not selected via Val (Test locked) |
| `P4_lab_l_norm` | 0.5347 | — | — | — | — | — | Not selected via Val (Test locked) |

## Domain-Shift Comparison (Stage 3B vs Selected Stage 3E on `Test PASS`)

| Dataset | Count | Stage 3B Baseline | Stage 3E Selected | Delta |
|---|---:|---:|---:|---:|
| PC1 | 47 | 0.2959 | 0.1947 | -0.1012 |
| PC2 | 38 | 0.6461 | 0.5771 | -0.0690 |
| PC3 | 280 | 0.6765 | 0.6326 | -0.0439 |

- **Overall Test `PASS+REVIEW` Macro-F1:** `0.5822` vs Stage 3B `0.6445` (`-0.0623`)
- **Overall Test `PASS+REVIEW` Person-Group Macro-F1:** `0.5457` vs Stage 3B `0.6027` (`-0.0570`)
