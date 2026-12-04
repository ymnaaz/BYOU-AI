# Stage 3D Training Summary — Pretrained EfficientNetV2-S vs MobileNetV3-Small Baseline

**Selected Stage 3D Configuration:** `exp_b_pass_review__P2_half__group_aware_class_weighted__partial_finetune`  
**Architecture:** `timm` `tf_efficientnetv2_s` (`timm 1.0.31`, `780/780` backbone keys matched, 12-class head removed, fresh `Dropout(0.2) -> Linear(1280, 4)` head)  
**Original Checkpoint SHA-256:** `05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF` (**UNCHANGED**, `84,271,743` bytes)  
**Final Decision:** **`COMPARABLE`** — EfficientNetV2-S Test PASS+REVIEW Macro-F1 (0.6356) is within ±0.015 of MobileNetV3-Small (0.6445, delta=-0.0089), without decisive multi-domain improvement to justify ~13x larger backbone cost.

## Direct Comparison: Stage 3B MobileNetV3-Small vs Stage 3D EfficientNetV2-S

| Metric | Stage 3B MobileNetV3-Small | Stage 3D EfficientNetV2-S | Delta |
|---|---:|---:|---:|
| Val Common `PASS` Macro-F1 | 0.5603 | 0.6023 | +0.0420 |
| Test `PASS` Macro-F1 | 0.6373 | 0.6320 | -0.0053 |
| Test `PASS+REV` Macro-F1 | 0.6445 | 0.6356 | -0.0089 |
| Test `PASS+REV` Balanced Acc | 0.6533 | 0.6482 | -0.0051 |
| Test `PASS+REV` Person-Group Macro-F1 | 0.6027 | 0.5705 | -0.0322 |
| Spring F1 (`PASS+REV`) | 0.6000 | 0.5799 | -0.0201 |
| Summer F1 (`PASS+REV`) | 0.6383 | 0.6158 | -0.0225 |
| Autumn F1 (`PASS+REV`) | 0.6667 | 0.6611 | -0.0056 |
| Winter F1 (`PASS+REV`) | 0.6731 | 0.6855 | +0.0124 |
| PC1 Macro-F1 (`Test PASS`) | 0.2959 | 0.4634 | +0.1675 |
| PC2 Macro-F1 (`Test PASS`) | 0.6461 | 0.5284 | -0.1177 |
| PC3 Macro-F1 (`Test PASS`) | 0.6765 | 0.6486 | -0.0279 |

## All 16 Validation Experiments (Sorted by Common `PASS` Validation Macro-F1)

| Experiment ID | Best Ep | Val Native MF1 | Val Native PG MF1 | Val Common `PASS` MF1 | Time (s) |
|---|---:|---:|---:|---:|---:|
| `exp_b_pass_review__P2_half__group_aware_class_weighted__partial_finetune` | 1/8 | 0.5756 | 0.5534 | **0.6023** | 1004.4 |
| `exp_a_pass_only__P1_imagenet__group_aware_class_weighted__partial_finetune` | 4/8 | 0.5841 | 0.5186 | **0.5841** | 545.7 |
| `exp_b_pass_review__P1_imagenet__group_aware_class_weighted__partial_finetune` | 6/8 | 0.6142 | 0.5827 | **0.5834** | 1100.0 |
| `exp_b_pass_review__P1_imagenet__group_capped_sampling_cw__partial_finetune` | 2/8 | 0.6000 | 0.5429 | **0.5676** | 3866.0 |
| `exp_a_pass_only__P1_imagenet__group_capped_sampling_cw__frozen_backbone` | 11/15 | 0.5664 | 0.5517 | **0.5664** | 6.7 |
| `exp_b_pass_review__P1_imagenet__group_aware_class_weighted__frozen_backbone` | 5/15 | 0.5700 | 0.5420 | **0.5623** | 9.1 |
| `exp_a_pass_only__P1_imagenet__group_aware_class_weighted__frozen_backbone` | 9/15 | 0.5562 | 0.5481 | **0.5562** | 5.4 |
| `exp_a_pass_only__P1_imagenet__group_capped_sampling_cw__partial_finetune` | 6/8 | 0.5512 | 0.5317 | **0.5512** | 395.4 |
| `exp_a_pass_only__P2_half__group_capped_sampling_cw__partial_finetune` | 7/8 | 0.5486 | 0.5265 | **0.5486** | 11690.9 |
| `exp_b_pass_review__P1_imagenet__group_capped_sampling_cw__frozen_backbone` | 7/15 | 0.5675 | 0.4956 | **0.5454** | 5.2 |
| `exp_a_pass_only__P2_half__group_aware_class_weighted__partial_finetune` | 3/8 | 0.5423 | 0.5668 | **0.5423** | 491.3 |
| `exp_b_pass_review__P2_half__group_capped_sampling_cw__partial_finetune` | 2/8 | 0.5612 | 0.5017 | **0.5418** | 479.0 |
| `exp_b_pass_review__P2_half__group_aware_class_weighted__frozen_backbone` | 6/15 | 0.5240 | 0.5216 | **0.5246** | 6.8 |
| `exp_b_pass_review__P2_half__group_capped_sampling_cw__frozen_backbone` | 7/15 | 0.5237 | 0.4883 | **0.5119** | 4.8 |
| `exp_a_pass_only__P2_half__group_aware_class_weighted__frozen_backbone` | 2/15 | 0.5035 | 0.4845 | **0.5035** | 5.0 |
| `exp_a_pass_only__P2_half__group_capped_sampling_cw__frozen_backbone` | 4/15 | 0.4955 | 0.4924 | **0.4955** | 3.8 |
