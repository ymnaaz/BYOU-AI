# Stage 3C — Pretrained Checkpoint Forensic & Compatibility Audit

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Target Checkpoint (READ-ONLY):** `models/pretrained_reference/armocromia_12season_effnetv2s.pth`  
**Audit Status:** **CONDITIONAL**  
**Training / Fine-Tuning Performed:** **NO (Zero weight updates, zero optimizer steps)**

---

## Bagian A — Checkpoint File Integrity & Structure Audit

### A1. File Integrity (Before vs After Audit)
| Field | Before Audit | After Audit | Status |
|---|---|---|---|
| **Path** | `models/pretrained_reference/armocromia_12season_effnetv2s.pth` | `models/pretrained_reference/armocromia_12season_effnetv2s.pth` | READ-ONLY |
| **File Size** | `84,271,743` bytes | `84,271,743` bytes | `PASS` (Expected `84,271,743`) |
| **SHA-256** | `05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF` | `05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF` | `PASS` |
| **Modified Time** | `2026-11-30T04:05:03.912253+08:00` | `2026-11-30T04:05:03.912253+08:00` | UNCHANGED |
| **Container** | PyTorch ZIP (`magic=504b0304`, `793` entries) | — | Internal archive prefix: **`best_seasonal_model_b0/`** |

> [!NOTE]
> Forensic finding: internal PyTorch ZIP root directory is named **`best_seasonal_model_b0/`**, indicating the file was originally exported as `best_seasonal_model_b0.pth` before being renamed to `armocromia_12season_effnetv2s.pth`. Despite the `_b0` archive name, the tensor shapes prove the backbone is **EfficientNetV2-S**, not EfficientNet-B0.

### A2. Safe Loading & Top-Level Object
- **Safe Load (`torch.load(..., map_location="cpu", weights_only=True)`):** **`SUCCESS`** (no unsafe pickle execution required).
- **Top-Level Type:** `collections.OrderedDict` (pure `state_dict`, **NOT** a full serialized model and **NO** metadata wrapper dict).
- **Non-Tensor Metadata Keys:** **`0`** (no embedded class names, preprocessing config, resolution, normalization, or training args).

### A3. State Dictionary Summary
- **Total Tensors:** `789` (`678` `torch.float32` + `111` `torch.int64` `num_batches_tracked` scalars).
- **Total Elements (incl. BN buffers):** `20,995,547` (`20,840,540` learnable parameters + `155,007` BN buffer elements).
- **NaN / Inf Tensors:** `0` NaN, `0` Inf (all weights finite).
- **Top-Level Key Prefixes:** `{'conv_stem': 1, 'bn1': 5, 'blocks': 768, 'conv_head': 1, 'bn2': 5, 'classifier': 9}`
- **BatchNorm `num_batches_tracked` Clues:** `bn1 = 2499`, `bn2 = 2499`, `classifier.1 = 2499` (backbone and custom head were trained/fine-tuned together for the same number of batches).
- Full 789-tensor dump saved in [pretrained_checkpoint_architecture.txt](file:///d:/Semester%205/IPPL/BYOU-AI/reports/stage3/pretrained_checkpoint_architecture.txt).

---

## Bagian B — Architecture Identification

- **Backbone Identity:** **Confirmed `EfficientNetV2-S` (timm naming convention: `conv_stem`, `bn1`, `blocks.0..5`, `conv_head`, `bn2`)**:
  - `conv_stem`: `3 -> 24` (`3x3`)
  - `blocks.0`: `2` × FusedMBConv (`24 -> 24`)
  - `blocks.1`: `4` × FusedMBConv (`24 -> 48`)
  - `blocks.2`: `4` × FusedMBConv (`48 -> 64`)
  - `blocks.3`: `6` × MBConv+SE (`64 -> 128`)
  - `blocks.4`: `9` × MBConv+SE (`128 -> 160`)
  - `blocks.5`: `15` × MBConv+SE (`160 -> 256`)
  - `conv_head`: `256 -> 1280` (`1x1`) + `bn2` (`1280`)
- **Direct Compatibility with `torchvision.models.efficientnet_v2_s(num_classes=12)` (`strict=False` audit):**
  - **Direct key-name match:** `2 / 782` (**`0.26%`**)
  - **Direct name + shape match:** `0 / 782` (**`0.0%`**)
  - **Missing keys:** `672` | **Unexpected keys:** `787` | **Shape mismatches:** `2` (`classifier.1.weight` & `classifier.1.bias`).
  - **Sequential Backbone Tensor Isomorphism:** **`780 / 780` (`100.0%`)** backbone tensors match `EfficientNetV2-S` shapes & dtypes in exact order (`20,331,470` elements).
- **Critical Finding:** The checkpoint is **NOT** directly loadable into `torchvision.models.efficientnet_v2_s` because it was created with **`timm`** (which is currently **NOT installed** in `.venv`) AND uses a **custom 5-layer classifier head**. Furthermore, `timm`'s `tf_efficientnetv2_s` uses TensorFlow asymmetric SAME padding (`conv2d_same`) which differs subtly from `torchvision`'s symmetric padding.

---

## Bagian C & D — Classifier Head & 12-Season vs 4-Season Compatibility

- **Custom Classifier Head (`9` tensors, `664,077` elements):**
  - `classifier.0`: `Linear(1280 -> 512)`
  - `classifier.1`: `BatchNorm1d(512)`
  - `classifier.2`: **`UNKNOWN` parameterless layer** (likely Activation `ReLU`/`SiLU`/`GELU` or `Dropout`)
  - `classifier.3`: **`UNKNOWN` parameterless layer** (likely `Dropout` or Activation)
  - `classifier.4`: `Linear(512 -> 12)` (**`12` output neurons confirmed**)
- **`CLASS ORDER: UNKNOWN`** — Zero label metadata exists in the `.pth` file or anywhere in the local repository.
- **12-Season → 4-Season Zero-Shot Mapping Status:** **`UNKNOWN`** (CANNOT be mapped validly without verified 12-class order & sub-season semantics).
- **Backbone-Only Transfer Compatibility:** **`CONDITIONALLY COMPATIBLE`** — If the unverified 12-class head is discarded and replaced with a new 4-class head trained on BYOU splits, unknown class order is bypassed.

---

## Bagian E — Input Resolution & Preprocessing Audit

| Parameter | Status | Notes |
|---|---|---|
| Input resolution | **`UNKNOWN`** | Not stored in checkpoint (common `timm` EfficientNetV2-S defaults are `300×300` / `384×384`, unverified here) |
| Color order (RGB/BGR) | **`UNKNOWN`** | Assumed RGB in standard PyTorch/timm pipelines, unverified |
| Channel count | **`3`** | Verified from `conv_stem.weight` shape `[24, 3, 3, 3]` |
| Normalization mean / std | **`UNKNOWN`** | Not stored (`timm` `tf_efficientnetv2_s` commonly uses `[0.5, 0.5, 0.5]` or ImageNet `[0.485, 0.456, 0.406]`, unverified) |
| Resize / Center Crop / Face Crop | **`UNKNOWN`** | Not stored; must be ablated on validation if used as backbone |

---

## Bagian F — Inference-Only Smoke Test

- **Status:** **`PASS`** (`8` Stage 2 `PASS` validation face crops, 2 per BYOU season).
- **Input / Output Shapes:** `[8, 3, 256, 256]` → `[8, 12]`
- **Numerical Health:** `has_nan = False`, `has_inf = False`, `all_prob_sums_valid = True`.
- **Strict Caveat:** Technical forward-pass smoke test ONLY using sequential 780-tensor backbone remapping into torchvision efficientnet_v2_s + assumed SiLU activation at classifier.2 + 256x256 ImageNet norm. Do NOT interpret unmapped indices as accuracy or season predictions.

---

## Bagian G & H — Domain Compatibility & Safe Comparison with Stage 3B Baseline

### Domain Shift Risk (Checkpoint Domain vs BYOU Domain)
- **Checkpoint Domain:** Unknown training dataset, demographics, lighting, makeup, camera, and crop framing (Armocromia 12-season models are frequently trained on European/Western celebrity or studio portraits).
- **BYOU Domain (Stage 1–3B):**
  - `PC1` (6.7%): celebrity/editorial, heavy stage lighting & makeup (Stage 3B baseline `PC1 Macro-F1 = 0.2959`).
  - `PC2` (7.7%): natural Korean portraits (Stage 3B baseline `PC2 Macro-F1 = 0.6461`).
  - `PC3` (85.5%): Pantone SkinTone studio portraits with 9× augmentation (Stage 3B baseline `PC3 Macro-F1 = 0.6765`; overall Test `PASS+REVIEW Macro-F1 = 0.6445`, `Person-Group Macro-F1 = 0.6027`).
- **Identified Risks:** Demographic shift, lighting/white-balance shift, crop-framing mismatch (`256×256` BYOU tight face+hair crop vs unknown checkpoint framing), preprocessing mismatch (`[0.5]` vs ImageNet mean/std), and 12-season vs 4-season label taxonomy mismatch.

### Bagian H — Safe Validation Comparison with Stage 3B Baseline
- **Status:** **`SKIPPED` (by design per Stage 3C rules)** because `CLASS ORDER: UNKNOWN`, `classifier.2/3` activation is unverified, and preprocessing mean/std/resolution are `UNKNOWN`. Running zero-shot 12→4 accuracy comparison without verified class order would be scientifically invalid.

---

## Bagian I — Keputusan & Rekomendasi Akhir

1. **Technical compatibility:** `PASS — Safe weights_only=True load; pure OrderedDict of 789 finite tensors; zero arbitrary objects.`
2. **Architecture compatibility:** `CONDITIONAL — Backbone is 100% EfficientNetV2-S (780/780 sequential shape match), but saved with timm naming (0% direct shape match with torchvision) + custom 5-layer head whose classifier.2/3 activation/dropout cannot be verified; timm is not installed yet.`
3. **Label compatibility (12→4):** `UNKNOWN — 12 output classes confirmed, but CLASS ORDER: UNKNOWN (no metadata or local label map). Zero-shot 12->4 mapping is NOT valid; only backbone-only transfer (replacing the 12-class head) is valid.`
4. **Preprocessing compatibility:** `UNKNOWN — Input resolution, RGB/BGR order, normalization mean/std, and crop strategy are not embedded; must be empirically ablated on validation if used as backbone.`
5. **Domain compatibility:** `UNVERIFIED / MODERATE-HIGH RISK — Checkpoint training domain is undocumented; potential demographic, lighting, crop-framing, and taxonomy shift relative to BYOU PC1/PC2/PC3.`
6. **Fine-tuning readiness:** **`CONDITIONALLY READY`**
7. **Recommended next step:** **Option B (controlled backbone-only comparison against Stage 3B MobileNetV3-Small baseline): ONLY if approved for Stage 3D, install `timm` to load the 780 backbone weights with exact tf_efficientnetv2_s padding/BN, discard the unverified 12-class custom head, attach a fresh 4-class BYOU head, ablate normalization ([0.5] vs ImageNet) on validation, and compare fairly against MobileNetV3-Small on the exact same zero-leakage split. Do NOT use zero-shot 12-class inference or adopt it as primary backbone until it beats MobileNetV3-Small without shortcuts.**
