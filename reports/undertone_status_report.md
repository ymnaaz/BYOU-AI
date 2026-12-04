# Undertone Dataset Status & Limitations Report (`dataset/undertone_dataset 1`)

**Stage:** Tahap 1 — Dataset Audit & Technical Foundation  
**Target Directory:** `dataset/undertone_dataset 1`  
**Training Performed:** **NO** (Strictly prohibited in Stage 1)  
**Synthetic / Fake `Neutral` Labels Created:** **NO**

---

## 1. Current Inventory of `dataset/undertone_dataset 1`

| Subfolder | Image Count | Filenames | Format & Mode | Resolutions | Audit Finding |
|---|---:|---|---|---|---|
| `cool/` | **2** | `Screenshot 2026-11-30 042732.png`, `Screenshot 2026-11-30 043026.png` | PNG (`RGBA`) | `178×340`, `208×490` | Low-resolution cropped screenshots from a multi-panel illustration/comparison chart (visible white vertical divider strips and adjacent face edges at borders) |
| `warm/` | **2** | `Screenshot 2026-11-30 043131.png`, `Screenshot 2026-11-30 043158.png` | PNG (`RGBA`) | `158×346`, `158×404` | Low-resolution cropped screenshots of synthetic/illustrated half-faces |
| `neutral/` | **0** | *(empty directory)* | — | — | **Zero ground-truth samples** |
| **Total** | **4** | — | — | — | **Not viable for ML training or validation** |

---

## 2. Methodological Constraints & Governance Rules Enforced

In accordance with project engineering rules for BYOU-AI:

1. **No Undertone Model Training:** No classifier or statistical threshold calibration was trained on `undertone_dataset 1`.
2. **No Fake `Neutral` Labels:** The `neutral/` class has **0 ground-truth images**. We did **not** fabricate `Neutral` labels via probability thresholds, middle-ITA slicing, or synthetic color shifts.
3. **No 3-Class Conversion Without Ground Truth:** `undertone_dataset 1` is documented as an incomplete placeholder (`4` screenshot crops across 2 folders, `0` in `neutral/`).
4. **No Automatic Undertone Ground-Truth Inference from Personal Color Labels:**
   - While 4-season Personal Color conventions associate `Spring`/`Autumn` with warm palettes and `Summer`/`Winter` with cool palettes, 4-season labels **cannot** establish 3-class (`Warm` / `Cool` / `Neutral`) ground truth—especially for neutral-leaning sub-seasons (e.g., Soft Autumn, Soft Summer, Bright Spring, Dark Winter in 12-season Armocromia) or noisy crowdsourced Roboflow annotations.
   - Accordingly, the unified `dataset/manifests/personal_color_manifest.csv` records **Personal Color season classes only (`Spring`, `Summer`, `Autumn`, `Winter`)** and does **not** inject fabricated 3-class Undertone labels.

---

## 3. Requirements Before Undertone Supervised Training Can Proceed (Future Stages)

- Collect or license a verified, consent-compliant real-face dataset containing **real camera photographs** (not UI screenshots or AI illustrations) with explicit dermatological/colorist ground-truth annotations across `Warm`, `Cool`, and `Neutral`, including `person_id` metadata for group-based splitting.
- Until verified 3-class ground truth exists, Undertone estimation in the legacy baseline (`determine_undertone` in `src/skintone_undertone_engine.py`) must remain clearly documented as a **rule-based CIE-L\*a\*b\* chromatic heuristic**, not a trained 3-class ML model.
