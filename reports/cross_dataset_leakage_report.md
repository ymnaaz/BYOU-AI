# Cross-Dataset Duplicate & Data Leakage Report (PC Datasets 1, 2, and 3)

**Stage:** Tahap 1 — Dataset Audit & Technical Foundation  
**Scope:** All **7,914** Personal Color images (`531` PC1 + `613` PC2 + `6,770` PC3)  
**Detailed Pair Artifact:** [cross_dataset_duplicates.csv](file:///d:/Semester%205/IPPL/BYOU-AI/reports/cross_dataset_duplicates.csv)

---

## 1. Methodology

Every readable image across Personal Color Datasets 1, 2, and 3 (`7,914` total) was compared pairwise across `31,311,741` image pairs using a three-tier pipeline:

1. **Exact File Hash (`SHA-256`):** Detects byte-identical files.
2. **Exact Decoded Pixel Hash (`MD5` on raw RGB tensor):** Detects identical pixel arrays even if JPEG headers/EXIF differ.
3. **Orientation- & Flip-Invariant Perceptual Hashing (`D4` 64-bit `pHash` + Structural Verification):**
   - Computes 64-bit `pHash` across all **8 dihedral symmetries (`D4`)**: `orig`, `rot90_cw`, `rot180`, `rot270_cw`, `flip_h`, `flip_v`, `transpose`, `transverse`.
   - Screens all cross-group pairs with minimum `D4` Hamming distance `<= 10`.
   - Verifies every candidate pair using **central `64×64` RGB Pearson correlation (`rgb_corr`) + Sobel gradient magnitude correlation (`grad_corr`)** across `D4` alignments to separate **true same-photo / consecutive-frame duplicates** from **false-positive studio silhouette matches** (two different people photographed with centered oval faces against flat studio backdrops).

---

## 2. Quantitative Summary

| Leakage / Duplicate Category | Pair Count | Merged into Same `person_group`? | Notes |
|---|---:|---|---|
| **Cross-dataset exact `SHA-256` (`PC1` vs `PC2` vs `PC3`)** | **0** | N/A | Zero byte-identical files shared across datasets |
| **Cross-dataset exact pixel `MD5` (`PC1` vs `PC2` vs `PC3`)** | **0** | N/A | Zero pixel-identical files shared across datasets |
| **Cross-dataset verified perceptual same-source (`D4` + structural)** | **0** | N/A | Datasets originate from distinct sources (PC1: 2022 Roboflow; PC2: Korean celebrity/draping; PC3: Pantone/Spanish 2025) |
| **Cross-dataset low-frequency silhouette candidates (`pHash <= 10`, `rgb_corr < 0.90`)** | **201** | No (logged for transparency) | Visually verified as different individuals sharing centered portrait framing (`142` have differing season labels, confirming distinct subjects) |
| **Intra-dataset exact `SHA-256` / pixel duplicates (within `PC3`)** | **142 pairs (`138` extra files)** | **Yes** (already same `source_group`) | Caused by `0%` crop collisions in PC3 Roboflow export |
| **Intra-dataset cross-prefix verified same-source / same-person pairs** | **6 pairs** | **Yes (`person_group` merged)** | `1` pair in PC2 + `5` pairs in PC3 (see Section 3) |

---

## 3. Verified Cross-Prefix Same-Person / Same-Source Overlaps Resolved

Our audit uncovered **6 hidden same-person / same-photo overlaps** where different filename prefixes hid the same underlying subject or photograph:

| # | Dataset | Source Group A (`orig_split`, `class`) | Source Group B (`orig_split`, `class`) | `pHash` Dist | `rgb_corr` | Finding & Resolution |
|---:|---|---|---|---:|---:|---|
| 1 | **PC3** | `PC3_SRC_0480` (`train`, `Winter`) — `Captura...19-36-05` | `PC3_SRC_0503` (`valid`, `Winter`) — `Captura...19-48-01` | 4 | `0.9589` | **Same selfie screenshotted twice** -> Merged into one `person_group` (fixed original train/valid leak) |
| 2 | **PC3** | `PC3_SRC_0065` (`train`, `Winter`) — `Captura...16-54-05` | `PC3_SRC_0166` (`valid`, `Winter`) — `Captura...17-24-14` | 10 | `0.9024` | **Same woman (pearl earring) screenshotted twice** -> Merged into one `person_group` (fixed original train/valid leak) |
| 3 | **PC3** | `PC3_SRC_0068` (`train`, `Autumn`) — `Captura...16-54-45` | `PC3_SRC_0145` (`train`, `Autumn`) — `Captura...17-19-53` | 6 | `0.9274` | **Same woman (upright vs 180° inverted)** -> Merged into one `person_group` |
| 4 | **PC3** | `PC3_SRC_0898` (`train`, `Winter`) — `Captura...15-20-17` | `PC3_SRC_0900` (`train`, `Winter`) — `Captura...15-21-51` | 2 | `0.9283` | **Same outdoor redhead selfie screenshotted twice** -> Merged into one `person_group` |
| 5 | **PC2** | `PC2_SRC_0184` (`train`, `Spring`) — `spr-8-_PNG` | `PC2_SRC_0186` (`train`, `Spring`) — `spr-9-_PNG` | 10 | `0.9166` | **Consecutive video frames of same draping client** -> Merged into one `person_group` |
| 6 | **PC3** | `PC3_SRC_0015` (`train`, `Winter`) — `Captura...16-28-05` (`9` imgs) | `PC3_SRC_0162` (`train`, `Autumn`) — `Captura...17-23-24` (`3` imgs) | 6 | `0.9237` | **Contradictory label on identical Pantone photo (`Winter` vs `Autumn`)** -> Merged & marked `split = 'excluded'` (`12` imgs) |

Additionally, in **PC1** (`43` prefixes originally leaking across Roboflow splits) and **PC3** (`7` root prefixes originally leaking across `train`/`valid`/`test`), all augmented siblings are now locked into unified `person_group` clusters with **`0` split overlap**.

---

## 4. Unresolved Risks & Honest Limitations

1. **No Biometric Subject Identity Metadata Across Different Photoshoots:**
   - None of PC Dataset 1, 2, or 3 provides ground-truth subject IDs (unlike `skintone_dataset 1`, which encodes subject names/IDs).
   - If the **same celebrity** in Dataset 2 (or the same model across PC1/PC2/PC3) appears in **two completely different photoshoots, hairstyles, poses, and backgrounds**, perceptual hashing and structural correlation cannot link them without a deep face-recognition embedding model (e.g., ArcFace/InsightFace).
   - Per Stage 1 rules, we **do not invent or guess person identities** where visual/metadata proof is absent.
2. **Duplicate Redundancy Inside Training Batches:**
   - PC3 still has up to **9 augmented variants per root photo** (including `138` byte-identical copies and `47%` 90°/180° rotated variants). Even with zero train/test leakage, feeding all 9 variants uncurated during future training would overweight PC3 subjects relative to PC1/PC2 unless `source_group`-balanced sampling or deduplication is used in Stage 2+.
