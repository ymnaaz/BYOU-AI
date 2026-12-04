# Stage 3G-0 — Non-Biometric Identity & Grouping Risk Report

**Method:** Strictly non-biometric (`SHA-256`, 64-bit `pHash`, 64-bit `dHash`, `32×32` grayscale cosine, `48`-bin HSV histogram cosine). **Zero biometric face recognition or face embeddings were executed.**

## Measured Facts
- Canonical `person_group`s audited: `1485`
- Exact `SHA-256` duplicates across different `person_group`s: **`0`**
- Total non-biometric candidate pairs flagged: **`6238`** (`NEAR_DUPLICATE_IMAGE = 1`, `POSSIBLE_SAME_PERSON = 6237`)
- Cross-source candidate pairs (`PC1/PC2/PC3`): **`2253`**
- Candidate pairs spanning DIFFERENT splits (`cross_split_risk = True`): **`3035`**
- Candidate pairs with differing class labels (`label_conflict_if_same = True`): **`4411`**

## Seed Cases Verification (Stage 3F Visual Observations)
- **`PC_PGROUP_0736` vs `PC_PGROUP_0737`:** `[{'person_group_a': 'PC_PGROUP_0736', 'sample_id_a': 'PC_03611', 'source_a': 'PC3', 'split_a': 'validation', 'label_a': 'Winter', 'person_group_b': 'PC_PGROUP_0737', 'sample_id_b': 'PC_03624', 'source_b': 'PC3', 'split_b': 'validation', 'label_b': 'Winter', 'phash_dist': 34, 'dhash_dist': 27, 'gray32_cosine': 0.1019, 'hsv_cosine': 0.9419, 'combined_visual_sim': 0.4379, 'cross_source': False, 'cross_split_risk': False, 'label_conflict_if_same': False, 'status': 'POSSIBLE_SAME_PERSON', 'evidence': 'STAGE3F_VISUAL_SEED_CASE', 'human_review_status': 'PENDING'}]`
- **`PC_00151` (PC1) vs `PC_00766` (PC2):** `[{'person_group_a': 'PC_PGROUP_0046', 'sample_id_a': 'PC_00153', 'source_a': 'PC1', 'split_a': 'validation', 'label_a': 'Summer', 'person_group_b': 'PC_PGROUP_0309', 'sample_id_b': 'PC_00766', 'source_b': 'PC2', 'split_b': 'validation', 'label_b': 'Summer', 'phash_dist': 24, 'dhash_dist': 26, 'gray32_cosine': 0.1911, 'hsv_cosine': 0.6345, 'combined_visual_sim': 0.3685, 'cross_source': True, 'cross_split_risk': False, 'label_conflict_if_same': False, 'status': 'POSSIBLE_SAME_PERSON', 'evidence': 'STAGE3F_VISUAL_SEED_CASE', 'human_review_status': 'PENDING'}]`

## Limitations & Recommendation
- Non-biometric hashes/histograms reliably catch near-duplicates and similar framing/lighting, but **cannot** reliably match different photos of the same person taken under different poses, lighting, or backgrounds (low recall on cross-pose celebrity photos).
- **Do NOT auto-merge `person_group`s.** All flagged pairs carry `status = POSSIBLE_SAME_PERSON` / `NEAR_DUPLICATE_IMAGE` and `human_review_status = PENDING`.
