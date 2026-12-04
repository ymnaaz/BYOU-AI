# Ruang Lingkup Resmi AI BYOU (MVP v1)

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Status Dokumen:** Penetapan Resmi Arah Pengembangan MVP v1  
**Catatan Historis:** Dokumen ini menetapkan ruang lingkup aktif BYOU-AI MVP v1 (menggantikan cakupan awal historis pada `RENCANA_PENGEMBANGAN_COCOKIN_AI.md` tanpa menghapus arsip penelitian yang sudah ada).

---

## 1. Komponen yang MASUK MVP v1

### A. Face Detection — `IN SCOPE (MVP)`
- **Fungsi:**
  - Mendeteksi keberadaan wajah pada foto pengguna.
  - Menentukan posisi dan bounding box area wajah.
  - Menjadi fondasi bagi *face crop* dan ekstraksi *Skin ROI*.
- **Batasan Privasi:** **TIDAK** melakukan *Face Recognition* ataupun identifikasi identitas individu.

### B. Skin Tone Classification — `IN SCOPE (MVP)`
- **Fungsi:**
  - Mengklasifikasikan Skin Tone (`Light`, `Medium`, `Deep`) menggunakan pipeline preprocessing Stage 2 dan ekstraksi Skin ROI.
- **Referensi Baseline Saat Ini (Stage 3A):** `HistGradientBoostingClassifier` (`Val Macro-F1 = 0.7005`, `Test Macro-F1 = 0.6571`, `Test Deep Recall = 0.9524`).
- **Status Kesiapan:** Baseline penelitian — tetap melalui tahap evaluasi dan peningkatan model (Stage 4–5) sebelum dianggap siap produksi.

### C. Personal Color Classification — `IN SCOPE (MVP)`
- **Fungsi:**
  - Mengklasifikasikan Personal Color ke dalam **4 kategori**: `Spring`, `Summer`, `Autumn`, `Winter`.
- **Baseline Resmi Pembanding (Stage 3B):**
  - Model: `MobileNetV3-Small` (`group_capped_sampling_cw`, `seed = 42`, reproducible bit-exact)
  - `Test PASS+REVIEW Macro-F1`: **`0.6445`**
  - `Test PASS+REVIEW Balanced Accuracy`: **`0.6533`**
  - `Test PASS Macro-F1`: `0.6373` | `Person-Group Macro-F1`: `0.6027`
- **Catatan Penting:** Angka Stage 3B adalah **baseline penelitian**, **bukan** klaim kesiapan produksi. Seluruh hasil eksperimen pembanding (Stage 3C–3F) tetap dipertahankan sebagai catatan ilmiah resmi.

---

## 2. Komponen yang DITUNDA (*Out of Scope for MVP v1*)

### D. Undertone Classification — `PENDING / DEFERRED`
- **Status:** Ditunda sementara hingga pasca-MVP v1 (tetap menjadi bagian visi jangka panjang BYOU).
- **Alasan:** Dataset Undertone belum memadai (jumlah sampel sangat terbatas dan belum ada representasi kelas `Neutral` yang dapat dipertanggungjawabkan).
- **Aturan Wajib MVP:** Tidak melatih, tidak memprediksi, tidak mengarang label Undertone, dan **tidak** menjadikan Undertone sebagai dependensi pipeline MVP. (Detail lengkap lihat `deferred_features.md`).
