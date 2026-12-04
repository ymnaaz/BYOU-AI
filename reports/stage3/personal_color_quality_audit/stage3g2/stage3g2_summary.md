# Ringkasan Status Stage 3G-2 — Pilot Double Review (`30` Sampel)

**Status Stage 3G-2 Fase 1:** **`PREPARED` (SELESAI)**  
**Status Stage 3G-2 Fase 2:** **`WAITING FOR HUMAN ANNOTATION`**  
**Status Reviewer A (`REV_A`):** **`NOT_STARTED`** (`0 / 30` respons)  
**Status Reviewer B (`REV_B`):** **`NOT_STARTED`** (`0 / 30` respons)  
**Total Respons Diterima:** **`0 / 60`**  
**Ruang Lingkup MVP v1:** `Face Detection`, `Skin Tone Classification`, `Personal Color Classification` (`Undertone Classification` tetap **`PENDING / DEFERRED`**)  
**Baseline Resmi Tetap:** Stage 3B `MobileNetV3-Small` (`Test PASS+REVIEW Macro-F1 = 0.6445`, `BalAcc = 0.6533` — tidak berubah)

## Status Kesiapan Sistem Pengumpulan & Monitoring (Final Preparation)
- `reviewer_progress_report.md` — laporan monitoring progres resmi (`0/30` Rev A, `0/30` Rev B, daftar 30 ID belum dikumpulkan, aturan penerimaan respons asli).
- `reviewer_response_tracker.csv` — pelacakan `30/30` `anonymous_id` (seluruhnya `NOT_STARTED`, `0` tanggal fiktif).
- `response_submission_guide.md` — panduan ekspor Google Forms, pemetaan tepat `27` kolom codebook, penanganan `NA`, pencegahan duplikasi, dan penguncian file mentah.
- `analysis_plan.md` — rencana analisis agreement & evaluasi instrumen (belum dijalankan).
- `src/validate_stage3g2_responses.py` — validator otomatis 30 ID, 27 kolom, aturan kondisional, dan immutability aset.
- Paket Reviewer A (`reviewer_a/`) & Reviewer B (`reviewer_b/`) dengan `30/30` gambar `REV_XXXX.jpg` byte-identical + `coordinator/anonymous_id_mapping.csv` terpisah.

## Protokol Langkah Berikutnya
1. Bagikan paket blinded kepada Reviewer A dan Reviewer B (dan buat 2 salinan Google Forms manual sesuai `review_package_instructions.md` bila memakai Google Forms).
2. Setelah kedua reviewer menyerahkan masing-masing `30` respons asli, simpan arsip mentah read-only lalu masukkan ke `reviewer_a/annotations.csv` & `reviewer_b/annotations.csv`.
3. Jalankan `src/validate_stage3g2_responses.py` dan laporkan hasil validasi terlebih dahulu sebelum memulai analisis agreement Fase 2 atas instruksi eksplisit Anda.
