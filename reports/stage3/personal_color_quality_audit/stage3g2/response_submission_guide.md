# Panduan Penyerahan & Manajemen Respons Reviewer — Stage 3G-2

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Target Pengumpulan:** `30` respons asli Reviewer A (`REV_A`) + `30` respons asli Reviewer B (`REV_B`) = `60` respons total.

---

## 1. Cara Reviewer Mengumpulkan Jawaban

1. Reviewer A (`REV_A`) dan Reviewer B (`REV_B`) mengerjakan penilaian secara **independen dan blinded** melalui salinan Google Forms masing-masing (atau langsung pada template lokal `annotations.csv` jika tidak memakai Google Forms).
2. Setelah seluruh `30` sampel selesai dinilai, masing-masing reviewer memberitahu koordinator bahwa pengisian telah selesai dan **tidak mengubah jawaban lagi**.

## 2. Format Ekspor Google Forms ke CSV

1. Buka Google Forms **Form Reviewer A** → tab **Responses** → ikon **Link to Sheets** → **File → Download → Comma Separated Values (.csv)**.
2. Ulangi langkah yang sama untuk **Form Reviewer B**.
3. **Penguncian File Mentah (Wajib untuk Audit Trail):**
   - Simpan ekspor mentah asli (jangan diedit!) ke:
     - `reports/stage3/personal_color_quality_audit/stage3g2/reviewer_a/raw_export_revA.csv`
     - `reports/stage3/personal_color_quality_audit/stage3g2/reviewer_b/raw_export_revB.csv`
   - **Dilarang menimpa** file ekspor mentah setelah dikumpulkan.

## 3. Cara Memindahkan Respons ke `annotations.csv` (27 Kolom Codebook)

Salin respons terstruktur ke `reviewer_a/annotations.csv` dan `reviewer_b/annotations.csv` dengan mempertahankan **tepat `27` kolom** sesuai `stage3g1/annotation_codebook.md`:

1. `reviewer_id`, `review_id`, `annotation_date`, `dataset_source_visible`, `section_a_notes`
2. `face_clarity`, `lighting_adequacy`, `filter_color_shift`, `makeup_strength`, `visual_usability`, `multiple_faces`
3. `text_present`, `text_types`, `text_label_leakage_risk`, `text_language`, `observed_text_transcript`, `leakage_flag_action`
4. `personal_color_category`, `observed_color_dimensions`, `visual_evidence_notes`, `difficulty_factors`, `difficulty_notes`
5. `confidence_score`, `confidence_reason`
6. `final_decision`, `final_decision_reason`, `adjudication_status`

**Aturan Penting Pemindahan:**
- **Hapus kolom `Timestamp` bawaan Google Forms** saat memetakan ke `annotations.csv` (simpan tetap di `raw_export_*.csv`), dan gunakan `annotation_date` berformat `YYYY-MM-DD`.
- **Multi-select (Checkboxes):** Google Forms mengekspor pilihan ganda dengan pemisah koma (`, `). Konversikan pemisah antar-opsi menjadi **titik koma (`;`)** sesuai `annotation_codebook.md` agar tidak bentrok dengan koma di dalam teks.
- **Nilai Kosong & Kondisional:**
  - Jika `text_present == Tidak ada`, isi `text_types`, `text_label_leakage_risk`, `text_language`, dan `observed_text_transcript` dengan `NA` serta `leakage_flag_action = NONE`.
  - Biarkan `adjudication_status` **kosong** pada tahap pengumpulan independen.
- **Pencegahan Duplikasi:** Pastikan setiap `review_id` (`REV_XXXX`) muncul **tepat 1 kali** pada masing-masing file (`30` unik di Reviewer A dan `30` unik di Reviewer B). Jika reviewer tidak sengaja mengirim ganda di Google Forms, catat di `pilot_execution_log.md` dan simpan hanya entri final yang dikonfirmasi reviewer tanpa menghapus `raw_export_*.csv`.

## 4. Validasi Otomatis Sebelum Analisis Fase 2

Setelah kedua file terisi, jalankan validator resmi:
```powershell
& "D:\Semester 5\IPPL\BYOU-AI\.venv\Scripts\python.exe" "D:\Semester 5\IPPL\BYOU-AI\src\validate_stage3g2_responses.py"
```
Analisis Fase 2 hanya boleh dimulai setelah validator melaporkan **`PASS`** untuk kedua reviewer dan `reviewer_response_tracker.csv` seluruhnya berstatus `VALIDATED`.
