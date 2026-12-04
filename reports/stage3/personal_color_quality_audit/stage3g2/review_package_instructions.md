# Petunjuk Pelaksanaan Pilot Double Review — Stage 3G-2 (`30` Sampel)

**Kepada:** Reviewer A (`REV_A`) dan Reviewer B (`REV_B`)  
**Isi Paket Anda:**
- `images/` — 30 gambar potret kanonis dengan nama anonim (`REV_XXXX.jpg`), identik 100% tanpa perubahan warna.
- `sample_list_revA.csv` / `sample_list_revB.csv` — daftar urutan 30 `review_id`.
- `annotation_guideline.md` — pedoman definisi 4 musim, prinsip anti-stereotip, dan aturan `Ambiguous` / `Cannot Assess`.
- `annotation_form.md` — daftar pertanyaan lengkap (Bagian A–F) untuk pengisian atau pemindahan ke Google Forms.
- `../annotations.csv` — template CSV kosong (`27` kolom) untuk mencatat respons Anda jika mengisi secara lokal (atau ekspor dari Google Forms).

---

## Aturan Wajib Sebelum & Selama Menilai

1. **Baca `annotation_guideline.md` hingga selesai** sebelum menilai gambar pertama.
2. **Matikan filter layar:** Nonaktifkan *Night Light*, *Blue Light Filter*, atau *True Tone* agar persepsi suhu warna konsisten.
3. **Penilaian Independen & Blinded:**
   - Kerjakan secara **terpisah**. Dilarang berdiskusi, saling melihat jawaban, atau mencari identitas subjek foto di internet sebelum seluruh 30 sampel selesai dan dikunci koordinator.
   - Isi `reviewer_id` dengan `REV_A` (untuk Reviewer A) atau `REV_B` (untuk Reviewer B).
   - Isi `dataset_source_visible` dengan `HIDDEN_BLINDED`.
   - **Jangan mengisi kolom `adjudication_status`** (dibiarkan kosong; diisi koordinator setelah kedua reviewer selesai).
4. **Pemisahan Pemeriksaan Teks (Bagian C) dari Penilaian Musim (Bagian D):**
   - Jika terdapat teks kategori/musim pada gambar (Latin maupun Hangul), catat lengkap di Bagian C dan pilih `FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE`. **Dilarang menggunakan teks tersebut sebagai bukti penentuan musim di Bagian D.**
5. **Jangan Memaksakan Kategori:**
   - Jika kualitas foto buruk/terdistorsi filter/lampu panggung → pilih `Cannot Assess / Tidak dapat dinilai`.
   - Jika foto layak tetapi berada tepat di batas dua musim → pilih `Ambiguous / Tidak cukup bukti` dan sebutkan 2 kandidat musim yang bersaing pada `difficulty_notes`.
6. **Batas Kelelahan:** Disarankan membagi 30 gambar menjadi 2 sesi (`15` + `15` gambar) dengan jeda minimal 10 menit.

## Panduan Pemindahan Manual ke Google Forms (Untuk Koordinator)

*(Catatan jujur: sistem tidak memiliki akses API Google Forms untuk membuat/membagikan form secara otomatis; koordinator perlu membuat 2 salinan Google Forms secara manual — **Form Reviewer A** dan **Form Reviewer B** — dengan pengaturan identik berikut.)*

1. Salin seluruh pertanyaan Bagian A–F dari `annotation_form.md` secara presisi (jangan menghapus pertanyaan atau opsi apa pun).
2. Pada **Bagian C**, buat tepat **3 Section terpisah** (`Section C1: text_present`, `Section C2: C2–C5 detail teks`, `Section C3: C6 leakage_flag_action`) dan aktifkan *Go to section based on answer* pada C1 (`Tidak ada` → Section C3; `Ada` → Section C2).
3. Nonaktifkan fitur *See summary charts and text responses* agar Reviewer A dan B tidak saling melihat respons.
4. Setelah kedua reviewer mengirim tepat `30` respons masing-masing (`60` total), ekspor ke `reviewer_a/annotations.csv` dan `reviewer_b/annotations.csv` sesuai urutan 27 kolom pada `pilot_form_template.csv` untuk memulai **Fase 2 — Analysis**.
