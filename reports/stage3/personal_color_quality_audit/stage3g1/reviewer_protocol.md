# Protokol Dua Reviewer & Adjudication (`Stage 3G-1`)

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Instrumen Terkait:** `annotation_guideline.md`, `annotation_form.md`, `annotation_codebook.md`, `pilot_form_template.csv`  
**Status:** Prosedur tertulis siap ditinjau — **pilot review (`Stage 3G-2`) belum dijalankan**.

---

## 1. Alur Prosedur Dua Reviewer Independen

1. **Persiapan Paket Sampel Anonim (oleh Koordinator):**
   - Ambil daftar sampel dari `stage3g0_review_queue_design.csv` (untuk pilot `Stage 3G-2`: `30` `person_group` dengan `pilot_30_member == True`, terdiri dari `10` PC1, `10` PC2, `10` PC3 — seluruhnya dari `TRAIN_REVIEW`, `0` dari `test`).
   - Pastikan **tidak ada** nama file asli, `true_label`, prediksi model Stage 3B/3D/3E, confidence model, maupun metadata split pada nama file atau folder yang dilihat reviewer. File gambar disajikan hanya dengan nama `REV_XXXX.jpg`.
   - **Karantina Risiko Khusus (`PC_PGROUP_0336` & `PC_PGROUP_0359`):** Terverifikasi bahwa `PC_PGROUP_0336` (`train`) dan `PC_PGROUP_0359` (`test`) **TIDAK** masuk dalam 30 sampel pilot. Keduanya tetap dicatat sebagai risiko duplikasi lintas-split terpisah dan dilarang dimasukkan ke pilot sebelum ada keputusan tata kelola khusus.
2. **Pembacaan Pedoman & Uji Pemahaman:**
   - Reviewer A (`REV_A`) dan Reviewer B (`REV_B`) membaca `annotation_guideline.md` dan `annotation_codebook.md` sebelum memulai.
   - Keduanya memastikan layar perangkat tidak mengaktifkan *Night Light* / *Blue Light Filter* / *True Tone* yang mengubah suhu warna layar.
3. **Penilaian Independen (Blinded):**
   - Reviewer A dan Reviewer B menilai `30` sampel yang sama secara **terpisah dan independen**.
   - **Larangan Komunikasi:** Selama penilaian berlangsung, Reviewer A dan B dilarang mendiskusikan sampel, melihat jawaban satu sama lain, atau mencari identitas subjek foto di internet.
   - **Batas Kelelahan (*Annotation Fatigue*):** Maksimal `15–30` sampel per sesi dengan jeda minimal 10 menit agar persepsi warna mata tetap stabil.
4. **Pengumpulan & Penguncian Jawaban Independen:**
   - Hasil Reviewer A disimpan sebagai file terpisah (`pilot_revA_raw.csv`) dan Reviewer B sebagai (`pilot_revB_raw.csv`) — **file mentah tidak boleh diubah** setelah dikumpulkan agar audit trail terjaga.
5. **Perbandingan & Pengukuran Kesepakatan (Agreement Analysis):**
   - Setelah **seluruh** penilaian selesai, koordinator menggabungkan kedua file berdasarkan `review_id`.
   - Hitung metrik kesepakatan (wajib dilaporkan ketiganya secara bersamaan):
     - **Percent Agreement (Raw Agreement)** pada `personal_color_category` (6 kategori penuh dan subset 4 musim).
     - **Cohen's Kappa ($\kappa$)** pada `personal_color_category` (dengan catatan keterbatasan *prevalence/marginals paradox*: $\kappa$ dapat tampak rendah secara artifisial bila satu kelas sangat dominan meskipun *percent agreement* tinggi).
     - **Inter-Reviewer Confusion Matrix** (matriks 6×6 dan 4×4 antara Reviewer A vs Reviewer B) untuk melihat pasangan musim yang paling sering menimbulkan ketidaksepakatan.
     - **Agreement** pada `visual_usability`, `text_label_leakage_risk`, dan `final_decision`.
   - **Peringatan Metodologis Kritis:** **Cohen's Kappa ($\kappa$) atau metrik kesepakatan lainnya HANYA mengukur tingkat konsistensi/kesepakatan antarreviewer, BUKAN membuktikan bahwa label tersebut benar secara absolut (*ground truth*).** Dua reviewer dapat sepakat tinggi namun sama-sama keliru jika foto memiliki bias pencahayaan atau keduanya memiliki asumsi yang sama.
6. **Pencatatan Ketidaksepakatan & Proses Adjudication:**
   - Setiap sampel di mana `personal_color_category` (atau `final_decision`) Reviewer A ≠ Reviewer B ditandai `adjudication_status = PENDING_ADJUDICATION`.
   - **Mekanisme Adjudication (pilih salah satu sesuai ketersediaan tim):**
     - **Opsi 1 (Disarankan jika tersedia orang ke-3):** Reviewer ketiga (`REV_ADJ`) meninjau gambar secara blinded terlebih dahulu, lalu meninjau catatan bukti Reviewer A dan B untuk mengambil keputusan terdokumentasi.
     - **Opsi 2 (Jika tim hanya 2 orang):** Pembahasan terstruktur berbasis `annotation_guideline.md` dengan membandingkan bukti dimensi warna yang ditulis masing-masing reviewer.
   - **Aturan Anti-Paksaan saat Adjudication:** Jika setelah pembahasan tidak ada bukti visual yang cukup kuat untuk menyelesaikan perbedaan pendapat, **dilarang memaksa memilih satu musim** — keputusan adjudikasi wajib dicatat sebagai `Ambiguous / Tidak cukup bukti` atau `Cannot Assess / Tidak dapat dinilai` dengan `adjudication_status = ADJUDICATED` dan alasan tertulis lengkap.

---

## 2. Penanganan Sampel dengan Kebocoran Teks (*Text Leakage*)

- Jika salah satu atau kedua reviewer menandai `text_label_leakage_risk = Ya` atau `Tidak dapat dipastikan` (Bagian C), sampel tersebut otomatis masuk daftar **pemeriksaan khusus kebocoran teks**.
- Penilaian Bagian D pada sampel tersebut **tidak boleh** langsung dijadikan label pelatihan bersih sebelum diputuskan penanganannya (mis. *masking* area teks atau eksklusi dari evaluasi).

---

## 3. Aturan Replikasi & Audit Trail

- Seluruh versi pedoman (`v1.0`, `v1.1`, dst.), tanggal sesi, ID reviewer, file mentah sebelum adjudikasi, dan log adjudikasi wajib disimpan terpisah tanpa menimpa manifest Stage 1/2 maupun benchmark Stage 3B (`Macro-F1 = 0.6445`).
- Tidak ada penggabungan `person_group` otomatis dan tidak ada penggunaan *face recognition* / *face embedding* dalam seluruh prosedur review.
