# Ringkasan Stage 3G-1 — Annotation Guideline & Review Form

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Sub-Tahap:** Stage 3G-1 — Penyusunan Pedoman & Instrumen Anotasi (Pure Documentation / Zero Training / Zero Annotation)  
**Baseline Resmi Tetap:** Stage 3B `MobileNetV3-Small` (`Test PASS+REVIEW Macro-F1 = 0.6445`, `PG Macro-F1 = 0.6027` — tidak berubah)  
**Status Kesiapan:** **`SIAP UNTUK DITINJAU & DISETUJUI MANUSIA`** sebelum melanjutkan ke Stage 3G-2 (Pilot Review 30 sampel).

---

## 1. Daftar Artefak yang Dibuat (`reports/stage3/personal_color_quality_audit/stage3g1/`)

| # | File | Ringkasan Isi |
|---|---|---|
| 1 | `annotation_guideline.md` | Pedoman lengkap reviewer: 8 prinsip anti-bias & anti-stereotip, batasan penilaian berbasis foto tunggal, definisi operasional 4 musim berbasis 4 dimensi (dengan penanda `[NEEDS_REFERENCE]` untuk literatur teori), pembedaan gambar tidak layak vs ambigu vs sulit dibedakan, penanganan teks/watermark/filter/makeup/pencahayaan ekstrem, dan 4 contoh kasus operasional. |
| 2 | `annotation_form.md` | Struktur formulir lengkap 6 bagian (**Bagian A–F**, 26 item form + 1 kolom pasca-review) siap dipindahkan ke Google Forms, dengan tipe jawaban eksplisit, pilihan tidak tumpang tindih, logika kondisional Bagian C, serta pemisahan pemeriksaan kebocoran teks dari penilaian musim. |
| 3 | `reviewer_protocol.md` | Prosedur dua reviewer independen (`REV_A` & `REV_B`), standar blinding penuh, batas kelelahan sesi, perhitungan Cohen's $\kappa$ (dengan penegasan eksplisit bahwa *agreement ≠ kebenaran absolut*), prosedur adjudication anti-paksaan, serta penandaan karantina kasus `PC_PGROUP_0336` & `PC_PGROUP_0359`. |
| 4 | `annotation_codebook.md` | Kamus 1-ke-1 seluruh `27` variabel (bagian, tipe, wajib/kondisional, nilai diizinkan, aturan missing, serta 5 aturan validasi konsistensi logis). |
| 5 | `pilot_form_template.csv` | Template CSV kosong (`27` kolom identik dengan `annotation_codebook.md`, `0` baris terisi) siap digunakan untuk pencatatan pilot Stage 3G-2 setelah disetujui. |
| 6 | `stage3g1_summary.md` | Ringkasan artefak, keterbatasan instrumen, catatan risiko, dan status kesiapan tinjauan. |

---

## 2. Catatan Risiko & Keamanan Data

- **Verifikasi Subset Pilot 30 Sampel (`stage3g0_review_queue_design.csv`):**
  - Berisi tepat `30` `person_group` (`10` PC1, `10` PC2, `10` PC3), seluruhnya dari split `train` (`0` dari `test`).
  - Dugaan duplikat *horizontal-flip* lintas split **`PC_PGROUP_0336` (`train`)** dan **`PC_PGROUP_0359` (`test`)** terverifikasi **TIDAK** berada di dalam 30 sampel pilot dan tetap dikarantina sebagai catatan risiko terpisah.
- **Immutability:** Tidak ada perubahan pada dataset mentah, manifest Stage 1/2, split, `person_group`, model Stage 3A/3B/3D/3E, maupun checkpoint Armocromia.

---

## 3. Keterbatasan Instrumen yang Harus Diakui Secara Terbuka

1. **Referensi Teori Personal Color:** Bagian definisi 4 dimensi dan metode *draping* ditandai `[NEEDS_REFERENCE]` karena penyusunan instrumen tidak mengarang kutipan akademis; tim peneliti perlu melampirkan referensi literatur resmi yang dipilih pada naskah skripsi/laporan.
2. **Keterbatasan Foto Tunggal Non-Kalibrasi:** Bahkan dengan pedoman terbaik, foto tanpa kartu abu-abu (*gray card*) dan tanpa *draping* fisik tetap memiliki batas akurasi manusia (*human ceiling*).
3. **Keterbatasan Reviewer Mahasiswa:** Kesepakatan tinggi ($\kappa$) antar dua reviewer mahasiswa menunjukkan konsistensi internal pedoman, **bukan** validasi klinis setara *certified Color Analyst*.
4. **Blinding pada Gambar Berteks Bocoran:** Pada gambar seperti `PC_00703` (`"SUMMER PALE"`) atau `PC_00687` (`"봄 웜톤"`), teks yang terlihat langsung di gambar dapat memengaruhi persepsi reviewer secara tidak sadar; karena itu Bagian C mewajibkan penandaan khusus (`FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE`) dan tidak menggunakan teks sebagai bukti penilaian.

---

## 4. Langkah Selanjutnya (Menunggu Persetujuan)

Stage 3G-1 berhenti di sini. Setelah Anda meninjau dan menyetujui 6 artefak di atas, tahap berikutnya yang direkomendasikan adalah **Stage 3G-2 — Pilot Calibration (30 `person_group`, 2 reviewer independen)** untuk mengukur kesepakatan awal (Cohen's $\kappa$) sebelum review skala lebih besar.
