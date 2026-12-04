# Konsultasi Riset BYOU-AI — Evaluasi Kritis Stage 3F & Perencanaan Stage 3G

**Project:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Jenis Dokumen:** Konsultasi Teknis & Metodologis (READ-ONLY — tanpa training, relabeling, atau modifikasi artefak Stage 1–3F)  
**Baseline Resmi Saat Ini:** Stage 3B `MobileNetV3-Small` (`Test PASS+REVIEW Macro-F1 = 0.6445`, `Test PASS Macro-F1 = 0.6373`, `Person-Group Macro-F1 = 0.6027`, `PC1 = 0.2959`, `PC2 = 0.6461`, `PC3 = 0.6765`)  
**Keputusan Kesiapan Stage 3G:** **`BELUM LAYAK LANGSUNG EKSEKUSI REVIEW PADA 580 KANDIDAT SAAT INI`** — diperlukan **pra-audit dan perbaikan protokol (`Stage 3G-0`)** terlebih dahulu sebelum peninjauan manusia dilakukan.

---

## 1. Executive Summary

Pemeriksaan langsung terhadap seluruh 8 CSV, `audit_summary.json`, `training_summary.md`, `src/audit_personal_color_quality.py`, dan seluruh 10 papan visual Stage 3F mengonfirmasi bahwa **Stage 3F berhasil mengungkap masalah nyata pada dataset Personal Color BYOU**, tetapi **metode seleksi 580 kandidat human review dan beberapa detail audit Stage 3F sendiri memiliki kelemahan metodologis yang serius** yang harus diperbaiki sebelum masuk ke Stage 3G:

1. **Kelemahan Kritis Daftar 580 Kandidat:** Sebanyak **`0` dari `580` kandidat (`0.0%`) berasal dari split `train`**, sedangkan **`269` kandidat (`46.4%`) berasal dari split `test`**, `299` (`51.6%`) dari `validation`, dan `12` (`2.1%`) adalah baris `excluded` Stage 1. Meninjau dan mengubah label berdasarkan daftar ini berisiko merusak independensi `test` set tanpa memperbaiki noise pada `train`.
2. **Validitas Label Sumber `NOT AVAILABLE`:** Tidak ada dokumentasi metode anotasi, jumlah anotator, inter-annotator agreement (IAA), ataupun verifikasi drape fisik pada PC1, PC2, maupun PC3. Oleh karena itu, label dataset saat ini harus diperlakukan sebagai **label sumber belum terverifikasi (*unverified source labels*)**, bukan ground truth absolut.
3. **Temuan Visual Baru dari Inspeksi 10 Papan:**
   - Ditemukan **text leakage** yang lolos filter watermark Stage 2 pada PC2 (`PC_00703`, `PC_00704` di Board 07 memiliki tulisan besar `"SUMMER PALE"` di bagian bawah gambar dengan status `PASS / clean`).
   - Ditemukan **indikasi kebocoran identitas lintas-grup & lintas-sumber** yang belum tertangkap pengelompokan `source_prefix + pHash` Stage 1 (mis. individu sama di `PC_PGROUP_0736` vs `PC_PGROUP_0737`, serta figur publik sama muncul di PC1 `PC_00151` dan PC2 `PC_00766`).
   - Ditemukan **duplikasi papan visual** (`03_confusion_pair_samples.jpg` identik 100% dengan `04_incorrect_high_confidence.jpg`).
4. **Rekomendasi Utama:** Pertahankan Stage 3B `MobileNetV3-Small` sebagai benchmark tetap; jangan langsung melakukan relabeling pada 580 kandidat saat ini. Jalankan **Stage 3G secara bertahap** dimulai dari **3G-0 (Audit Grouping Berbasis Face-Embedding + Redesign Sampling OOF/Blinded + Annotation Guideline Tertulis)** sebelum menyentuh satu pun label oleh reviewer manusia.

---

## 2. Audit Kritis Stage 3F (Fakta vs Perhitungan vs Observasi vs Inkonsistensi)

### 2.1 Verifikasi Angka & Konsistensi Lintas Artefak

| Item Audit | Fakta dari CSV / JSON | Kesesuaian dengan `training_summary.md` & Script | Catatan Kritis |
|---|---|---|---|
| Total gambar | `7,914` (`PC3=6,770` [85.5%], `PC2=613` [7.7%], `PC1=531` [6.7%]) | Konsisten (`sum(inv.image_count) == 7,914`) | Valid secara numerik. |
| Jumlah `person_group` unik | `1,485` (`PC1=230`, `PC2=240`, `PC3=1,015`) | **Inkonsistensi minor pada Board 02:** jumlah per kelas (`280+352+339+515 = 1,486`) ≠ `1,485` | Terjadi karena `PC_PGROUP_0471` punya 2 label (`Autumn\|Winter`), sehingga terhitung di 2 kelas tanpa catatan kaki. |
| Evaluasi Stage 3B (`ce` & `cf`) | `1,528` gambar (`val=769`, `test=759`), total error `568` | Konsisten (`sum(cf.total_errors) == 568`) | Hanya mengevaluasi `val+test`; **`train` tidak dievaluasi sama sekali**. |
| `LOW_INFORMATION_SAMPLE` vs `FAIL` | `lq`: `2,523` `LOW_INFORMATION_SAMPLE` vs `vq`: `2,525` `FAIL` | **Inkonsistensi klasifikasi:** selisih `-2` baris | `12` baris `FAIL` milik `PC_PGROUP_0471` terserap ke `POTENTIAL_LABEL_ISSUE` lebih dulu, lalu `10` baris non-`FAIL` (blur < 25) masuk `LOW_INFORMATION_SAMPLE` (`2525 - 12 + 10 = 2523`). |
| `SOURCE_LABEL_UNCERTAINTY` | `18` baris | Secara teknis sesuai kode `if/elif`, tetapi **menyesatkan secara substansi** | Di `ce`, PC1 memiliki **`80` error** (`48` di antaranya high-conf `>= 0.75`). Karena `if/elif` waterfall, `48` error PC1 masuk `POTENTIAL_LABEL_ISSUE` dan `14` masuk kategori lain, menyisakan hanya `18` di `SOURCE_LABEL_UNCERTAINTY`. |
| Board 03 vs Board 04 | `03_confusion_pair_samples.jpg` vs `04_incorrect_high_confidence.jpg` | **Bug implementasi pada `audit_personal_color_quality.py`** | Keduanya menampilkan **8 gambar yang persis sama** karena Board 03 mengurutkan `err_all` berdasarkan `confidence DESC`, bukan sampling terstratifikasi per pasangan confusion teratas. |
| `PC2` Error Rate vs Test PASS F1 | `pg_eval_error_rate = 0.5365` (nyaris setinggi PC1 `0.5625`), padahal `Test PASS F1 = 0.6461` | Konsisten secara hitung, tetapi **perlu kehati-hatian interpretasi** | `pg_eval_error_rate` menggabungkan `val+test` dan `PASS+REVIEW` (`PC2` turun ke `0.5785` di `Test PASS+REVIEW` dan rendah di `Val`), menunjukkan performa PC2 sebenarnya jauh lebih rapuh daripada kesan angka `0.6461` saja. |

### 2.2 Pemisahan Tegas: Fakta Data, Observasi Visual, dan Hipotesis

- **Fakta dari Data (terukur langsung):**
  - Distribusi kelas tidak seimbang (`Winter` 37.7% vs `Spring` 16.3%).
  - `PC3` mendominasi `85.5%` jumlah gambar dan `68.4%` jumlah `person_group` (`1,015 / 1,485`).
  - Pada evaluasi Stage 3B (`1,528` gambar `val+test`), 3 pasangan error terbesar adalah `Autumn ↔ Winter` (`170` / 29.9%), `Spring ↔ Summer` (`133` / 23.4%), dan `Summer ↔ Winter` (`108` / 19.0%).
  - Dari `275` multi-image `person_group` yang memiliki `>= 2` gambar terevaluasi, **`94` grup (`34.18%`)** mengalami `INTRA_PERSON_PREDICTION_VARIANCE`.
  - Pada level `person_group` independen, distribusi visual antar-sumber berbeda signifikan secara statistik: `PC1 vs PC3` memiliki Cohen's *d* saturasi kulit `-1.0077` (efek besar), blur `-0.8188` (efek besar), kontras `+0.5209` (efek sedang).
- **Observasi Visual (dari inspeksi 10 papan):**
  - **Board 01 & 06 (PC1):** Banyak foto selebriti/panggung dengan lampu berwarna, overexposure (`8.66%` vs `0.13%` di PC3), makeup panggung tebal, dan rambut diwarnai (mis. `PC_00233` berambut pirang pucat dengan lampu panggung berlabel `Winter`).
  - **Board 07 (PC2):** Mengandung tangkapan layar video/editorial Korea; **`PC_00703` & `PC_00704` memuat teks `"SUMMER PALE"` secara eksplisit di gambar** namun berstatus `PASS / clean`.
  - **Board 08 (PC3):** Tidak murni foto studio Pantone; bercampur antara potret berlatar Pantone polos (`PC_01275/01276/01280`) dan potret selebriti/editorial (`PC_01157`, `PC_01234`, `PC_01239`).
  - **Board 04, 05, 07, 09 (Grouping):** Individu yang sama terlihat di dua grup berbeda (`PC_PGROUP_0736` di Board 09 dan `PC_PGROUP_0737` di Board 04) dan lintas sumber (`PC_00151` PC1 dan `PC_00766` PC2).
  - **Board 09 (Sensitivitas Augmentasi):** Pada `PC_PGROUP_0736` dan `PC_PGROUP_0787`, variasi crop/rotasi kecil pada foto yang sama mengubah prediksi Stage 3B antar-musim dengan confidence `0.52–0.93`.
- **Hipotesis (BELUM terbukti kausal):**
  - Bahwa rendahnya PC1 (`0.2959`) disebabkan oleh *label noise* anotator PC1 (bisa jadi gabungan antara pencahayaan panggung + rambut diwarnai + jumlah sampel train PC1 yang kecil + standar anotasi berbeda).
  - Bahwa `340` disagreement high-confidence adalah label yang salah (bisa jadi sebagian besar justru **model overconfident** akibat bias studio PC3!).

---

## 3. Kelemahan Metode Pemilihan 580 Human Review Candidates

Daftar `human_review_candidates.csv` (`580` baris, `206` `person_group` unik) **TIDAK layak langsung digunakan sebagai daftar final human review** karena 7 kelemahan metodologis berikut:

1. **Kebutaan Total terhadap Split `train` (`0 / 580`):**
   - Komposisi split pada `580` kandidat: `validation = 299` (`51.6%`), `test = 269` (`46.4%`), `excluded = 12` (`2.1%`), **`train = 0` (`0.0%`)**.
   - Konsekuensi: Jika tujuan akhir adalah meningkatkan kualitas data latih, daftar ini **sama sekali tidak menyentuh `train`**.
2. **Kontaminasi Split `test` (`269 / 580` = `46.4%`):**
   - Hampir separuh daftar kandidat berasal dari `test` set dan dipilih karena Stage 3B salah memprediksinya. Jika `test` set direlabel berdasarkan kegagalan Stage 3B, maka evaluasi ulang terhadap Stage 3B (atau model baru yang memakai pola serupa) menjadi **tidak sah secara ilmiah (*post-hoc test leakage*)**.
3. **Baris `excluded` Stage 1 Masih Masuk `P1_HIGH`:**
   - `12` baris `PC_PGROUP_0471` (`split=excluded`, `quality=FAIL`, `confidence=NaN`) tetap dimasukkan ke `P1_HIGH` padahal sudah dikeluarkan sejak Stage 1.
4. **Dominasi Berlebihan `incorrect_high_confidence` (`340 / 580` = `58.6%`):**
   - Mengandalkan disagreement dari satu model `MobileNetV3-Small` ber-Macro-F1 `0.6445` menimbulkan **selection bias kuat**: kita hanya mengaudit kasus saat model tidak setuju, dan **tidak pernah mengaudit kasus saat model setuju (`correct_high_confidence = 792` gambar)** — padahal kesalahan sistematis bersama (mis. shortcut background Pantone atau teks `"SUMMER PALE"`) justru tersembunyi di sampel yang "benar".
5. **Tumpang Tindih Kategori yang Tertutup oleh Waterfall `if/elif`:**
   - Satu gambar seharusnya dapat memiliki *multi-label flags* (mis. `PC1` + `high_conf_disagreement` + `intra_person_variance`), bukan dipaksa masuk satu kategori tunggal yang menutupi masalah lain.
6. **Duplikasi Individu dalam 580 Baris:**
   - `580` baris hanya mewakili **`206` `person_group` unik** (rata-rata `2.8` gambar/orang; banyak yang merupakan crop 9× dari foto PC3 yang sama!). Meninjau 5–9 salinan augmentasi dari foto yang sama memboroskan tenaga reviewer dan menggembungkan jumlah sampel secara semu. Review manusia seharusnya dilakukan pada **level `person_group` / foto kanonis (1–2 gambar representatif per individu)**, bukan per salinan augmentasi.
7. **Penanganan `LOW_INFORMATION_SAMPLE` (`2,523` gambar):**
   - Sudah tepat dikeluarkan dari `human_review_candidates.csv`, tetapi seharusnya dikelola melalui **prosedur Quality Gate terpisah** (bukan dicampur dalam `label_quality_candidates.csv` yang memakai `if/elif` bersama kategori label).

---

## 4. Evaluasi Validitas Label Personal Color

### 4.1 Status Provenance Sumber Dataset
- **Sumber asal, metode anotasi, jumlah anotator, kriteria pelabelan, dan Inter-Annotator Agreement (IAA) untuk PC1, PC2, dan PC3:** **`NOT AVAILABLE`**.
- **Konsekuensi metodologis:** Validitas label dataset (`Spring`, `Summer`, `Autumn`, `Winter`) **BELUM DAPAT DIPASTIKAN**. Label saat ini berpotensi berasal dari: (a) opini crowdsourced/fandom K-pop (sangat mungkin pada PC1/PC2), (b) pengklasifikasian otomatis atau kurasi berbasis panduan Pantone/warna kulit (indikasi visual pada sebagian PC3), dan (c) penggabungan 3 sumber dengan definisi 4-musim yang berbeda-beda.
- **Keterbatasan inheren foto digital:** Analisis Personal Color standar di dunia nyata menggunakan *draping* kain berwarna di bawah cahaya netral terkalibrasi (tanpa makeup, rambut tertutup). Dari satu foto digital tanpa kalibrasi white-balance, dengan makeup/filter/rambut diwarnai, **sebagian sampel memang secara prinsip tidak dapat ditentukan musimnya secara objektif**.

### 4.2 Taksonomi Status Label yang Wajib Dipisahkan
Dalam seluruh pipeline BYOU-AI ke depan, empat jenis status ini **dilarang dicampur**:
1. **`SOURCE_LABEL` (Label Sumber Dataset):** Label bawaan dari PC1/PC2/PC3 — status: *unverified*.
2. **`HUMAN_VERIFIED_LABEL` (Label Terverifikasi Manusia):** Label yang dihasilkan dari protokol review tertulis (minimal double review + adjudication) dengan catatan bukti & confidence reviewer.
3. **`CANDIDATE_OR_UNCERTAIN_LABEL` (Dugaan / Ambigu):** Sampel dengan disagreement reviewer atau status `UNCERTAIN` / `INSUFFICIENT_INFORMATION` — tidak boleh dipaksa menjadi ground truth.
4. **`MODEL_PREDICTION` (Prediksi Model):** Output probabilistik Stage 3B/3D/3E — **bukan ground truth** dan hanya alat bantu sampling/diagnostik.

**Apakah perlu Annotation Guideline sebelum Human Review?** **YA, WAJIB.** Tanpa panduan tertulis, human review oleh mahasiswa hanya akan mengganti *noise sumber* dengan *noise subjektif reviewer*.

---

## 5. Rekomendasi Annotation Guideline (Struktur Operasional 4 Musim)

### 5.1 Prinsip Anti-Simplifikasi (Larangan Keras)
Reviewer **dilarang** memakai aturan pintas berbasis satu fitur:
- Kulit terang ≠ otomatis `Summer` atau `Spring` (individu berkulit terang bisa `Winter` atau `Autumn` tergantung *undertone*, *chroma*, dan *contrast*).
- Kulit gelap ≠ otomatis `Autumn` (banyak individu berkulit gelap adalah `Winter` dengan *cool undertone* dan kontras tinggi, atau `Spring`/`Summer`).
- Kulit kekuningan/olive ≠ otomatis `Warm` (overtone kuning/olive sering muncul pada `Winter` dan `Summer` ber-undertone sejuk).
- Rambut hitam / mata gelap ≠ otomatis `Winter` (sangat umum pada populasi Asia di semua 4 musim).

### 5.2 Dimensi Evaluasi & Keterbatasan Foto Digital
Guideline wajib menggunakan **penilaian holistik 4 dimensi** (bukan warna kulit semata):
1. **Temperature / Undertone (Warm vs Cool):** Kesan kehangatan (keemasan/peach) vs kesejukan (pink/kebiruan/ashy) pada keseluruhan harmonisasi kulit–bibir alami–alis–rambut akar. *(Catat jika tidak dapat dinilai akibat pencahayaan/filter!)*
2. **Value (Light vs Deep):** Tingkat kecerahan keseluruhan fitur wajah + rambut + mata.
3. **Chroma / Clarity (Clear/Bright vs Muted/Soft):** Kejernihan vs kelembutan/keabuan warna alami fitur.
4. **Contrast (High vs Low-Medium):** Selisih kecerahan antara kulit, mata/iris, alis, dan rambut alami.

**Definisi Operasional 4 Kelas (Ringkas — untuk diperluas dengan contoh visual terverifikasi):**
- **`Spring` (Warm + Light-to-Medium + Clear/Bright):** Dominan hangat dan cerah/jernih; kontras rendah–sedang.
- **`Summer` (Cool + Light-to-Medium + Muted/Soft):** Dominan sejuk dan lembut/muted; kontras rendah–sedang.
- **`Autumn` (Warm + Medium-to-Deep + Muted/Rich):** Dominan hangat dan kaya/earthy/muted; kontras sedang.
- **`Winter` (Cool + High Contrast / Clear / Deep):** Dominan sejuk dengan kejernihan tinggi dan/atau kontras tinggi antara kulit, rambut, dan mata.

### 5.3 Aturan Keputusan Reviewer (Decision Tree)
Setiap sampel harus melewati gerbang kelayakan foto **sebelum** diberi musim:
1. **`INSUFFICIENT_INFORMATION`:** Pilih jika foto memiliki salah satu: lampu panggung/berwarna ekstrem, over/underexposure berat, filter kecantikan/color grading kuat yang mengubah warna kulit, makeup tebal menutupi kulit asli, blur berat, wajah tertutup, atau teks/watermark yang mengganggu penilaian. **Jangan menebak musim.**
2. **`UNCERTAIN`:** Foto cukup jelas secara teknis, tetapi fitur tampak berada di perbatasan dua musim (mis. *Soft Autumn* vs *Soft Summer*, *Bright Spring* vs *Bright Winter*) atau rambut diwarnai/pencahayaan hangat-sedang membuat undertone ambigu. Reviewer wajib mencatat **2 kandidat musim teratas** dan alasannya.
3. **Pemberian Label (`Spring`/`Summer`/`Autumn`/`Winter`):** Hanya boleh diberikan jika foto lulus cek kelayakan pencahayaan/kualitas AND reviewer dapat mencatat minimal 2 dimensi pendukung (mis. temperature + value/chroma/contrast) dengan tingkat keyakinan (`HIGH` / `MEDIUM` / `LOW`).
4. **`SECOND_REVIEW`:** Otomatis dipicu bila keyakinan reviewer = `LOW`, atau bila dua reviewer independen tidak sepakat.
5. **Status Label Sumber yang Tidak Direview:** Seluruh gambar yang tidak masuk sampel human review tetap dipertahankan label sumbernya tetapi ditandai secara eksplisit sebagai `label_provenance = UNVERIFIED_SOURCE`.

---

## 6. Rekomendasi Protokol Reviewer (Realistis untuk Riset Mahasiswa)

### 6.1 Perbandingan Opsi Protokol

| Protokol | Kelebihan | Kekurangan | Kelayakan untuk BYOU-AI |
|---|---|---|---|
| **A. Single Reviewer** | Cepat, murah | Bias subjektif tinggi, tidak bisa menghitung IAA (Cohen's Kappa), tidak bisa membedakan error label vs ketidakpastian manusia | **TIDAK DISARANKAN** untuk standar riset/skripsi yang dapat dipertanggungjawabkan |
| **B. Double Review (Independen)** | Bisa menghitung Cohen's $\kappa$ / % agreement; mendeteksi sampel ambigu secara objektif | Tanpa mekanisme penyelesaian (*adjudication*), sampel yang berbeda pendapat tetap menggantung | Cukup untuk pilot, belum lengkap untuk keputusan final |
| **C. Independent Double Review + Adjudication** | **Standar emas realistis:** mengukur IAA secara kuantitatif, mengurangi bias personal, memiliki prosedur baku untuk konflik | Membutuhkan 2 reviewer independen + sesi adjudikasi (atau reviewer ke-3) | **DIREKOMENDASIKAN** pada sampel terstratifikasi level `person_group` (`~150–250` individu, bukan `580` duplikat gambar!) |

### 6.2 Aturan Anti-Bias & Validitas untuk Tim Mahasiswa
- **Blinding Wajib:** Reviewer **TIDAK BOLEH melihat `predicted_label`, `confidence` model, `true_label` sumber, maupun teks seperti `"SUMMER PALE"`** saat menilai. (Untuk foto yang memiliki teks label di gambar seperti `PC_00703`, crop/masking area teks atau tandai `TEXT_LEAKAGE`).
- **Pilot Calibration (Wajib sebelum review utama):** 2 reviewer menilai `30` `person_group` yang sama secara terpisah, lalu menghitung **Cohen's Kappa ($\kappa$)**. Jika $\kappa < 0.50$, revisi/perjelas *Annotation Guideline* dulu sebelum melanjutkan!
- **Adjudication:** Hanya dilakukan jika Reviewer 1 ≠ Reviewer 2. Jika setelah diskusi berbasis guideline tetap tidak tercapai konsensus, **jangan dipaksa memilih** — beri status **`UNCERTAIN_ADJUDICATED`**.
- **Kejujuran Keterbatasan Validitas:** Karena reviewer adalah mahasiswa terlatih (bukan *certified Color Analyst* dengan drape fisik), hasil review ini meningkatkan **konsistensi internal dan kebersihan visual**, bukan klaim ground truth klinis/profesional. **Validasi subset (`50–100` individu) oleh praktisi/ahli Color Analysis direkomendasikan sebagai tahap lanjutan** (atau dicatat eksplisit di bagian *Limitations* laporan penelitian).

---

## 7. Pengelolaan Dataset, Split, Grouping, dan Provenance

1. **Perlindungan Mutlak Split Lama (Benchmark Continuity):**
   - **DILARANG menimpa** `dataset/manifests/personal_color_manifest.csv` dan `personal_color_preprocessing_manifest.csv` (Stage 1/2). Kedua file itu adalah *frozen benchmark* untuk Stage 3B/3D/3E.
   - Setiap hasil human review disimpan sebagai **tabel overlay terpisah berversi** (mis. `dataset/manifests/personal_color_human_review_v1.csv`) yang menyimpan `sample_id`, `person_group`, `source_label`, `reviewer1_label`, `reviewer2_label`, `adjudicated_label`, `reviewer_confidence`, `decision_status`, `evidence_notes`, `timestamp`.
2. **Penanganan `test` Set Lama:**
   - **Jangan mengubah label `test` set lama berdasarkan error Stage 3B.** Jika label `test` diubah, angka `0.6445` Stage 3B tidak lagi sebanding secara langsung.
   - **Solusi Metodologis Terbaik:**
     - Pertahankan `test_legacy_source` (split test Stage 1/2 asli, tidak diubah) untuk perbandingan historis.
     - Bangun **`test_verified_gold`** (subset `person_group` dari `test` yang dipilih secara **blinded & stratified**, BUKAN dipilih dari error Stage 3B, lalu diverifikasi dengan Double Review + Adjudication — atau idealnya kumpulan potret baru yang independen!).
3. **Penanganan Salah Grouping & Kebocoran Identitas Lintas-Grup:**
   - Sebelum human review dilakukan, perlu **audit grouping berbasis face-embedding** (mis. cosine similarity embedding wajah) untuk mendeteksi: (a) 1 individu yang terpecah ke 2 `person_group` berbeda (seperti `PC_PGROUP_0736` vs `0737`), dan (b) individu sama lintas PC1/PC2/PC3 (`PC_00151` vs `PC_00766`).
   - Jika ditemukan individu yang sama berada di `train` sekaligus `test`, **catat sebagai temuan leakage baru** dan lakukan *re-split* hanya pada versi manifest baru (`v2`), bukan menimpa manifest Stage 1/2!
4. **Penanganan Sampel `UNCERTAIN` & `INSUFFICIENT_INFORMATION`:**
   - Jangan dihapus dari disk; tandai `usable_for_supervised_training = False` pada manifest overlay `v2`, dan simpan sebagai subset *abstention / out-of-distribution* untuk evaluasi kalibrasi kepercayaan model.

---

## 8. Rekomendasi Penanganan Domain Shift & Dataset Source (PC1, PC2, PC3)

| Pertanyaan | Rekomendasi | Bisa Sekarang vs Butuh Data Baru |
|---|---|---|
| **1. Tetap gabungkan PC1, PC2, PC3?** | **Ya untuk audit & evaluasi lintas-domain, tetapi JANGAN digabung mentah secara seragam saat training tanpa kontrol sumber.** PC1 (`0.2959`) memiliki karakteristik panggung/editorial yang sangat berbeda dari PC2/PC3. | **Bisa sekarang** (eksperimen *leave-one-source-out* / evaluasi per sumber sudah berjalan). |
| **2. Panduan anotasi sama untuk semua sumber?** | **WAJIB SAMA.** Jika definisi 4 musim berbeda antar-sumber, model tidak mungkin belajar batas keputusan yang konsisten. | **Bisa sekarang.** |
| **3. Analisis label per sumber?** | **YA, WAJIB.** Lakukan audit sampel terstratifikasi per sumber (`PC1`, `PC2`, `PC3`) untuk mengukur tingkat agreement dengan label sumber masing-masing (*source label reliability rate*). | **Bisa sekarang.** |
| **4. PC1 ditinjau lebih dahulu?** | **YA untuk audit kualitas sumber (pilot), tetapi JANGAN hanya meninjau PC1.** PC3 menyumbang `85.5%` gambar (`443` dari `580` error kandidat) dan memiliki error high-conf `Autumn↔Winter` & `Spring↔Summer` terbanyak (`152` & `111`). | **Bisa sekarang.** |
| **5. Menangani dominasi PC3?** | Pertahankan `group_capped_sampling` (Stage 3B terbukti efektif) + pertimbangkan **pembobotan/sampling berimbang per `person_group` & per sumber** setelah reliabilitas label PC1/PC2/PC3 terukur. | **Bisa sekarang** (kontrol sampling); **butuh data baru** untuk menambah variasi natural non-studio. |
| **6. Membatasi kontribusi 1 `person_group`?** | **YA, WAJIB.** Stage 3B sudah membuktikan `max 2` crop per `person_group` mencegah 9×–18× augmentasi PC3 mendominasi gradien. | **Bisa sekarang.** |
| **7. Tinjau kualitas grouping sebelum human review?** | **YA, WAJIB.** Inspeksi visual Stage 3F sudah menemukan 2 contoh nyata kegagalan grouping (`0736` vs `0737`, dan `PC_00151` vs `PC_00766`). | **Bisa sekarang** (audit face-embedding read-only). |

---

## 9. Rancangan Stage 3G (Terbagi dalam 5 Sub-Tahap Terkontrol)

Stage 3G **tidak boleh** digabung menjadi satu tahap besar. Berikut pembagian sub-tahap yang aman dan terukur:

### Sub-Tahap 3G-0 — Pra-Audit Grouping, Text-Leakage & Redesign Sampling *(PRASYARAT WAJIB)*
- **Tujuan:** Menutup 3 celah kritis Stage 3F sebelum review manusia dimulai.
- **Input:** Manifest Stage 1/2, `256×256` face crops, model Stage 3B.
- **Proses (Read-Only):**
  1. Audit kesamaan identitas lintas `person_group` & lintas PC1/PC2/PC3 menggunakan face embedding (menemukan duplikat individu & cek cross-split identity leakage).
  2. Pemindaian teks/overlay label yang lolos watermark (seperti `"SUMMER PALE"` di PC2).
  3. Menyusun ulang daftar sampel human review **berbasis `person_group` (bukan 9× duplikat)** secara **terstratifikasi & blinded** mencakup: (a) sampel `train` (via 5-fold OOF atau stratified random), (b) sampel `validation`, (c) sampel acak dari `correct` sebagai kontrol bias, dan (d) pemisahan ketat `test` set.
- **Output:** `reports/stage3/stage3g_prep/{identity_grouping_audit.csv, text_leakage_audit.csv, blinded_review_queue_v1.csv}`.
- **Kriteria Keberhasilan:** Jumlah cross-split identity overlap terukur jelas; `0` duplikat augmentasi dalam antrean review; proporsi `train`/`val`/`kontrol` seimbang.
- **Risiko:** False positive pada clustering wajah (dua orang mirip dikira satu orang) → wajib ditandai sebagai kandidat, bukan digabung otomatis.
- **Dilarang:** Mengubah manifest Stage 1/2, menghapus gambar, atau memilih sampel review hanya dari error `test`.

### Sub-Tahap 3G-1 — Penyusunan Annotation Guideline & Desain Form Review
- **Tujuan:** Menciptakan standar operasional tertulis 4 musim + aturan `UNCERTAIN` / `INSUFFICIENT_INFORMATION` dan form pencatatan yang blinded.
- **Input:** Temuan visual Stage 3F + prinsip Bagian 5 konsultasi ini.
- **Proses:** Menulis dokumen guideline versi `v1.0` lengkap dengan contoh visual nyata (tanpa identitas pribadi), rubrik 4 dimensi, dan skema kolom form review (ID sampel, skor kelayakan foto, keputusan musim/uncertain/insufficient, 2 dimensi bukti, confidence, catatan).
- **Output:** `docs/personal_color_annotation_guideline_v1.md` + template CSV form blinded untuk Reviewer 1 & Reviewer 2.
- **Kriteria Keberhasilan:** Semua 4 kelas, 5 status keputusan, dan aturan blinding terdokumentasi eksplisit tanpa aturan stereotip warna kulit.
- **Risiko:** Guideline terlalu abstrak sehingga reviewer tetap subjektif.
- **Dilarang:** Menampilkan prediksi Stage 3B atau label sumber di form reviewer.

### Sub-Tahap 3G-2 — Pilot Calibration & Uji Inter-Annotator Agreement (IAA)
- **Tujuan:** Mengukur objektivitas guideline sebelum review skala penuh.
- **Input:** `30` `person_group` terstratifikasi (10 PC1, 10 PC2, 10 PC3) + Guideline `v1.0`.
- **Proses:** 2 reviewer mahasiswa menilai `30` individu secara **independen & blinded**, lalu dihitung **Cohen's Kappa ($\kappa$)** dan matriks ketidaksepakatan.
- **Output:** `reports/stage3/stage3g_pilot/pilot_iaa_report.md` & revisi guideline `v1.1` jika perlu.
- **Kriteria Keberhasilan:** $\kappa \ge 0.60$ (acceptable untuk 4 kelas foto natural); jika $\kappa < 0.50$, **STOP** dan perbaiki guideline atau batasi cakupan kelas/foto.
- **Risiko:** Jika 2 manusia saja gagal mencapai $\kappa \ge 0.50$, maka tugas 4-musim dari foto tidak terkalibrasi memiliki batas atas (*human ceiling*) yang memang rendah!
- **Dilarang:** Melanjutkan ke review penuh bila $\kappa$ sangat rendah tanpa refleksi metodologis.

### Sub-Tahap 3G-3 — Independent Double Review & Adjudication (Skala Terukur)
- **Tujuan:** Menghasilkan subset terverifikasi manusia (`~150–250` `person_group` terstratifikasi lintas PC1/PC2/PC3) dengan audit trail penuh.
- **Input:** `blinded_review_queue_v1.csv` + Guideline terkalibrasi (`v1.1`).
- **Proses:** Reviewer 1 dan Reviewer 2 mengisi form secara terpisah → sistem menggabungkan dan menandai konflik → sesi Adjudication menyelesaikan konflik atau melabeli `UNCERTAIN_ADJUDICATED`.
- **Output:** `dataset/manifests/personal_color_human_review_v1.csv` (overlay read-only, tidak menimpa manifest lama) + laporan IAA final.
- **Kriteria Keberhasilan:** 100% sampel antrean memiliki keputusan dua reviewer, skor IAA final terdokumentasi, seluruh perubahan memiliki provenance lengkap.
- **Risiko:** Kelelahan reviewer (*annotation fatigue*) → batasi maksimal `30–40` individu per sesi.
- **Dilarang:** Melakukan relabeling otomatis oleh AI atau memaksa konsensus pada foto ambigu.

### Sub-Tahap 3G-4 — Audit Hasil Human Review & Keputusan Arah Dataset
- **Tujuan:** Menghitung *source label reliability rate* per dataset (`PC1`, `PC2`, `PC3`) dan memutuskan langkah pemodelan berikutnya berbasis bukti.
- **Input:** `personal_color_human_review_v1.csv` + manifest Stage 1/2.
- **Proses:** Mengukur tingkat kecocokan antara label sumber vs label terverifikasi manusia per sumber dan per kelas; menentukan apakah PC1 harus dikecualikan/dikelompokkan terpisah, apakah `Spring` butuh tambahan data baru, dan apakah perlu manifest `v2` + `test_verified_gold`.
- **Output:** `reports/stage3/stage3g_audit/human_review_audit_report.md`.
- **Kriteria Keberhasilan:** Keputusan lanjut ke Stage 4/training ulang didukung angka empiris (bukan asumsi).
- **Dilarang:** Menimpa benchmark Stage 3B atau mengklaim model siap produksi tanpa evaluasi pada test set independen.

---

## 10. Risiko Metodologi Terbesar yang Harus Dihindari

1. **Test-Set Contamination (Risiko #1 Terbesar):** Memperbaiki label pada `269` sampel `test` yang dipilih karena Stage 3B salah memprediksinya akan menghasilkan ilusi kenaikan akurasi (*cherry-picked benchmark*).
2. **Confirmation Bias Berbasis Model:** Memperlihatkan prediksi/confidence Stage 3B kepada reviewer, atau hanya meninjau sampel yang salah diprediksi model.
3. **Human Ceiling Tidak Diukur:** Melakukan ratusan jam review tanpa mengukur Cohen's $\kappa$ terlebih dahulu.
4. **Cross-Split Identity Leakage Tak Terdeteksi:** Melatih model baru sementara foto lain dari individu yang sama (mis. artis K-pop di PC1 & PC2) tersebar di `train` dan `test`.
5. **Menganggap Review Mahasiswa sebagai Ground Truth Klinis:** Mengklaim label hasil review mahasiswa setara dengan draping profesional tanpa mencantumkan batasan validitas.

---

## 11. Jawaban Langsung atas 12 Pertanyaan Penelitian

1. **Apakah dataset Personal Color BYOU saat ini sudah cukup layak untuk training lanjutan?**  
   **Belum layak untuk training model produksi/lanjutan yang lebih kompleks**, tetapi sudah cukup sebagai *benchmark baseline* (Stage 3B `0.6445`). Bukti: Stage 3D (backbone 13× lebih besar) dan Stage 3E (preprocessing warna) keduanya gagal mengalahkan Stage 3B, sementara Stage 3F menunjukkan PC1 error rate sangat tinggi (`0.562` PG error), `34.2%` multi-image PG mengalami variansi prediksi, terdapat text leakage (`"SUMMER PALE"`), dan validitas label sumber `NOT AVAILABLE`.
2. **Apakah 580 kandidat human review sudah cukup representatif?**  
   **Tidak.** Daftar 580 kandidat berisi `0` sampel `train`, `269` sampel `test` (`46.4%`), `12` baris `excluded` Stage 1, hanya `206` individu unik (banyak duplikat crop PC3), dan `58.6%` didominasi oleh high-confidence disagreement satu model tanpa sampel kontrol `correct`.
3. **Apakah label sumber dataset dapat dipercaya tanpa validasi tambahan?**  
   **Tidak.** Provenance anotasi, kriteria 4-musim, dan IAA untuk PC1, PC2, dan PC3 seluruhnya **`NOT AVAILABLE`**. Inspeksi visual (Board 04, 06, 08) menunjukkan banyak kasus mencurigakan (rambut diwarnai, lampu panggung, perbedaan definisi antar-sumber).
4. **Apakah human review sebaiknya dilakukan sebelum training berikutnya?**  
   **Ya, tetapi pada sampel terstratifikasi & blinded (level `person_group`), bukan pada daftar 580 saat ini**, dan didahului pra-audit grouping + guideline tertulis. Tujuannya pertama-tama adalah **mengukur reliabilitas label per sumber (`PC1`/`PC2`/`PC3`)**, bukan langsung merelabel seluruh 7.914 gambar.
5. **Apakah kita perlu annotation guideline tertulis?**  
   **Wajib.** Tanpa definisi operasional 4 dimensi dan aturan eksplisit `UNCERTAIN` / `INSUFFICIENT_INFORMATION`, review manusia tidak akan konsisten dan tidak dapat dipertanggungjawabkan secara ilmiah.
6. **Apakah dua reviewer lebih baik daripada satu reviewer?**  
   **Ya, jauh lebih baik.** Dua reviewer independen memungkinkan perhitungan **Inter-Annotator Agreement (Cohen's $\kappa$)** untuk membuktikan secara kuantitatif apakah tugas klasifikasi 4-musim dari foto ini memang konsisten di mata manusia.
7. **Bagaimana menangani perbedaan pendapat reviewer?**  
   Gunakan **Independent Double Review + Adjudication** berbasis guideline tertulis. Jika konflik tidak terselesaikan dengan bukti visual jelas, **wajib diberi status `UNCERTAIN_ADJUDICATED`** (jangan dipaksa memilih salah satu musim).
8. **Apakah PC1 perlu menjadi prioritas audit?**  
   **Ya sebagai prioritas audit reliabilitas sumber** (karena Test PASS F1 terendah `0.2959`, PG error rate `0.562`, overexposure `8.66%`), **tetapi harus tetap dibarengi sampel terstratifikasi PC2 dan PC3** karena PC3 menyumbang `85.5%` data dan mayoritas error absolut (`Autumn↔Winter`, `Spring↔Summer`).
9. **Apakah `person_group` perlu diperbaiki sebelum review?**  
   **Perlu diaudit terlebih dahulu (read-only) sebelum review**, karena inspeksi visual menemukan individu sama terpecah di grup berbeda (`PC_PGROUP_0736` vs `0737`) dan lintas sumber (`PC_00151` PC1 vs `PC_00766` PC2). Perbaikan grouping harus disimpan pada manifest versi baru (`v2`), bukan menimpa Stage 1/2.
10. **Apakah `test` set lama masih layak dipakai setelah kemungkinan perubahan label?**  
    `test` set lama tetap layak dipakai **hanya sebagai `test_legacy_source` (tidak diubah)** untuk komparasi historis dengan Stage 3B/3D/3E. Jika label diperbaiki, **wajib dibuat `test_verified_gold` terpisah yang dipilih secara blinded (bukan dari error Stage 3B)** atau dari data baru yang independen.
11. **Apa risiko metodologi terbesar yang harus dihindari?**  
    **Kontaminasi `test` set & confirmation bias berbasis model** — yaitu mengedit label `test` berdasarkan disagreement Stage 3B atau memperlihatkan prediksi model kepada reviewer.
12. **Apa langkah paling rasional untuk melanjutkan penelitian BYOU-AI?**  
    Jalankan **Stage 3G-0 (Pra-Audit Face-Embedding Grouping + Text-Leakage Scan + Desain Ulang Antrean Review Blinded Berbasis `person_group`)**, lalu **3G-1 (Annotation Guideline)** dan **3G-2 (Pilot Double Review 30 individu + ukur Cohen's $\kappa$)**. Hasil pilot $\kappa$ akan memberi bukti paling objektif mengenai seberapa besar reliabilitas label PC1/PC2/PC3 dan batas atas akurasi manusia sebelum menginvestasikan waktu pada training lanjutan atau pengumpulan data baru.

---

## 12. Rekomendasi Final & Verdict Kesiapan Stage 3G

**Verdict:** **`BELUM LAYAK langsung menjalankan eksekusi human review Stage 3G pada daftar 580 kandidat Stage 3F.`**

**Diperlukan 1 pra-audit singkat yang terarah (`Stage 3G-0`, 100% read-only) terlebih dahulu** untuk:
1. Mengaudit kebocoran identitas lintas `person_group` & lintas PC1/PC2/PC3 berbasis face-embedding.
2. Mendeteksi gambar dengan teks label tertanam (*text leakage* seperti `"SUMMER PALE"` di PC2).
3. Menyusun ulang antrean review manusia yang **blinded**, **berbasis `person_group`**, mencakup **`train` + `validation` + sampel kontrol `correct`**, dan **melindungi `test` set dari kontaminasi**.
4. Menyusun **Annotation Guideline tertulis (`v1.0`)** lalu menjalankan **Pilot Calibration 30 individu (2 reviewer independen)** untuk mengukur Cohen's $\kappa$ sebelum review skala penuh.

Sementara seluruh proses ini belum selesai, **Stage 3B `MobileNetV3-Small` (`Test PASS+REVIEW Macro-F1 = 0.6445`, `PG = 0.6027`) tetap dipertahankan sebagai baseline resmi BYOU-AI.**
