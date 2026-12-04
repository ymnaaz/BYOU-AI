# Formulir Review & Anotasi Personal Color BYOU-AI (`Stage 3G-1`)

**Tujuan:** Struktur formulir siap dipindahkan ke **Google Forms** untuk penilaian independen oleh Reviewer A dan Reviewer B.  
**Prinsip Keamanan & Blinding:**
- Formulir ini **TIDAK menampilkan** nama file mentah, label asli dataset, prediksi model Stage 3B/3D/3E, confidence score model, ataupun jawaban reviewer lain.
- Setiap sampel ditampilkan hanya dengan **ID anonim (`REV_XXXX`)** dan gambar kanonisnya.
- **Pemisahan Alur:** Pemeriksaan kualitas visual (Bagian B) dan kebocoran teks (Bagian C) dipisahkan dari penilaian Personal Color (Bagian D) dengan peringatan tegas agar teks bocoran tidak dipakai sebagai dasar penilaian musim.

---

## Bagian A — Identitas Anotasi

| # | Nama Variabel | Pertanyaan di Google Forms | Tipe Jawaban | Wajib? | Pilihan / Format |
|---|---|---|---|---|---|
| A1 | `reviewer_id` | Masukkan ID Reviewer Anda | Short Text (atau Dropdown) | Wajib | `REV_A`, `REV_B`, atau `REV_ADJ` (untuk sesi adjudikasi) |
| A2 | `review_id` | Masukkan Sample ID Anonim yang tertera pada gambar | Short Text | Wajib | Format `REV_0001` s.d. `REV_0929` (JANGAN menulis nama file asli) |
| A3 | `annotation_date` | Tanggal pelaksanaan anotasi | Date | Wajib | `YYYY-MM-DD` |
| A4 | `dataset_source_visible` | *(Diisi otomatis/koordinator — JANGAN tampilkan pilihan PC1/PC2/PC3 ke reviewer pada mode blinded)* | Pre-filled / Hidden | Wajib (Sistem) | `HIDDEN_BLINDED` *(wajib pada mode blinded)*; hanya diisi `PC1` \| `PC2` \| `PC3` pada audit non-blinded khusus |
| A5 | `section_a_notes` | Catatan administratif tambahan (jika ada, mis. kendala tampilan gambar) | Paragraph | Opsional | Teks bebas |

---

## Bagian B — Pemeriksaan Kualitas Visual

| # | Nama Variabel | Pertanyaan di Google Forms | Tipe Jawaban | Wajib? | Pilihan Jawaban (Tidak Tumpang Tindih) |
|---|---|---|---|---|---|
| B1 | `face_clarity` | 1. Apakah wajah terlihat jelas? | Single Choice | Wajib | - `Sangat jelas`<br>- `Cukup jelas`<br>- `Kurang jelas`<br>- `Tidak terlihat` |
| B2 | `lighting_adequacy` | 2. Apakah pencahayaan gambar memadai? | Single Choice | Wajib | - `Memadai`<br>- `Terlalu terang`<br>- `Terlalu gelap`<br>- `Tidak merata`<br>- `Tidak dapat dinilai` |
| B3 | `filter_color_shift` | 3. Apakah terdapat perubahan warna akibat filter atau editing? | Single Choice | Wajib | - `Tidak terlihat`<br>- `Kemungkinan ada`<br>- `Terlihat jelas`<br>- `Tidak dapat dipastikan` |
| B4 | `makeup_strength` | 4. Apakah terdapat makeup yang berpotensi mengubah tampilan warna wajah? | Single Choice | Wajib | - `Tidak ada/tidak terlihat`<br>- `Ringan`<br>- `Cukup kuat`<br>- `Sangat kuat`<br>- `Tidak dapat dipastikan` |
| B5 | `visual_usability` | 5. Apakah gambar memiliki kualitas visual yang cukup untuk dianalisis? | Single Choice | Wajib | - `Layak`<br>- `Layak dengan catatan`<br>- `Tidak layak`<br>- `Tidak dapat dipastikan` |
| B6 | `multiple_faces` | 6. Apakah terdapat lebih dari satu wajah? | Single Choice | Wajib | - `Tidak`<br>- `Ya` |

---

## Bagian C — Pemeriksaan Kebocoran Label pada Gambar *(Terpisah dari Penilaian Musim)*

> **Instruksi Implementasi Google Forms (Wajib dipecah menjadi 3 Sub-Bagian agar Branching Bekerja):**  
> Google Forms hanya mendukung percabangan (*Go to section based on answer*) ke **awal Section baru**, bukan melompat ke nomor pertanyaan di tengah section yang sama. Oleh karena itu, buat 3 Section di Google Forms:
> - **Section C1 (`text_present`)**: Jika `Tidak ada` → lompat ke **Section C3**; jika `Ada` → lanjut ke **Section C2**.
> - **Section C2 (`C2–C5` detail teks)**: Hanya muncul bila `C1 = Ada`, lalu otomatis lanjut ke **Section C3**.
> - **Section C3 (`C6: leakage_flag_action`)**: Diisi untuk semua sampel sebelum masuk Bagian D.
>
> **Instruksi di Header Bagian C:**  
> Periksa seluruh area gambar termasuk tepi dan sudut. Jika terdapat teks yang menyebut musim/warna (bahasa Inggris, Korea/Hangul, atau lainnya), catat di bagian ini dan tandai untuk pemeriksaan khusus. **DILARANG menggunakan teks pada gambar sebagai alasan untuk memilih kategori Personal Color di Bagian D.**

| # | Sub-Section Google Forms | Nama Variabel | Pertanyaan di Google Forms | Tipe Jawaban | Wajib / Kondisional | Pilihan Jawaban |
|---|---|---|---|---|---|---|
| C1 | **Section C1** | `text_present` | 1. Apakah terdapat teks pada gambar? | Single Choice | **Wajib** | - `Tidak ada` *(Go to Section C3)*<br>- `Ada` *(Go to Section C2)* |
| C2 | **Section C2** | `text_types` | 2. *(Jika C1 = Ada)* Jenis teks apa saja yang terlihat? | Multiple Choice (Checkboxes) | **Wajib di Section C2** | - `Nama kategori Personal Color`<br>- `Deskripsi warna/musim`<br>- `Watermark`<br>- `Teks dekoratif`<br>- `Teks lainnya`<br>- `Tidak dapat dipastikan` |
| C3 | **Section C2** | `text_label_leakage_risk` | 3. *(Jika C1 = Ada)* Apakah teks tersebut berpotensi mengungkap label Personal Color? | Single Choice | **Wajib di Section C2** | - `Ya`<br>- `Tidak`<br>- `Tidak dapat dipastikan` |
| C4 | **Section C2** | `text_language` | 4. *(Jika C1 = Ada)* Bahasa teks yang terlihat: | Multiple Choice (Checkboxes) | **Wajib di Section C2** | - `Latin/Inggris`<br>- `Korea/Hangul`<br>- `Bahasa lain`<br>- `Tidak dapat dikenali` |
| C5 | **Section C2** | `observed_text_transcript` | 5. *(Jika C1 = Ada)* Catat teks yang terlihat jika memungkinkan (tulis `UNREADABLE` jika tidak terbaca) | Short Text | **Wajib di Section C2** | Teks verbatim atau `UNREADABLE` |
| C6 | **Section C3** | `leakage_flag_action` | 6. Status penandaan kebocoran teks | Single Choice | **Wajib** | - `NONE` *(jika C1 = Tidak ada, atau C3 = Tidak)*<br>- `FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE` *(wajib dipilih jika C3 = Ya atau Tidak dapat dipastikan)* |

---

## Bagian D — Penilaian Personal Color

> **Instruksi di Header Bagian D (Google Forms):**  
> Nilai berdasarkan kombinasi keseluruhan fitur (*temperature*, *value*, *chroma*, *contrast*) dan kondisi foto. **Jangan memakai stereotip warna kulit/rambut tunggal.** Jika kualitas foto buruk atau bukti tidak memadai, pilih `Ambiguous / Tidak cukup bukti` atau `Cannot Assess / Tidak dapat dinilai`.

| # | Nama Variabel | Pertanyaan di Google Forms | Tipe Jawaban | Wajib? | Pilihan Jawaban |
|---|---|---|---|---|---|
| D1 | `personal_color_category` | 1. Kategori Personal Color yang paling mungkin berdasarkan bukti visual: | Single Choice | **Wajib** | - `Spring` *(cenderung hangat, cerah–sedang, jernih/bright, kontras rendah–sedang)*<br>- `Summer` *(cenderung sejuk, cerah–sedang, lembut/muted, kontras rendah–sedang)*<br>- `Autumn` *(cenderung hangat, sedang–dalam, lembut/kaya/earthy, kontras sedang)*<br>- `Winter` *(cenderung sejuk, jernih/tajam, dan/atau kontras tinggi)*<br>- `Ambiguous / Tidak cukup bukti` *(foto layak tetapi berada di batas dua musim)*<br>- `Cannot Assess / Tidak dapat dinilai` *(kualitas/pencahayaan/filter/makeup/kebocoran teks menghalangi penilaian)* |
| D2 | `observed_color_dimensions` | 2. Karakteristik warna yang berhasil diamati dari gambar (pilih semua yang relevan): | Multiple Choice (Checkboxes) | **Wajib** | - `Temperature: Warm-leaning`<br>- `Temperature: Cool-leaning`<br>- `Temperature: Unclear`<br>- `Value: Light`<br>- `Value: Medium`<br>- `Value: Deep`<br>- `Chroma: Clear/Bright`<br>- `Chroma: Muted/Soft`<br>- `Contrast: High`<br>- `Contrast: Low-Medium`<br>- `Cannot determine from photo` |
| D3 | `visual_evidence_notes` | 3. Jelaskan bukti visual yang mendukung pilihan Anda (wajib merujuk pengamatan warna/kontras, bukan stereotip tunggal): | Paragraph | **Wajib** | Teks bebas (minimal 1 kalimat terstruktur) |
| D4 | `difficulty_factors` | 4. Faktor yang membuat kategori sulit ditentukan (jika ada): | Multiple Choice (Checkboxes) | Opsional | - `Tidak ada kendala berarti`<br>- `Pencahayaan/white balance tidak netral`<br>- `Makeup/kontur/lipstik kuat`<br>- `Filter/color grading`<br>- `Rambut diwarnai/bleaching`<br>- `Batas antar dua musim sangat tipis`<br>- `Resolusi/blur/kompresi`<br>- `Teks bocoran label mengganggu objektivitas`<br>- `Lainnya` |
| D5 | `difficulty_notes` | 5. Jelaskan faktor kesulitan tambahan atau dua kandidat musim yang bersaing (wajib diisi jika D1 = `Ambiguous / Tidak cukup bukti`): | Paragraph | Kondisional (`D1 == Ambiguous`) / Opsional | Teks bebas |

---

## Bagian E — Tingkat Keyakinan

| # | Nama Variabel | Pertanyaan di Google Forms | Tipe Jawaban | Wajib? | Skala / Format |
|---|---|---|---|---|---|
| E1 | `confidence_score` | 1. Seberapa yakin Anda dengan penilaian pada Bagian D? | Linear Scale (`1`–`5`) | **Wajib** | `1` = Sangat tidak yakin<br>`2` = Tidak yakin<br>`3` = Cukup yakin<br>`4` = Yakin<br>`5` = Sangat yakin |
| E2 | `confidence_reason` | 2. Jelaskan alasan tingkat keyakinan Anda: | Paragraph | **Wajib** | Teks bebas |

---

## Bagian F — Keputusan Akhir Reviewer

| # | Nama Variabel | Pertanyaan di Google Forms | Tipe Jawaban | Wajib? | Pilihan Jawaban |
|---|---|---|---|---|---|
| F1 | `final_decision` | 1. Keputusan akhir terhadap sampel ini: | Single Choice | **Wajib** | - `Accept` — Label visual dapat dinilai dengan cukup jelas.<br>- `Needs Review` — Masih ada keraguan, ambiguitas, atau faktor pengganggu (termasuk kebocoran teks).<br>- `Reject` — Gambar tidak layak digunakan untuk penilaian.<br>- `Cannot Assess` — Informasi visual tidak mencukupi untuk menentukan musim. |
| F2 | `final_decision_reason` | 2. Alasan keputusan akhir: | Paragraph | **Wajib** | Teks bebas |

*(Catatan: Kolom `adjudication_status` pada template CSV hanya diisi oleh koordinator **setelah** kedua reviewer selesai dan hasil dibandingkan — tidak muncul di Google Forms reviewer independen.)*
