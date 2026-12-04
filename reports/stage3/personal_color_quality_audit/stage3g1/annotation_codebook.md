# Codebook Variabel Anotasi Personal Color (`Stage 3G-1`)

**Tujuan:** Kamus variabel 1-ke-1 yang mengikat `annotation_form.md` dan `pilot_form_template.csv` (`27` kolom) agar tidak ada ambiguitas tipe data, kode jawaban, aturan kondisional, maupun interpretasi analitik.

---

## Daftar Variabel Lengkap (27 Kolom)

| # | Nama Variabel | Bagian | Tipe | Wajib / Kondisional | Nilai / Kode Diizinkan | Aturan Missing & Interpretasi |
|---|---|---|---|---|---|---|
| 1 | `reviewer_id` | A | String | Wajib | `REV_A`, `REV_B`, `REV_ADJ` | Tidak boleh kosong; membedakan penilaian independen vs adjudikasi. |
| 2 | `review_id` | A | String | Wajib | `REV_0001` .. `REV_0929` | ID anonim dari `stage3g0_review_queue_design.csv`. Dilarang memakai nama file mentah. |
| 3 | `annotation_date` | A | Date | Wajib | `YYYY-MM-DD` | Tanggal sesi anotasi untuk melacak *annotation drift*. |
| 4 | `dataset_source_visible` | A | Categorical | Wajib | `HIDDEN_BLINDED`, `PC1`, `PC2`, `PC3` | Default `HIDDEN_BLINDED` pada mode blinded standar. |
| 5 | `section_a_notes` | A | Text | Opsional | Teks bebas atau kosong | Catatan teknis/administratif saja. |
| 6 | `face_clarity` | B | Ordinal | Wajib | `Sangat jelas`, `Cukup jelas`, `Kurang jelas`, `Tidak terlihat` | Jika `Tidak terlihat`, Bagian D harus `Cannot Assess / Tidak dapat dinilai`. |
| 7 | `lighting_adequacy` | B | Categorical | Wajib | `Memadai`, `Terlalu terang`, `Terlalu gelap`, `Tidak merata`, `Tidak dapat dinilai` | Nilai selain `Memadai` menjadi indikator risiko distorsi warna. |
| 8 | `filter_color_shift` | B | Categorical | Wajib | `Tidak terlihat`, `Kemungkinan ada`, `Terlihat jelas`, `Tidak dapat dipastikan` | Jika `Terlihat jelas`, evaluasi kelayakan untuk `Cannot Assess` / `Reject`. |
| 9 | `makeup_strength` | B | Ordinal | Wajib | `Tidak ada/tidak terlihat`, `Ringan`, `Cukup kuat`, `Sangat kuat`, `Tidak dapat dipastikan` | `Cukup kuat`/`Sangat kuat` menurunkan keyakinan undertone alami. |
| 10 | `visual_usability` | B | Categorical | Wajib | `Layak`, `Layak dengan catatan`, `Tidak layak`, `Tidak dapat dipastikan` | Jika `Tidak layak`, Bagian F harus `Reject` atau `Cannot Assess`. |
| 11 | `multiple_faces` | B | Binary | Wajib | `Tidak`, `Ya` | Jika `Ya` dan subjek utama ambigu, set `Cannot Assess` / `Reject`. |
| 12 | `text_present` | C | Binary | Wajib | `Tidak ada`, `Ada` | Gerbang kondisional untuk variabel C2–C5 (`13`–`16`). |
| 13 | `text_types` | C | Multi-Select (`;`) | Kondisional (`text_present == Ada`) | Gabungan `;` dari: `Nama kategori Personal Color`, `Deskripsi warna/musim`, `Watermark`, `Teks dekoratif`, `Teks lainnya`, `Tidak dapat dipastikan` | Isi `NA` jika `text_present == Tidak ada`. |
| 14 | `text_label_leakage_risk` | C | Categorical | Kondisional (`text_present == Ada`) | `Ya`, `Tidak`, `Tidak dapat dipastikan` | Isi `NA` jika `text_present == Tidak ada`. Jika `Ya`, wajib memicu `C6` flag. |
| 15 | `text_language` | C | Multi-Select (`;`) | Kondisional (`text_present == Ada`) | Gabungan `;` dari: `Latin/Inggris`, `Korea/Hangul`, `Bahasa lain`, `Tidak dapat dikenali` | Isi `NA` jika `text_present == Tidak ada`. Menangkap kasus Hangul seperti `"봄 웜톤"`. |
| 16 | `observed_text_transcript` | C | Text | Kondisional (`text_present == Ada`) | Teks verbatim atau `UNREADABLE` | Isi `NA` jika `text_present == Tidak ada`. |
| 17 | `leakage_flag_action` | C | Categorical | Wajib | `NONE`, `FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE` | Wajib `FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE` bila `text_label_leakage_risk` ∈ {`Ya`, `Tidak dapat dipastikan`}. |
| 18 | `personal_color_category` | D | Categorical | Wajib | `Spring`, `Summer`, `Autumn`, `Winter`, `Ambiguous / Tidak cukup bukti`, `Cannot Assess / Tidak dapat dinilai` | Variabel target penilaian visual. **Bukan ground truth absolut.** |
| 19 | `observed_color_dimensions` | D | Multi-Select (`;`) | Wajib | Gabungan `;` dari: `Temperature: Warm-leaning`, `Temperature: Cool-leaning`, `Temperature: Unclear`, `Value: Light`, `Value: Medium`, `Value: Deep`, `Chroma: Clear/Bright`, `Chroma: Muted/Soft`, `Contrast: High`, `Contrast: Low-Medium`, `Cannot determine from photo` | Mendokumentasikan bukti multi-dimensi (mencegah klasifikasi stereotip 1 fitur). |
| 20 | `visual_evidence_notes` | D | Text | Wajib | Teks bebas | Wajib terisi untuk semua keputusan, termasuk `Ambiguous` & `Cannot Assess`. |
| 21 | `difficulty_factors` | D | Multi-Select (`;`) | Opsional | Gabungan `;` dari: `Tidak ada kendala berarti`, `Pencahayaan/white balance tidak netral`, `Makeup/kontur/lipstik kuat`, `Filter/color grading`, `Rambut diwarnai/bleaching`, `Batas antar dua musim sangat tipis`, `Resolusi/blur/kompresi`, `Teks bocoran label mengganggu objektivitas`, `Lainnya` | Kosongkan atau isi `Tidak ada kendala berarti` bila tidak ada kendala. |
| 22 | `difficulty_notes` | D | Text | Kondisional (`personal_color_category == Ambiguous / Tidak cukup bukti`) / Opsional | Teks bebas | Wajib menyebutkan 2 kandidat musim yang bersaing saat memilih `Ambiguous`. |
| 23 | `confidence_score` | E | Integer (1–5) | Wajib | `1`, `2`, `3`, `4`, `5` | `1`=Sangat tidak yakin, `2`=Tidak yakin, `3`=Cukup yakin, `4`=Yakin, `5`=Sangat yakin. |
| 24 | `confidence_reason` | E | Text | Wajib | Teks bebas | Alasan skor keyakinan (mis. pencahayaan netral vs gangguan makeup). |
| 25 | `final_decision` | F | Categorical | Wajib | `Accept`, `Needs Review`, `Reject`, `Cannot Assess` | Keputusan operasional terhadap sampel. |
| 26 | `final_decision_reason` | F | Text | Wajib | Teks bebas | Alasan ringkas keputusan akhir. |
| 27 | `adjudication_status` | Post-Review | Categorical | Sistem / Post-Review | Kosong saat review independen; setelah perbandingan: `NOT_APPLICABLE`, `AGREED`, `PENDING_ADJUDICATION`, `ADJUDICATED` | **Dilarang diisi oleh reviewer saat penilaian independen.** |

---

## Aturan Validasi Konsistensi Logis (Quality Check Pasca-Pengumpulan)

1. Jika `text_present == Tidak ada`, maka `text_types == NA`, `text_label_leakage_risk == NA`, `text_language == NA`, `observed_text_transcript == NA`, dan `leakage_flag_action == NONE`.
2. Jika `text_label_leakage_risk` ∈ {`Ya`, `Tidak dapat dipastikan`}, maka `leakage_flag_action` WAJIB `FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE`.
3. Jika `visual_usability == Tidak layak`, maka `final_decision` tidak boleh `Accept`.
4. Jika `personal_color_category == Cannot Assess / Tidak dapat dinilai`, maka `final_decision` harus `Cannot Assess` atau `Reject`.
5. Jika `personal_color_category == Ambiguous / Tidak cukup bukti`, maka `final_decision` harus `Needs Review` atau `Cannot Assess`, dan `difficulty_notes` wajib diisi (di Google Forms diset *Optional* dengan instruksi wajib, lalu ditegakkan oleh skrip validasi pasca-pengumpulan).
6. Pada `difficulty_factors`, opsi `Tidak ada kendala berarti` bersifat saling eksklusif (*mutually exclusive*): tidak boleh dicentang bersamaan dengan faktor kesulitan lainnya.
