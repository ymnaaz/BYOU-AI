# Rencana Analisis Pilot Double Review — Stage 3G-2 Fase 2

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Status:** **`WAITING FOR HUMAN ANNOTATION`** (Analisis **BELUM** dijalankan karena respons asli masih `0/60`).  
**Prasyarat Eksekusi:** `30` respons tervalidasi dari Reviewer A (`REV_A`) + `30` respons tervalidasi dari Reviewer B (`REV_B`), lolos `src/validate_stage3g2_responses.py` dengan status `PASS`.

---

## 1. Kelengkapan & Kualitas Respons
- Hitung jumlah respons valid per reviewer, kelengkapan `30/30` `anonymous_id`, jumlah pelanggaran aturan kondisional/codebook, serta distribusi kategori non-paksa (`Needs Review`, `Reject`, `Ambiguous / Tidak cukup bukti`, `Cannot Assess / Tidak dapat dinilai`).

## 2. Analisis Kesepakatan Antarreviewer (*Inter-Reviewer Agreement*)
Seluruh metrik berikut akan dihitung **secara bersamaan** (tanpa menggabungkan `Ambiguous` dan `Cannot Assess` secara otomatis):
1. **Percent Agreement (Raw Agreement):**
   - Pada `personal_color_category` penuh (6 kategori).
   - Pada subset 4 musim (`Spring`, `Summer`, `Autumn`, `Winter`) saat kedua reviewer sama-sama memilih salah satu musim (laporkan jumlah $n$ subset secara transparan; jika terlalu kecil, tandai `NOT ENOUGH DATA`).
2. **Cohen's Kappa ($\kappa$):**
   - Dihitung pada `personal_color_category` (6 kategori dan subset 4 musim) serta `final_decision`.
   - Dilaporkan bersama catatan keterbatasan *prevalence/marginals paradox* serta penegasan eksplisit bahwa **$\kappa$ hanya mengukur konsistensi antarreviewer, bukan membuktikan kebenaran absolut (*ground truth*)**.
3. **Inter-Reviewer Confusion Matrix:**
   - Matriks 6×6 untuk `personal_color_category` (Reviewer A vs Reviewer B).
   - Matriks 4×4 untuk `visual_usability` (`Layak`, `Layak dengan catatan`, `Tidak layak`, `Tidak dapat dipastikan`) dan `final_decision` (`Accept`, `Needs Review`, `Reject`, `Cannot Assess`).
4. **Agreement Pemeriksaan Teks / Kebocoran Label:**
   - Percent Agreement & matriks 2×2 pada `text_present` (`Ada`/`Tidak ada`) dan `text_label_leakage_risk` (`Ya`/`Tidak`/`Tidak dapat dipastikan`), termasuk pengecekan apakah teks Hangul/Latin tertangkap oleh kedua reviewer.
5. **Agreement Penilaian Kualitas Gambar:**
   - Percent Agreement & Cohen's $\kappa$ (atau weighted $\kappa$ untuk variabel ordinal `face_clarity`, `makeup_strength`) pada seluruh item Bagian B.
6. **Analisis Perbedaan Tingkat Keyakinan (`confidence_score`, skala 1–5):**
   - Distribusi skor per reviewer, Mean Absolute Difference (MAD), Quadratic Weighted Kappa, serta perbandingan confidence pada sampel yang sepakat vs tidak sepakat.

## 3. Analisis Ketidaksepakatan (*Disagreement Analysis*)
- Identifikasi seluruh sampel dengan `personal_color_category` berbeda, `final_decision` berbeda, selisih `confidence_score >= 2`, atau penilaian kualitas bertolak belakang.
- Pecah pola ketidaksepakatan berdasarkan sumber dataset (`PC1` vs `PC2` vs `PC3` menggunakan mapping koordinator *hanya* pada tahap analisis pasca-penguncian) dan faktor kesulitan visual (`difficulty_factors`).
- Jangan menyimpulkan salah satu reviewer "salah" hanya karena berbeda pendapat.

## 4. Evaluasi Instrumen & Keputusan Pilot
- Identifikasi pertanyaan yang jelas vs ambigu, pilihan jawaban yang membingungkan, bagian guideline yang perlu diperjelas, beban waktu/kelelahan form, serta kemampuan reviewer membedakan `Ambiguous` vs `Cannot Assess`.
- Susun daftar sampel untuk **Adjudication** (dengan mempertahankan file mentah Reviewer A dan B tetap utuh).
- Tetapkan satu keputusan resmi: `PILOT SUCCESSFUL`, `PILOT SUCCESSFUL WITH REVISION`, `PILOT INCONCLUSIVE`, atau `PILOT FAILED`.
