# Stage 3G-1 — Independent Quality Audit & Verification Report

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Folder Diaudit:** `reports/stage3/personal_color_quality_audit/stage3g1/`  
**Skrip Verifikasi Mandiri:** `src/verify_stage3g1.py`  
**Keputusan Akhir Kesiapan Stage 3G-1:** **`READY WITH CONDITIONS`**

---

## 1. Ringkasan Hasil Audit

Seluruh 6 dokumen Stage 3G-1 (`annotation_guideline.md`, `annotation_form.md`, `reviewer_protocol.md`, `annotation_codebook.md`, `pilot_form_template.csv`, `stage3g1_summary.md`) telah diaudit secara independen terhadap kualitas metodologi, implementabilitas Google Forms, konsistensi teknis variabel, keamanan blinding, serta integritas aset penelitian.

- **Status Teknis & Konsistensi:** **`PASS`** (setelah perbaikan skrip verifikasi mandiri `src/verify_stage3g1.py`, seluruh 9 pemeriksaan lulus dengan `exit code 0`).
- **Status Immutability Aset:** **`PASS`** (seluruh 8 aset dilindungi — manifest Stage 1/2, model legacy & Stage 3A, baseline resmi Stage 3B `Macro-F1 = 0.6445`, Stage 3D, Stage 3E, dan checkpoint Armocromia — memiliki SHA-256 identik sebelum dan sesudah audit).
- **Status Kesiapan:** **`READY WITH CONDITIONS`** (layak ditinjau dan disetujui manusia untuk dipindahkan ke Google Forms; terdapat 2 kondisi/catatan terbuka sebelum eksekusi pilot Stage 3G-2 yang dijelaskan pada Bagian 6 & 7).

---

## 2. Temuan Metodologis

1. **Annotation Guideline (`annotation_guideline.md`) — `PASS`:**
   - Penggunaan 4 dimensi (*temperature*, *value*, *chroma/clarity*, *contrast*) konsisten di seluruh dokumen tanpa menyederhanakan kategori menjadi stereotip warna kulit, rambut, atau mata tunggal.
   - Keterbatasan analisis berbasis satu foto digital (tanpa *draping* fisik & kalibrasi *white balance*) dinyatakan secara jujur.
   - Perbedaan operasional antara `Ambiguous`, `Cannot Assess`, `Needs Review`, dan `Reject` jelas dan disertai 4 contoh kasus nyata.
   - **Audit `[NEEDS_REFERENCE]`:** Ditemukan `2` penanda `[NEEDS_REFERENCE]` yang sengaja dipertahankan (bukan dihapus dan tidak ada sitasi palsu):
     1. Metode *draping* standar Personal Color → *rekomendasi literatur:* publikasi/buku referensi baku *Seasonal Color Analysis* atau literatur akademik *colorimetry / skin-tone perception* yang relevan.
     2. Kerangka 4 dimensi (*temperature/hue*, *value*, *chroma*, *contrast*) → *rekomendasi literatur:* sistem warna Munsell (*Hue–Value–Chroma*) dan literatur 4-Season / 12-Season Color Analysis.
2. **Reviewer Protocol (`reviewer_protocol.md`) — `PASS` (setelah revisi):**
   - Independensi, blinding penuh, penguncian file mentah sebelum perbandingan, dan adjudication anti-paksaan sudah terpenuhi.
   - **Temuan & Revisi:** Sebelumnya hanya menyebut Cohen's $\kappa$ dan matriks ketidaksepakatan secara singkat; kini telah diperkuat dengan penjelasan eksplisit *prevalence/marginals paradox* pada Cohen's $\kappa$ serta kewajiban melaporkan **3 metrik bersamaan**: (1) Percent Agreement, (2) Cohen's $\kappa$, dan (3) **Inter-Reviewer Confusion Matrix** (6×6 dan 4×4), dengan penegasan bahwa *agreement tinggi ≠ bukti label benar*.

---

## 3. Temuan Teknis (Google Forms, Codebook, & CSV)

1. **Bug Branching Google Forms pada Bagian C (`annotation_form.md`) — `FIXED`:**
   - *Temuan:* Versi awal menulis *"Tidak ada (lompat ke C6)"* di dalam satu section yang sama. Di Google Forms, *Go to section based on answer* hanya dapat melompat ke **awal Section baru**, bukan nomor pertanyaan di tengah section.
   - *Revisi:* Bagian C dipecah eksplisit menjadi **Section C1** (`text_present`), **Section C2** (`C2–C5` detail teks, hanya muncul bila `C1 = Ada`), dan **Section C3** (`C6: leakage_flag_action`).
2. **Paparan Opsi `PC1/PC2/PC3` pada Pertanyaan A4 (`annotation_form.md`) — `FIXED`:**
   - *Temuan:* Versi awal menampilkan dropdown `HIDDEN_BLINDED | PC1 | PC2 | PC3` kepada reviewer.
   - *Revisi:* A4 diubah menjadi field **Pre-filled / Hidden** oleh koordinator (`HIDDEN_BLINDED`) agar reviewer tidak melihat pilihan sumber dataset.
3. **Potensi Konflik Checkbox `D4: difficulty_factors` (`annotation_codebook.md`) — `FIXED`:**
   - *Temuan:* Opsi `Tidak ada kendala berarti` pada checkbox dapat tercentang bersamaan dengan faktor kesulitan lain.
   - *Revisi:* Ditambahkan Aturan Validasi Logis #6 (*mutually exclusive*) serta catatan bahwa kondisional `D5` ditegakkan oleh skrip validasi pasca-pengumpulan karena keterbatasan Google Forms.
4. **Pilot Subset & Risiko `PC_PGROUP_0336` / `PC_PGROUP_0359` — `PASS (RISIKO TETAP TERBUKA)`:**
   - Terverifikasi melalui `src/verify_stage3g1.py`: `pilot_30_member == True` berisi tepat `30` `person_group` (`10` PC1, `10` PC2, `10` PC3; seluruhnya `train`, `0` `test`), dan **`PC_PGROUP_0336` serta `PC_PGROUP_0359` tidak masuk pilot**.
   - **Penting:** Risiko dugaan duplikasi *horizontal-flip* lintas split antara `PC_PGROUP_0336` (`train`) dan `PC_PGROUP_0359` (`test`) **BELUM terselesaikan** hanya karena tidak masuk pilot; statusnya tetap dikarantina untuk keputusan tata kelola terpisah.

---

## 4. Investigasi Penyebab `Exited with code 1` pada Verifikasi Sebelumnya

- **Perintah yang gagal:** Eksekusi pertama perintah inline PowerShell `python -c "..."` pada tahap verifikasi Stage 3G-1 sebelumnya.
- **Jenis kegagalan:** **`SyntaxError` akibat escaping shell PowerShell (BUKAN failed assertion dan BUKAN cacat pada dokumen Stage 3G-1).**
- **Bukti log aktual:**  
  `File "<string>", line 23: missing_cb = [c for c in cols if f'\{c}\' not in cb]` → `SyntaxError: unterminated string literal (detected at line 23)`.  
  PowerShell 5.1 menafsirkan karakter backtick `` ` `` di dalam string petik ganda sebagai *escape character* miliknya sehingga merusak string Python.
- **Verifikasi eksekusi kedua:** Eksekusi kedua mengganti backtick dengan `chr(96)` dan benar-benar selesai dengan `Command exited with code 0`.
- **Perbaikan permanen:** Dibuat skrip Python mandiri **`src/verify_stage3g1.py`** agar verifikasi tidak lagi bergantung pada inline shell quoting dan dapat dijalankan ulang secara deterministik.

---

## 5. Ringkasan Perubahan yang Dilakukan

1. `annotation_form.md`: Memecah Bagian C menjadi `Section C1 / C2 / C3` agar kompatibel 100% dengan Google Forms; mengubah A4 menjadi pre-filled/hidden `HIDDEN_BLINDED`.
2. `annotation_codebook.md`: Menambahkan aturan validasi logis #6 (*mutual exclusivity* pada `difficulty_factors`) dan catatan penegakan kondisional `D5`.
3. `reviewer_protocol.md`: Menambahkan penjelasan *prevalence paradox* Cohen's $\kappa$ dan kewajiban pelaporan 3 metrik bersamaan (Percent Agreement + Cohen's $\kappa$ + Inter-Reviewer Confusion Matrix).
4. `src/verify_stage3g1.py`: Membuat skrip validasi read-only mandiri.
5. `stage3g1_audit_report.md`: Dokumen laporan audit ini.

---

## 6. Kekurangan yang Masih Belum Terselesaikan (*Open Conditions*)

1. **Penanda `[NEEDS_REFERENCE]` (`2` lokasi di `annotation_guideline.md`):** Belum diisi sitasi akademis formal (sengaja tidak dikarang); perlu dilengkapi oleh peneliti saat penyusunan naskah resmi.
2. **Risiko Duplikasi Lintas-Split `PC_PGROUP_0336` vs `PC_PGROUP_0359`:** Masih berstatus risiko terbuka di luar pilot dan memerlukan keputusan tata kelola khusus sebelum perubahan manifest/split di masa depan.

---

## 7. Rekomendasi Sebelum Pilot (`Stage 3G-2`)

1. Tinjau dan setujui 6 dokumen Stage 3G-1 beserta revisi pada laporan ini.
2. Pindahkan `annotation_form.md` ke Google Forms dengan mengikuti pemecahan **Section C1 / C2 / C3** dan pastikan fitur *Collect email* / tampilan nama file mentah tidak membocorkan label.
3. Siapkan paket 30 gambar pilot anonim (`REV_XXXX.jpg`) tanpa metadata sumber/label sebelum memulai Stage 3G-2.

---

## 8. Keputusan Akhir Kesiapan Stage 3G-1

**`READY WITH CONDITIONS`** — Seluruh pemeriksaan teknis, blinding, konsistensi 27 variabel, dan immutability aset berstatus **`PASS` (`exit code 0`)**; instrumen siap untuk persetujuan manusia dengan 2 kondisi terbuka yang terdokumentasi di Bagian 6.
