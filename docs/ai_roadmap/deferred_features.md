# Fitur yang Ditunda (*Deferred Features*) — BYOU-AI

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Status:** Backlog Pengembangan Lanjutan Pasca-MVP v1

---

## 1. Undertone Classification (`Warm` / `Cool` / `Neutral`)

- **Status Resmi:** **`PENDING / DEFERRED`**
- **Posisi dalam Visi Produk:** Tetap menjadi bagian dari visi jangka panjang BYOU, **bukan** dihapus, namun secara resmi dikeluarkan dari dependensi wajib MVP v1.

### Alasan Penundaan
1. **Jumlah Sampel Sangat Terbatas:** Dataset `undertone_dataset 1` hanya memiliki `4` file gambar ilustrasi non-manusia (sebagaimana diaudit pada Stage 1 dalam `reports/undertone_status_report.md`).
2. **Tidak Ada Ground Truth Kelas `Neutral`:** Belum tersedia representasi kelas `Neutral` yang terverifikasi pada potret manusia.
3. **Larangan Label Sintetis:** Menurunkan label `Warm`/`Cool`/`Neutral` secara paksa dari label 4 musim Personal Color tidak valid secara ilmiah (terutama untuk sub-musim yang cenderung netral) dan tidak dapat dipertanggungjawabkan untuk evaluasi.

### Aturan Keras Selama MVP v1
- Dilarang melatih model Undertone saat ini.
- Dilarang menampilkan prediksi atau mengarang nilai Undertone di pipeline/API MVP.
- Pipeline MVP (`Face Detection → Skin Tone → Personal Color`) **tidak boleh** bergantung pada output Undertone.

### Persyaratan Minimum untuk Membuka Kembali Pengembangan Undertone (Pasca-MVP)
1. Tersedianya dataset potret wajah manusia nyata dengan cakupan seimbang pada 3 kelas (`Warm`, `Cool`, `Neutral`).
2. Adanya panduan anotasi dan proses verifikasi ground truth Undertone yang terdokumentasi (ideal dengan pencahayaan terkontrol / referensi *gray card* atau verifikasi ahli).
3. Pemisahan split bebas kebocoran (`person_group` & `source_group` disjoint) serta evaluasi independen sebelum integrasi ke aplikasi BYOU.
