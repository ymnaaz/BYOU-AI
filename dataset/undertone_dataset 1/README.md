# Undertone Dataset 1 (COCOKIN AI)

Folder ini disiapkan khusus untuk dataset klasifikasi **Undertone** (Warm, Cool, Neutral).

## Status:
* Berdasarkan kesepakatan **Tahap 1 (Opsi B)**: Tidak dilakukan pelabelan buatan (*fake label*) untuk kelas **Neutral**.
* Folder ini disiapkan untuk menampung dataset legal tambahan yang memiliki label ground-truth lengkap:
  - `Warm`
  - `Cool`
  - `Neutral`

## Petunjuk Penggunaan Saat Dataset 2 / Tambahan Tersedia:
1. Masukkan gambar wajah atau ROI kulit ke dalam folder ini.
2. Sertakan file metadata/label (misal `labels.csv`) dengan format:
   ```csv
   filename,person_id,undertone
   person_001.jpg,001,Warm
   person_002.jpg,002,Cool
   person_003.jpg,003,Neutral
   ```
3. Jika nanti ada dataset undertone kedua, cukup buat folder baru bernama `undertone_dataset 2`.
