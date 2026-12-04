# Laporan Monitoring Progres Reviewer — Stage 3G-2 (`30` Sampel Pilot)

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Waktu Pemeriksaan:** `2026-12-04T10:40:00+08:00`  
**Status Kesiapan Analisis Fase 2:** **`WAITING FOR HUMAN ANNOTATION`** (`NOT READY`)

---

## 1. Ringkasan Kelengkapan Respons

| Metrik | Reviewer A (`REV_A`) | Reviewer B (`REV_B`) | Total |
|---|---:|---:|---:|
| Target sampel pilot | `30` | `30` | `60` |
| Jumlah respons terkumpul | **`0`** | **`0`** | **`0`** |
| Respons duplikat | `0` | `0` | `0` |
| Respons tidak valid (melanggar codebook) | `0` | `0` | `0` |
| Status kelengkapan reviewer | **`NOT_STARTED`** | **`NOT_STARTED`** | **`WAITING FOR HUMAN ANNOTATION`** |

---

## 2. Daftar ID Anonim

- **ID yang sudah dikumpulkan (Reviewer A):** *(Tidak ada — `0/30`)*
- **ID yang sudah dikumpulkan (Reviewer B):** *(Tidak ada — `0/30`)*
- **ID yang belum dikumpulkan (Reviewer A & Reviewer B — `30/30`):**  
  `REV_0001`, `REV_0002`, `REV_0003`, `REV_0004`, `REV_0005`, `REV_0006`, `REV_0008`, `REV_0009`, `REV_0010`, `REV_0011`, `REV_0012`, `REV_0013`, `REV_0014`, `REV_0017`, `REV_0018`, `REV_0020`, `REV_0021`, `REV_0023`, `REV_0029`, `REV_0031`, `REV_0034`, `REV_0036`, `REV_0038`, `REV_0041`, `REV_0048`, `REV_0049`, `REV_0051`, `REV_0066`, `REV_0071`, `REV_0078`.

---

## 3. Protokol Menunggu & Aturan Penerimaan Respons Asli

1. **Selama kedua CSV masih kosong (atau baru satu reviewer selesai):**
   - Analisis agreement **DILARANG** dijalankan.
   - Tidak ada data simulasi atau respons AI.
   - Status tetap **`WAITING FOR HUMAN ANNOTATION`** (atau `IN_PROGRESS` per reviewer bila baru sebagian terisi).
2. **Saat kedua CSV sudah berisi respons asli (`30` Reviewer A + `30` Reviewer B):**
   - Kunci arsip ekspor mentah read-only (`raw_export_revA.csv` & `raw_export_revB.csv`).
   - Jalankan `src/validate_stage3g2_responses.py` untuk memastikan `30/30` ID unik, `0` duplikat, `0` ID hilang, dan seluruh 27 kolom & 6 aturan kondisional lolos codebook.
   - Laporkan hasil validasi terlebih dahulu — **jangan langsung melakukan adjudication atau analisis agreement** sebelum persetujuan eksplisit untuk memulai Fase 2 diberikan.
