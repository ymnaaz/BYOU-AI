# Roadmap Resmi Pengembangan BYOU-AI

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Baseline Resmi Personal Color:** Stage 3B `MobileNetV3-Small` (`Test PASS+REVIEW Macro-F1 = 0.6445`, `BalAcc = 0.6533`) — *baseline penelitian, belum siap produksi*  
**Status Undertone:** `PENDING / DEFERRED` (backlog pasca-MVP v1)

---

## 1. Tahapan yang Sudah Selesai & Posisi Saat Ini

| Tahap | Deskripsi | Status |
|---|---|---|
| **Stage 1** | Dataset Audit & Technical Foundation | **SELESAI** |
| **Stage 2** | Face Detection, Orientation, Quality Gate, Face Crop & Skin ROI Pipeline | **SELESAI** |
| **Stage 3A** | Skin Tone Baseline (3 kelas: `Light`, `Medium`, `Deep`) | **SELESAI** |
| **Stage 3B** | Personal Color Baseline (`MobileNetV3-Small`, `Macro-F1 = 0.6445`) | **SELESAI (Baseline Resmi)** |
| **Stage 3C** | Pretrained Armocromia Checkpoint Forensic Audit | **SELESAI** |
| **Stage 3D** | Pretrained EfficientNetV2-S Backbone Experiment (`0.6356`, tidak mengalahkan 3B) | **SELESAI** |
| **Stage 3E** | Preprocessing & Robustness Experiment (`0.5822`, tidak mengalahkan 3B) | **SELESAI** |
| **Stage 3F** | Dataset & Label Quality Investigation + Konsultasi Stage 3G | **SELESAI** |
| **Stage 3G-0** | Pre-Audit Read-Only (Non-Biometric Grouping, OCR Text Leakage, Review Queue Redesign) | **SELESAI** |
| **Stage 3G-1** | Annotation Guideline, Review Form, Protocol, Codebook & Independent Audit | **SELESAI** |
| **Stage 3G-2 (Fase 1)** | Pilot Preparation (30 sampel blinded Reviewer A & B, `0` test) | **SELESAI — `PREPARED`** |
| **Stage 3G-2 (Fase 2)** | Pilot Analysis (`30` respons Reviewer A + `30` respons Reviewer B) | **MENUNGGU ANOTASI MANUSIA** |

---

## 2. Roadmap Selanjutnya Menuju MVP v1

1. **Stage 3G-2 Fase 2 — Pilot Analysis** *(Tahap Berikutnya — Menunggu 60 Respons Asli)*  
   Menganalisis kelengkapan, *Percent Agreement*, Cohen's $\kappa$, *Inter-Reviewer Confusion Matrix*, ketidaksepakatan, evaluasi instrumen, serta adjudication setelah `30` respons Reviewer A dan `30` respons Reviewer B diterima.
2. **Stage 3G-3 — Human Review Dataset**  
   Menjalankan human review secara bertahap pada antrean `person_group` terpilih berdasarkan hasil dan revisi pilot.
3. **Stage 3H — Dataset Quality & Leakage Resolution**  
   Menyelesaikan masalah kualitas label, kebocoran teks (Latin & Hangul), tata kelola risiko grouping lintas split (termasuk `PC_PGROUP_0336` vs `PC_PGROUP_0359`), dan versi manifest bersih tanpa menimpa arsip Stage 1/2.
4. **Stage 4 — Model Improvement**  
   Meningkatkan model **Skin Tone** dan **Personal Color** menggunakan dataset yang sudah ditinjau dengan pembanding tetap terhadap baseline Stage 3A dan Stage 3B.
5. **Stage 5 — Final Model Evaluation**  
   Evaluasi akhir menggunakan test set independen (termasuk validasi kualitas/pencahayaan pada foto nyata).
6. **Stage 6 — AI Pipeline & Backend**  
   Mengintegrasikan Face Detection, Orientation & Quality/Lighting Check, Skin Tone, dan Personal Color ke dalam layanan backend AI.
7. **Stage 7 — BYOU Application Integration**  
   Menghubungkan backend AI ke aplikasi Flutter BYOU.
8. **Stage 8 — Testing & Deployment**  
   Pengujian menyeluruh aplikasi Android, performa/latensi, keamanan data/privasi, dan deployment MVP v1.

---

## 3. Pengembangan Lanjutan Pasca-MVP v1 (Backlog)

- **Undertone Classification (`Warm` / `Cool` / `Neutral`):** Lihat `deferred_features.md` untuk persyaratan data, ground truth, dan protokol sebelum dibuka kembali.
