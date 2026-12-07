# 🎨 BYOU-AI — Personal Color & Skin Tone AI Service

Repository pengembangan komponen **Artificial Intelligence (AI)** untuk aplikasi **BYOU** ([ymnaaz/BYOU](https://github.com/ymnaaz/BYOU)).

> **Status MVP v1:** `EXPERIMENTAL MVP — PENDING FINAL VALIDATION`  
> **Ruang Lingkup Aktif:** Face Detection (non-biometrik), Skin Tone (`Light`, `Medium`, `Deep`), Personal Color (`Spring`, `Summer`, `Autumn`, `Winter`).  
> **Fitur Ditunda:** Undertone Classification (`PENDING / DEFERRED` pasca-MVP v1 — lihat `docs/ai_roadmap/deferred_features.md`).

---

## 📂 Struktur Repository

```text
BYOU-AI/
├── docs/ai_roadmap/                     # Roadmap resmi, scope MVP v1, pipeline & deferred features
├── src/
│   ├── api/
│   │   └── app.py                       # FastAPI REST Server (Port 8000)
│   ├── inference/
│   │   └── mvp_pipeline.py              # Pipeline inferensi MVP (Stage 2 + Stage 3A + Stage 3B)
│   ├── preprocessing/                   # Stage 2: YuNet/Haar, Orientation, Quality Gate, Face Crop, Skin ROI
│   ├── training/                        # Script training baseline Stage 3A–3E
│   └── ai_server.py                     # Server HTTP legacy (kompatibilitas historis)
├── models/baseline/                     # Model baseline (.pkl tersedia; .pth/.onnx di-gitignore)
├── reports/                             # Laporan audit Stage 1–3G2 & Fast-Track Audit
└── requirements.txt                     # Daftar pustaka Python
```

---

## 🚀 Cara Menjalankan AI Server (Singkat)

### 1. Setup Environment (1 kali saja)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
> Pastikan bobot model `.pth` (`models/baseline/personal_color/personal_color_mobilenet_baseline.pth`) sudah ada di mesin lokal karena file bobot berat dikecualikan oleh `.gitignore`.

### 2. Jalankan Server FastAPI (Port 8000)
```powershell
.\.venv\Scripts\activate
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### 3. (Opsional) Akses Lintas Wi-Fi / Paket Data dari HP via ngrok
Buka terminal kedua lalu jalankan:
```powershell
ngrok http --url=<domain-tetap-kamu>.ngrok-free.app 8000
```
Masukkan `https://<domain-tetap-kamu>.ngrok-free.app` sebagai `BYOU_AI_URL` di `.env.json` aplikasi **BYOU**.

---

## 🔌 Endpoint Utama
- `GET  /api/v1/health` — Cek status kesiapan server & model
- `GET  /api/v1/model-info` — Informasi arsitektur, ruang lingkup MVP, dan benchmark baseline
- `POST /api/v1/analyze` — Analisis foto wajah (`multipart/form-data`, field `file`)
- `GET  /docs` — Dokumentasi interaktif Swagger UI
