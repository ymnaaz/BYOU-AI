# Fase 1 — Fast Track Project Audit (`BYOU-AI` + `BYOU` Flutter)

**Tanggal Audit:** `2026-12-04`  
**Status Penelitian & Integrasi:** `EXPERIMENTAL MVP — PENDING FINAL VALIDATION`  
**Ruang Lingkup MVP v1:** `Face Detection`, `Skin Tone Classification`, `Personal Color Classification` (`Undertone Classification` tetap **`PENDING / DEFERRED`**).

---

## A. Audit AI Project (`D:\Semester 5\IPPL\BYOU-AI`)

| Komponen | Lokasi / Artefak | Status Audit | Catatan Teknis |
|---|---|---|---|
| **Face Detection** | `src/preprocessing/face_detector.py` + `.venv/cache/face_detection_yunet_2023mar.onnx` | **TERSEDIA & SIAP** | YuNet ONNX (`cv2.FaceDetectorYN`) + Haar fallback; non-biometrik, menolak `no_face` & `multi_face` secara eksplisit. |
| **Orientation Check** | `src/preprocessing/orientation.py` | **TERSEDIA & SIAP** | Normalisasi orientasi 4 sudut (`0°/90°/180°/270°`) berbasis landmark wajah. |
| **Image Quality & Lighting** | `src/preprocessing/quality_checker.py` + `config.py` | **TERSEDIA & SIAP** | Evaluasi `PASS` / `REVIEW` / `FAIL`: resolusi, blur, brightness (skin-tone-fair), exposure clipping, ukuran wajah, confidence, border, watermark. |
| **Face Crop (Personal Color)** | `src/preprocessing/face_crop.py` | **TERSEDIA & SIAP** | Menghasilkan crop kontekstual `256×256` (wajah + mata + alis + rambut). |
| **Skin ROI Extraction** | `src/preprocessing/skin_roi.py` | **TERSEDIA & SIAP** | Ekstraksi 4 zona kulit (`forehead`, `left_cheek`, `right_cheek`, `jaw`) + fitur RGB/HSV/LAB/ITA/MAD. |
| **Model Skin Tone (Stage 3A)** | `models/baseline/skintone/skintone_hist_gradient_boosting_baseline.pkl` | **TERSEDIA & TERVERIFIKASI** | `HistGradientBoostingClassifier`, kelas `['Light', 'Medium', 'Deep']`, `27` fitur dalam-sampel. |
| **Model Personal Color (Stage 3B)** | `models/baseline/personal_color/personal_color_mobilenet_baseline.pth` | **TERSEDIA & TERVERIFIKASI** | `MobileNetV3-Small`, kelas `['Spring', 'Summer', 'Autumn', 'Winter']`, input `256×256`, ImageNet norm (`Test PASS+REVIEW Macro-F1 = 0.6445`, `BalAcc = 0.6533`). |
| **Undertone** | `dataset/undertone_dataset 1/` (4 file) | **`PENDING / DEFERRED`** | Tidak dilatih dan tidak digunakan dalam pipeline MVP. |
| **Python Web Stack** | `.venv` (`Python 3.11.9`, `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `joblib 1.5.2`) | **PERLU INSTALASI FASTAPI** | `fastapi`, `uvicorn`, `python-multipart`, `httpx` belum terpasang; akan dipasang ke `.venv` (drive `D:`). |

---

## B. Audit Backend Eksisting

- `BYOU-AI/src/ai_server.py`: Server `http.server` lama (*legacy*) yang masih menggunakan model Skin Tone lama (`models/skintone_model.pkl`) + engine Undertone heuristik dan **tidak** menjalankan Face Detection YuNet, Quality Gate Stage 2, Skin Tone Stage 3A, maupun Personal Color Stage 3B.
- **Keputusan Arsitektur:** Biarkan `src/ai_server.py` utuh (tidak merusak kompatibilitas historis), dan bangun layanan **FastAPI** baru yang bersih, aman, dan terstruktur di **`src/api/app.py`** dengan endpoint utama **`POST /api/v1/analyze`**, `GET /api/v1/health`, dan `GET /api/v1/model-info`.

---

## C. Audit Flutter Project (`D:\Semester 5\IPPL\BYOU`)

- **SDK & Environment:** Flutter SDK tersedia di `C:\Users\ASUS\flutter\bin\flutter.bat`, Android SDK di `C:\Users\ASUS\AppData\Local\Android\sdk`.
- **Struktur Halaman Aktif (`lib/halaman/`):**
  - `kamera_page.dart`: Sudah mendukung live camera (`camera: ^0.12.2`) + pilih dari galeri (`image_picker: ^1.1.2`) + preview.
  - `loading_page.dart`: Memanggil `ApiService.analyzeFacePhoto(...)`, tetapi sebelumnya langsung berpindah ke `HasilPage` menggunakan fallback lokal/statis saat server AI gagal atau offline.
  - `hasil_page.dart`: Masih menampilkan kartu **`Undertone`** di samping `Skin Tone` dan mengunci `Personal Color` untuk akun Free.
  - `services/api_service.dart`: Memanggil `http://$serverHost:8000/predict` (format base64 legacy) lalu jatuh ke `_localFallbackFromBytes()` / hardcoded `'Medium'` jika server tidak terjangkau.
  - `android/app/src/main/AndroidManifest.xml`: Sudah memiliki izin `CAMERA`, `INTERNET`, `READ_EXTERNAL_STORAGE` (<=32), `READ_MEDIA_IMAGES`, namun perlu `android:usesCleartextTraffic="true"` agar HP Android fisik dapat menghubungi server FastAPI lokal via HTTP LAN IP (mis. `http://192.168.x.x:8000`).
- **Celah yang Harus Diperbaiki pada Fase 4:**
  1. Ganti panggilan `analyzeFacePhoto()` agar memanggil **`POST http://$serverHost:8000/api/v1/analyze`** (`multipart/form-data`) dengan timeout memadai dan **TANPA fallback data palsu/hardcoded** saat server gagal atau foto ditolak quality gate.
  2. Tampilkan layar **Quality Feedback / Error Handling** yang jelas di `LoadingPage` (wajah tidak terdeteksi, multi-wajah, gelap, terang, buram, timeout, server tidak terjangkau) dengan tombol "Ambil Foto Ulang" / "Coba Lagi".
  3. Adaptasi `HasilPage` agar menampilkan hasil aktual **Skin Tone** + **Personal Color** + status kualitas analisis + badge `EXPERIMENTAL MVP — PENDING FINAL VALIDATION`, dan **tidak menampilkan hasil Undertone pada MVP**.
