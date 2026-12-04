# Pipeline Resmi AI BYOU (MVP v1)

**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Cakupan:** Face Detection + Image Quality & Lighting Check + Skin Tone Classification + Personal Color Classification (**tanpa** ketergantungan pada Undertone Classification).

---

## 1. Alur Utama Pipeline AI MVP

```text
User Photo
    ↓
Face Detection (Non-Biometric — posisi & keberadaan wajah saja)
    ↓
Orientation Check (upright canonicalization)
    ↓
Image Quality & Lighting Check (blur, exposure, lighting, usability gate)
    ↓
Face Crop (wajah + konteks rambut/mata/alis)
    ↓
Skin ROI Extraction (4 zona kulit: dahi, pipi kiri, pipi kanan, rahang)
    ↓
Skin Tone Classification (Light / Medium / Deep)
    ↓
Personal Color Classification (Spring / Summer / Autumn / Winter)
    ↓
Result Generation (hasil terstruktur tanpa prediksi Undertone)
```

---

## 2. Ketentuan Gerbang Kualitas & Pencahayaan (*Quality & Lighting Gate*)

1. **Wajah Tidak Terdeteksi / Multi-Wajah Ambigu:** Hentikan pemrosesan dan minta pengguna mengambil foto ulang dengan satu wajah yang terlihat jelas di depan kamera.
2. **Foto Terlalu Gelap, Terlalu Terang, Blur, atau Kualitas Tidak Memadai:** Jangan paksakan inferensi; berikan instruksi perbaikan foto yang jelas (pencahayaan merata/netral, fokus tajam, hindari backlight/lampu berwarna ekstrem).
3. **Kualitas Perlu Diperiksa (`REVIEW` / Borderline):** Jangan langsung menganggap foto layak; berikan peringatan ketidakpastian atau minta foto ulang sesuai kebijakan UX yang ditetapkan pada Stage 6.
4. **Lolos Pemeriksaan (`PASS`):** Teruskan ke proses *Face Crop*, *Skin ROI Extraction*, *Skin Tone Classification*, dan *Personal Color Classification*.

> [!NOTE]
> **Validasi Foto Pengguna Nyata:** Pemeriksaan orientasi, kualitas, dan pencahayaan telah dibangun pada Stage 2, namun ambang batas dan performanya pada foto kamera ponsel pengguna nyata **tetap wajib divalidasi** pada Stage 5–8 sebelum produksi.
