# Pedoman Anotasi Personal Color BYOU-AI (`Stage 3G-1`)

**Versi:** `v1.0 (Draft untuk Persetujuan Sebelum Pilot Stage 3G-2)`  
**Proyek:** BYOU-AI (`D:\Semester 5\IPPL\BYOU-AI`)  
**Cakupan Kelas:** `Spring`, `Summer`, `Autumn`, `Winter` + status non-paksa `Ambiguous / Tidak cukup bukti` dan `Cannot Assess / Tidak dapat dinilai`  
**Status Dokumen:** Instrumen dokumentasi — belum digunakan untuk anotasi atau perubahan dataset.

---

## 1. Tujuan & Prinsip Dasar Reviewer

Pedoman ini digunakan oleh **dua reviewer independen** untuk menilai kelayakan gambar, memeriksa kebocoran label teks, dan mencatat penilaian kategori Personal Color berbasis bukti visual pada sampel anonim (`REV_XXXX`).

**Delapan Prinsip Wajib:**
1. **Blinding Penuh:** Reviewer tidak boleh melihat label asli dataset, nama file mentah, prediksi model, confidence score model, ataupun jawaban reviewer lain selama penilaian independen.
2. **Independensi:** Reviewer A dan Reviewer B mengisi form secara terpisah tanpa berdiskusi sebelum seluruh batch selesai.
3. **Anti-Simplifikasi & Anti-Stereotip:** Dilarang menentukan musim hanya dari satu ciri fisik (warna kulit, tingkat kecerahan kulit, warna rambut, atau warna mata semata).
   - Kulit terang **tidak otomatis** `Summer` atau `Spring`.
   - Kulit gelap **tidak otomatis** `Autumn` atau `Winter`.
   - Kulit kekuningan/olive **tidak otomatis** `Warm` (`Spring`/`Autumn`).
   - Rambut hitam atau mata cokelat gelap **tidak otomatis** `Winter` (sangat umum di populasi Asia pada keempat musim).
4. **Penilaian Holistik Multi-Dimensi:** Evaluasi mempertimbangkan interaksi keseluruhan antara *temperature/undertone*, *value* (kecerahan), *chroma/clarity* (kejernihan vs kelembutan), dan *contrast* (kontras antar fitur wajah–mata–alis–rambut alami).
5. **Kejujuran terhadap Batasan Foto:** Satu foto digital tanpa *draping* fisik dan tanpa kalibrasi *white balance* **tidak selalu cukup** untuk menentukan Personal Color secara pasti.
6. **Tidak Memaksakan Kelas:** Jika bukti visual tidak memadai atau foto terganggu faktor pencahayaan/filter/makeup berat, reviewer **wajib** memilih `Ambiguous / Tidak cukup bukti` atau `Cannot Assess / Tidak dapat dinilai`.
7. **Pemisahan Pemeriksaan Teks dari Penilaian Musim:** Teks yang tertanam pada gambar (seperti `"SUMMER PALE"` atau teks Hangul `"봄 웜톤"`) **dilarang** dijadikan bukti penentuan musim; foto tersebut harus ditandai di Bagian C sebagai kebocoran label.
8. **Bukti Tertulis Wajib:** Setiap keputusan harus disertai catatan karakteristik visual yang diamati, bukan sekadar intuisi.

---

## 2. Keterbatasan Penilaian Personal Color Berbasis Foto Digital

Reviewer wajib memahami dan menghormati batasan berikut sebelum menilai:
- **Tidak ada standar klinis/fisik dalam foto tunggal:** Praktik Personal Color profesional umumnya menggunakan *draping* kain berwarna di bawah pencahayaan netral terkalibrasi tanpa makeup `[NEEDS_REFERENCE: literatur baku metode draping Personal Color / Seasonal Color Analysis]`.
- **Distorsi kamera & white balance:** Kamera ponsel, lampu studio berwarna, lampu panggung, atau *auto white balance* dapat menggeser kesan kulit ke arah kekuningan (tampak lebih *warm*) atau kebiruan/merah muda (tampak lebih *cool*).
- **Makeup, filter, dan rambut diwarnai:** Foundation, blush, lipstik, softlens, filter kecantikan, serta pewarnaan/bleaching rambut dapat menutupi *undertone* dan *contrast* alami subjek.
- **Konsekuensi metodologis:** Penilaian reviewer pada proyek ini bertujuan meningkatkan **konsistensi observasi visual dan kualitas data**, bukan mengklaim kebenaran absolut (*ground truth* profesional) dari satu foto.

---

## 3. Definisi Operasional Empat Kategori Personal Color

Definisi operasional berikut disusun menggunakan kerangka 4 dimensi umum (*temperature*, *value*, *chroma/clarity*, *contrast*) `[NEEDS_REFERENCE: teori 4-Season / 12-Season Color Analysis, mis. Carole Jackson / Sci\ART / Munsell color dimensions]` untuk menjaga konsistensi antarreviewer tanpa aturan stereotip tunggal:

| Kategori | Kecenderungan *Temperature* | Kecenderungan *Value* (Kecerahan) | Kecenderungan *Chroma / Clarity* | Kecenderungan *Contrast* | Catatan Operasional (Bukan Aturan Tunggal) |
|---|---|---|---|---|---|
| **`Spring`** | Cenderung **Warm** (kesan hangat/keemasan/peach pada harmonisasi keseluruhan) | **Light hingga Medium** | **Clear / Bright** (kesan warna fitur jernih, segar, tidak berkabut/keabuan) | **Rendah hingga Sedang** | Dapat dimiliki individu dengan berbagai tingkat kecerahan kulit maupun warna rambut selama kesan keseluruhan hangat, cerah, dan jernih. |
| **`Summer`** | Cenderung **Cool** (kesan sejuk/pinkish/ashy pada harmonisasi keseluruhan) | **Light hingga Medium** | **Muted / Soft** (kesan warna fitur lembut, halus, sedikit *cool-ashy*, tidak tajam/kontras keras) | **Rendah hingga Sedang** | Tidak terbatas pada kulit sangat terang; ciri pembeda utamanya adalah perpaduan kesan sejuk (*cool*) dengan kelembutan (*muted/low contrast*). |
| **`Autumn`** | Cenderung **Warm** (kesan hangat/keemasan/earthy pada harmonisasi keseluruhan) | **Medium hingga Deep** | **Muted / Rich** (kesan warna fitur hangat yang dalam, *earthy*, lembut/kaya, tidak neon) | **Sedang** | Tidak identik dengan kulit gelap semata; individu berkulit terang dengan harmonisasi hangat-lembut (*soft warm*) juga dapat termasuk `Autumn`. |
| **`Winter`** | Cenderung **Cool** (kesan sejuk/kebiruan/netral-sejuk pada harmonisasi keseluruhan) | **Medium hingga Deep** (atau kulit sangat terang dengan rambut/mata sangat gelap) | **Clear / High Clarity** (kesan warna fitur tajam, bersih, tidak berkabut) | **Tinggi** (selisih terang-gelap jelas antar kulit, mata, alis, dan rambut) | Tidak semua pemilik rambut hitam adalah `Winter`; harus disertai kesan sejuk (*cool*) dan/atau kejernihan serta kontras yang nyata. |

> [!IMPORTANT]
> **Pengingat Kritis:** Jika dua atau lebih dimensi di atas saling bertentangan atau tidak dapat dibaca dengan jelas dari foto (misalnya *undertone* tertutup pencahayaan kuning atau rambut di-bleaching ekstrem), **jangan menebak** — gunakan `Ambiguous / Tidak cukup bukti` atau `Cannot Assess / Tidak dapat dinilai`.

---

## 4. Perbedaan Gambar Tidak Layak, Ambigu, dan Sulit Dibedakan

Reviewer wajib membedakan tiga kondisi berbeda berikut agar pencatatan tidak rancu:

1. **Gambar Tidak Layak (`Cannot Assess / Tidak dapat dinilai` → Keputusan `Reject` atau `Cannot Assess`):**
   - Masalah berasal dari **kualitas teknis atau gangguan berat pada foto**, sehingga sinyal warna asli subjek tidak dapat diamati.
   - Contoh: lampu panggung berwarna ungu/biru/kuning pekat, *overexposure* yang membuat wajah putih rata (*blown out*), *underexposure* sangat gelap, blur berat, wajah tertutup objek/rambut, multi-wajah yang membingungkan subjek utama, atau filter/makeup panggung ekstrem.
2. **Gambar Ambigu (`Ambiguous / Tidak cukup bukti` → Keputusan `Needs Review`):**
   - Foto **cukup layak secara teknis** (wajah jelas, pencahayaan memadai), tetapi tampilan visual subjek berada tepat di **perbatasan dua musim** (misalnya antara `Autumn` dan `Winter`, atau `Spring` dan `Summer`) sehingga tidak ada satu kategori yang cukup meyakinkan dari satu foto saja.
   - Reviewer mencatat dua kandidat musim yang bersaing di kolom `visual_evidence_notes` dan `difficulty_notes`.
3. **Kategori Sulit Dibedakan tetapi Masih Ada Bukti Visual Dominan (`Spring`/`Summer`/`Autumn`/`Winter` + Confidence `2` atau `3` → Keputusan `Needs Review`):**
   - Foto layak dan satu kategori tampak lebih masuk akal berdasarkan minimal dua dimensi warna, tetapi terdapat gangguan ringan (misalnya makeup ringan, pencahayaan sedikit hangat, atau rambut dicat) yang menurunkan keyakinan reviewer.

---

## 5. Cara Mencatat Bukti Visual Tanpa Stereotip

Saat mengisi kolom `visual_evidence_notes`, gunakan pola terstruktur berbasis observasi objektif:
- **Baik (Berbasis Multi-Dimensi & Konteks Foto):**  
  *"Pencahayaan tampak cukup netral tanpa filter mencolok. Harmonisasi kulit–bibir–rambut akar cenderung hangat (warm-leaning) dengan kontras rendah–sedang dan kejernihan cukup baik → mendukung Spring, namun lipstik cukup terang sehingga keyakinan 3/5."*
- **Buruk (Stereotip / Satu Fitur):**  
  *"Kulit putih dan rambut cokelat jadi pasti Summer."* ❌  
  *"Kulit sawo matang jadi pasti Autumn."* ❌  
  *"Rambut hitam tebal jadi pasti Winter."* ❌

---

## 6. Penanganan Khusus: Teks, Watermark, Filter, Makeup, & Pencahayaan Ekstrem

| Kondisi pada Gambar | Tindakan Wajib di Bagian B & C | Dampak ke Bagian D & F |
|---|---|---|
| **Teks kategori/musim** (Latin seperti `"SUMMER PALE"` atau Hangul seperti `"봄 웜톤"`, `"여름"`, `"가을"`, `"겨울"`, `"웜톤"`, `"쿨톤"`) | Bagian C: `text_present = Ada`, pilih `Nama kategori Personal Color` / `Deskripsi warna/musim`, `text_label_leakage_risk = Ya`, catat teks di `observed_text_transcript`, set `leakage_flag_action = FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE`. | **Dilarang menggunakan teks tersebut sebagai dasar penilaian.** Jika teks sudah memengaruhi objektivitas reviewer, pilih `Cannot Assess / Tidak dapat dinilai` atau `Needs Review` dan jelaskan di `difficulty_notes`. |
| **Watermark/logo non-label** (mis. logo media `bnt`, `SWAROVSKI`, URL situs) | Bagian C: `text_present = Ada`, `text_types = Watermark` / `Teks lainnya`, `text_label_leakage_risk = Tidak`, `leakage_flag_action = NONE`. | Lanjutkan penilaian Bagian D secara normal selama watermark tidak menutupi wajah. |
| **Filter / Color Grading Kuat** | Bagian B: `filter_color_shift = Terlihat jelas`. | Jika warna kulit/rambut jelas terdistorsi, pilih `Cannot Assess / Tidak dapat dinilai` dan `Reject` / `Cannot Assess`. |
| **Makeup Kuat / Panggung** | Bagian B: `makeup_strength = Cukup kuat` atau `Sangat kuat`. | Jika foundation/blush/lipstik/kontur menutupi warna alami kulit, turunkan keyakinan (`1–2`) dan pilih `Needs Review` atau `Cannot Assess`. |
| **Pencahayaan Ekstrem (Over/Underexposed, Stage Light)** | Bagian B: `lighting_adequacy = Terlalu terang` / `Terlalu gelap` / `Tidak merata`. | Jika warna kulit tidak dapat dibaca dengan wajar, pilih `Cannot Assess / Tidak dapat dinilai` dan `Reject` / `Cannot Assess`. |

---

## 7. Contoh Kasus Operasional (`Needs Review` vs `Cannot Assess` vs `Reject`)

1. **Kasus `Cannot Assess`:** Foto panggung konser dengan pencahayaan kebiruan/ungu kuat, rambut di-bleaching pirang, dan makeup panggung berat. *Tindakan:* `lighting_adequacy = Tidak merata`, `makeup_strength = Sangat kuat`, `visual_usability = Tidak layak`, `personal_color_category = Cannot Assess / Tidak dapat dinilai`, `confidence_score = 1`, `final_decision = Cannot Assess` (atau `Reject`).
2. **Kasus `Needs Review` (Ambigu):** Foto potret studio terang dan tajam tanpa makeup berat, namun karakter kulit terlihat netral dengan rambut cokelat sedang sehingga berada di batas tipis antara `Autumn` dan `Winter`. *Tindakan:* `visual_usability = Layak`, `personal_color_category = Ambiguous / Tidak cukup bukti`, `confidence_score = 2`, `final_decision = Needs Review`, catat kandidat `Autumn vs Winter` pada alasan.
3. **Kasus `Needs Review` (Teks Bocoran Label):** Foto potret jelas namun di pojok bawah terdapat tulisan `"SUMMER PALE"` atau tulisan Hangul `"봄 웜톤"`. *Tindakan:* Tandai lengkap di Bagian C (`text_label_leakage_risk = Ya`, `leakage_flag_action = FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE`), jangan gunakan teks sebagai bukti, dan set `final_decision = Needs Review` agar masuk pemeriksaan khusus.
4. **Kasus `Reject`:** Foto sangat buram, resolusi sangat rendah, wajah terpotong/tertutup, atau terdapat lebih dari satu wajah yang membuat subjek utama tidak jelas. *Tindakan:* `visual_usability = Tidak layak`, `personal_color_category = Cannot Assess / Tidak dapat dinilai`, `final_decision = Reject`.
