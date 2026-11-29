# Laporan Manifest Dataset & Group Split (Tahap 1)

**Tanggal:** 29 November 2026  
**Status:** Manifest Selesai Dibuat — Bebas Data Leakage (`0` Overlap `person_id` antar Split)  
**Catatan:** Belum melakukan training model baru.

---

## 1. Hasil Pencarian Dataset Publik untuk Label Undertone (`Warm`, `Cool`, `Neutral`)

Sesuai keputusan Anda (**Opsi B**: tidak mengarang atau membuat label `Neutral` dari threshold probabilitas), kami telah menelusuri repositori publik (Kaggle, Hugging Face, GitHub, dan Roboflow Universe) untuk mencari dataset wajah legal yang memiliki label ground-truth **`Warm`, `Cool`, dan `Neutral` Undertone**:

1. **Kondisi Dataset Publik di Kaggle / Hugging Face / Roboflow:**
   - Hampir seluruh dataset kulit publik berskala besar yang berlisensi terbuka (seperti *FairFace*, *CelebA*, *Casual Conversations / Monk Skin Tone*, dan *Fitzpatrick17k*) hanya menyediakan label **Skin Tone / Kedalaman Kulit** (skala 1–6 Fitzpatrick atau skala 1–10 MST), **bukan label Undertone (`Warm`, `Cool`, `Neutral`)**.
   - Di Hugging Face dan Roboflow Universe, dataset *Personal Color / Armocromia* publik yang tersedia (termasuk `personal color.v1i.multiclass` yang ada di repo ini) menggunakan sistem **4 musim (`Spring`, `Summer`, `Fall/Autumn`, `Winter`)** yang secara definisi membagi musim menjadi 2 kutub undertone:
     - `Spring` & `Fall` $\rightarrow$ **`Warm`**
     - `Summer` & `Winter` $\rightarrow$ **`Cool`**
   - Repositori akademik/skripsi di GitHub yang meneliti klasifikasi 3 kelas (*Warm, Cool, Neutral*) umumnya menggunakan dataset privat (foto responden mahasiswa/klinik kecantikan atau hasil anotasi terhadap katalog shade foundation brand kosmetik berlabel *W / C / N*) yang gambar wajahnya tidak dipublikasikan secara bebas karena alasan privasi wajah.

2. **Implikasi Jujur bagi Proyek COCOKIN-AI:**
   - Dari data legal yang kita miliki saat ini, label ground-truth Undertone yang valid dan dapat dipertanggungjawabkan adalah **2 kelas: `Warm` dan `Cool`** (dari `personal_color_manifest.csv`).
   - Jika Anda ingin model memprediksi kelas ke-3 (**`Neutral`**) sebagai hasil supervised learning murni, Anda perlu menambahkan minimal **30–50 foto wajah unik** (misalnya dari pengumpulan responden sendiri / anotasi manual terverifikasi) yang diberi label `Neutral` ke dalam manifest. Selama data `Neutral` tersebut belum ditambahkan, kita tidak akan mengarang label `Neutral`.

---

## 2. Manifest 1: Dataset Skin Tone (`dataset/manifests/skintone_manifest.csv`)

### A. Ringkasan Data & `person_id`
* **Sumber:** Folder `dataset/skintone_dataset 1/all_cropped_images_by_class` & `all_cropped_skin_only_images` (*Brazilian Faces, Faces 94, Faces 95, LFW, FairFace*).
* **Cara Ekstraksi `person_id`:** Diambil dari prefix identitas subjek pada setiap nama file (`<id_subjek>_<nama_dataset>`, contoh: `104_Brazilian Faces`, `asewil_Faces 94`, `Woody_Allen_LFW`).
* **Total Gambar:** **14.278 gambar**
* **Total `person_id` Unik:** **1.878 orang unik** (rata-rata ~7,6 foto per orang).

### B. Pembagian Group Split (`Train` / `Validation` / `Test`)
Menggunakan `StratifiedGroupKFold(n_splits=7, random_state=42)` dengan `group = person_id`:
* **Train (~71.4%):** **10.198 gambar** dari **1.358 `person_id` unik**
* **Validation (~14.3%):** **2.040 gambar** dari **269 `person_id` unik**
* **Test (~14.3%):** **2.040 gambar** dari **251 `person_id` unik**

### C. Verifikasi Kebocoran Data (*Data Leakage Check*)
* Irisan `person_id` antara **Train $\cap$ Validation**: **`0` orang**
* Irisan `person_id` antara **Train $\cap$ Test**: **`0` orang**
* Irisan `person_id` antara **Validation $\cap$ Test**: **`0` orang**

### D. Distribusi Kelas Skin Tone (3 Kelas Target COCOKIN)

| Split | `Light` (MST 1–3) | `Medium` (MST 4–7) | `Deep` (MST 8–10) | Total Gambar | Total `person_id` Unik |
|---|---|---|---|---|---|
| **Train** | 7.919 (77.65%) | 2.175 (21.33%) | 104 (1.02%) | **10.198** | **1.358** |
| **Validation** | 1.584 (77.65%) | 435 (21.32%) | 21 (1.03%) | **2.040** | **269** |
| **Test** | 1.584 (77.65%) | 435 (21.32%) | 21 (1.03%) | **2.040** | **251** |
| **Total** | **11.087 (77.65%)** | **3.045 (21.33%)** | **146 (1.02%)** | **14.278** | **1.878** |

### E. Distribusi Detail Skala MST 1–10

| Split | MST 1 | MST 2 | MST 3 | MST 4 | MST 5 | MST 6 | MST 7 | MST 8 | MST 9 | MST 10 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Train** | 1.052 | 3.905 | 2.962 | 1.022 | 663 | 341 | 149 | 40 | 43 | 21 | **10.198** |
| **Validation** | 150 | 774 | 660 | 224 | 163 | 43 | 5 | 21 | 0 | 0 | **2.040** |
| **Test** | 96 | 1.006 | 482 | 218 | 119 | 70 | 28 | 20 | 0 | 1 | **2.040** |
| **Total** | **1.298** | **5.685** | **4.104** | **1.464** | **945** | **454** | **182** | **81** | **43** | **22** | **14.278** |

### F. Dokumentasi *Class Imbalance* (Skin Tone)
* Dataset ini mengalami **ketimpangan kelas yang sangat tinggi**:
  * Rasio `Light : Medium : Deep` adalah sekitar **`76 : 21 : 1`**.
  * Kelas `Deep` hanya memiliki total 146 gambar (104 di Train, 21 di Validation, 21 di Test).
* **Strategi Penanganan Saat Training (Tahap 6 Nanti):**
  1. Menggunakan `class_weight='balanced'` atau *balanced subsampling per person_id* pada data `Train` agar model tidak bias menebak `Light` terus-menerus.
  2. Mengevaluasi model menggunakan **Macro F1-Score**, **Per-Class Recall**, dan **Confusion Matrix**, bukan hanya akurasi total.

---

## 3. Manifest 2: Dataset Personal Color & Undertone (`dataset/manifests/personal_color_manifest.csv`)

### A. Mengapa Sebelumnya Terlihat Ada "Konflik Label" & Bagaimana Diselesaikan?
* Pada audit awal, kami melihat prefix nama file seperti `img13_jpg` muncul 12 kali dengan 4 label musim berbeda (`spring`, `summer`, `fall`, `winter`).
* Setelah diuji menggunakan **Perceptual Difference Hash 256-bit (16x16 dHash)** yang dikombinasikan dengan `base_prefix`:
  * Terbukti bahwa pembuat dataset di Roboflow mengumpulkan foto dari 4 folder musim terpisah, di mana masing-masing folder memiliki file bernama `img1.jpg`, `img2.jpg`, ..., `img13.jpg`, lalu setiap foto di-augmentasi brightness-nya 3x oleh Roboflow.
  * Jadi `img13_jpg` yang berlabel `spring` (3 versi brightness) dan `img13_jpg` yang berlabel `winter` (3 versi brightness) adalah **foto orang yang benar-benar berbeda**, bukan satu foto yang salah dilabeli!
  * Ketika pengelompokan `person_id` dilakukan menggunakan **`base_prefix` + kemiripan struktur visual dHash 256-bit (Hamming distance $\le 20$)**, seluruh 531 foto terkelompokkan dengan sempurna menjadi **246 `person_id` unik (cluster foto sumber)** dengan **`0` konflik label**!

### B. Ringkasan Data & Pembagian Group Split (`Train` / `Validation` / `Test`)
* **Total Gambar:** **531 gambar**
* **Total `person_id` Unik (Wajah Sumber):** **246 orang unik** (rata-rata ~2,16 versi augmentasi per orang).
* Seluruh versi augmentasi dari satu orang (`person_id`) dikunci di dalam split yang sama:
  * **Train (~71.4%):** **379 gambar** dari **176 `person_id` unik**
  * **Validation (~14.3%):** **76 gambar** dari **35 `person_id` unik**
  * **Test (~14.3%):** **76 gambar** dari **35 `person_id` unik**

### C. Verifikasi Kebocoran Data (*Data Leakage Check*)
* Irisan `person_id` antara **Train $\cap$ Validation**: **`0` orang**
* Irisan `person_id` antara **Train $\cap$ Test**: **`0` orang**
* Irisan `person_id` antara **Validation $\cap$ Test**: **`0` orang**
*(Catatan: Pada split bawaan Roboflow sebelumnya terdapat 43 prefix bocor lintas split; pada manifest baru ini kebocoran tersebut sudah **0**).*

### D. Distribusi Kelas Personal Color (4 Kelas Target Awal COCOKIN)

#### 1. Berdasarkan Jumlah Gambar (531 Gambar):
| Split | `Warm Spring` (`spring`) | `Warm Autumn` (`fall`) | `Cool Winter` (`winter`) | `Cool Summer` (`summer`) | Total Gambar |
|---|---|---|---|---|---|
| **Train** | 137 (36.1%) | 110 (29.0%) | 87 (23.0%) | 45 (11.9%) | **379** |
| **Validation** | 28 (36.8%) | 22 (28.9%) | 17 (22.4%) | 9 (11.8%) | **76** |
| **Test** | 28 (36.8%) | 23 (30.3%) | 17 (22.4%) | 8 (10.5%) | **76** |
| **Total** | **193 (36.3%)** | **155 (29.2%)** | **121 (22.8%)** | **62 (11.7%)** | **531** |

#### 2. Berdasarkan Jumlah `person_id` Unik (246 Wajah Sumber Unik):
| Split | `Warm Spring` | `Warm Autumn` | `Cool Winter` | `Cool Summer` | Total `person_id` |
|---|---|---|---|---|---|
| **Train** | 65 | 49 | 40 | 22 | **176** |
| **Validation** | 14 | 10 | 8 | 3 | **35** |
| **Test** | 14 | 10 | 7 | 4 | **35** |
| **Total** | **93 (37.8%)** | **69 (28.0%)** | **55 (22.4%)** | **29 (11.8%)** | **246** |

### E. Distribusi Kelas Undertone (2 Kelas Ground-Truth: `Warm` vs `Cool`)

| Split | `Warm` (`Warm Spring` + `Warm Autumn`) | `Cool` (`Cool Summer` + `Cool Winter`) | `Neutral` | Total Gambar |
|---|---|---|---|---|
| **Train** | 247 (65.2%) | 132 (34.8%) | 0 *(Belum ada dataset)* | **379** |
| **Validation** | 50 (65.8%) | 26 (34.2%) | 0 *(Belum ada dataset)* | **76** |
| **Test** | 51 (67.1%) | 25 (32.9%) | 0 *(Belum ada dataset)* | **76** |
| **Total** | **348 (65.5%)** | **183 (34.5%)** | **0** | **531** |

### F. Dokumentasi *Class Imbalance* (Personal Color & Undertone)
1. **Pada Personal Color:** Kelas `Cool Summer` memiliki jumlah sampel paling sedikit (62 gambar dari 29 orang unik, hanya ~11.7% dari total dataset), sedangkan `Warm Spring` memiliki 193 gambar dari 93 orang unik (~36.3%, lebih dari 3x lipat `Cool Summer`).
2. **Pada Undertone:** Kelas `Warm` mencakup **65.5%** (348 gambar) sedangkan `Cool` mencakup **34.5%** (183 gambar), dengan rasio sekitar `1.9 : 1`, dan belum terdapat sampel ground-truth untuk `Neutral`.
3. **Catatan Penting tentang Pre-Augmentation Roboflow:** Untuk `Validation` dan `Test` pada Tahap 7 & 8 nanti, kita juga dapat mengevaluasi hanya **1 gambar representatif per `person_id`** (35 orang di Validation, 35 orang di Test) agar metrik evaluasi tidak terdistorsi oleh gambar hasil augmentasi brightness Roboflow.
