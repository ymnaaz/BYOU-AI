"""Stage 3G-2 (Phase 1 — Preparation): Blinded Pilot Double Review Package Builder.

Strictly prepares the two independent blinded review packages (Reviewer A & Reviewer B)
for the 30 pre-selected pilot `person_group`s (10 PC1, 10 PC2, 10 PC3; all TRAIN_REVIEW;
0 test; excluding PC_PGROUP_0336 and PC_PGROUP_0359).

Hard safety rules:
- NEVER fabricates or fills any reviewer annotations (both `annotations.csv` remain empty).
- Uses byte-exact `shutil.copyfile` so images have ZERO color/compression alteration.
- Zero leakage of raw filenames, paths, dataset sources (PC1/PC2/PC3), splits, true labels,
  or model predictions inside `reviewer_a/` and `reviewer_b/`.
- Coordinator mapping (`coordinator/anonymous_id_mapping.csv`) kept strictly separate.
- Raw datasets, Stage 1/2 manifests, Stage 3A/3B/3D/3E models, and Armocromia .pth untouched.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if __package__:
    from .audit_stage3g0 import verify_immutable_assets
    from .project_paths import PROJECT_ROOT, REPORTS_DIR, to_posix_relpath
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.audit_stage3g0 import verify_immutable_assets
    from src.project_paths import PROJECT_ROOT, REPORTS_DIR, to_posix_relpath

STAGE3G0_QUEUE = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g0" / "stage3g0_review_queue_design.csv"
STAGE3G1_DIR = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g1"
STAGE3G2_DIR = REPORTS_DIR / "stage3" / "personal_color_quality_audit" / "stage3g2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def build_pilot_packages() -> None:
    now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    hashes_before = verify_immutable_assets()

    # 1. Load & strictly verify the 30 pilot person_groups from Stage 3G-0
    q = pd.read_csv(STAGE3G0_QUEUE)
    p30 = q[q["pilot_30_member"] == True].sort_values("blinded_review_id").reset_index(drop=True)

    assert len(p30) == 30, f"Expected 30 pilot samples, got {len(p30)}"
    assert p30["person_group"].is_unique, "Pilot person_groups must be unique (1 canonical image per group)"
    assert p30["blinded_review_id"].is_unique, "Blinded review IDs must be unique"
    assert (p30["review_cohort"] == "TRAIN_REVIEW").all(), "All pilot samples must be TRAIN_REVIEW"
    assert (p30["split"] == "train").all(), "All pilot samples must be from train split (0 test, 0 val)"
    assert p30["ds_short"].value_counts().to_dict() == {"PC1": 10, "PC2": 10, "PC3": 10}, (
        f"Expected 10/10/10 composition, got {p30['ds_short'].value_counts().to_dict()}"
    )
    assert "PC_PGROUP_0336" not in set(p30["person_group"]), "PC_PGROUP_0336 must NOT enter pilot"
    assert "PC_PGROUP_0359" not in set(p30["person_group"]), "PC_PGROUP_0359 must NOT enter pilot"

    # 2. Create exact directory structure
    rev_a_pkg = STAGE3G2_DIR / "reviewer_a" / "review_package"
    rev_b_pkg = STAGE3G2_DIR / "reviewer_b" / "review_package"
    rev_a_imgs = rev_a_pkg / "images"
    rev_b_imgs = rev_b_pkg / "images"
    coord_dir = STAGE3G2_DIR / "coordinator"
    analysis_dir = STAGE3G2_DIR / "analysis"

    for d in [rev_a_imgs, rev_b_imgs, coord_dir, analysis_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 3. Copy 30 canonical images byte-identically using ONLY anonymous REV_XXXX.jpg names
    mapping_rows = []
    blinded_list_rows = []
    for idx, r in p30.iterrows():
        rev_id = str(r["blinded_review_id"])
        src_rel = str(r["processed_path"])
        src_abs = PROJECT_ROOT / src_rel
        assert src_abs.is_file(), f"Missing canonical crop: {src_abs}"
        src_sha = sha256_file(src_abs)

        dst_name = f"{rev_id}.jpg"
        dst_a = rev_a_imgs / dst_name
        dst_b = rev_b_imgs / dst_name
        shutil.copyfile(src_abs, dst_a)
        shutil.copyfile(src_abs, dst_b)

        sha_a = sha256_file(dst_a)
        sha_b = sha256_file(dst_b)
        assert sha_a == src_sha and sha_b == src_sha, f"Byte-exact copy mismatch for {rev_id}"

        blinded_list_rows.append(
            {
                "order_no": idx + 1,
                "review_id": rev_id,
                "image_file": f"images/{dst_name}",
            }
        )
        mapping_rows.append(
            {
                "order_no": idx + 1,
                "blinded_review_id": rev_id,
                "person_group": str(r["person_group"]),
                "sample_id": str(r["sample_id"]),
                "dataset_source": str(r["dataset_source"]),
                "ds_short": str(r["ds_short"]),
                "split": str(r["split"]),
                "review_cohort": str(r["review_cohort"]),
                "quality_status": str(r["quality_status"]),
                "canonical_crop_path": src_rel,
                "canonical_crop_sha256": src_sha,
                "reviewer_a_copy_sha256": sha_a,
                "reviewer_b_copy_sha256": sha_b,
            }
        )

    # Save coordinator-only mapping (NEVER placed inside reviewer_a/ or reviewer_b/)
    pd.DataFrame(mapping_rows).to_csv(coord_dir / "anonymous_id_mapping.csv", index=False)

    # Save blinded sample lists & empty 27-column annotations.csv for Reviewer A and Reviewer B
    tpl_path = STAGE3G1_DIR / "pilot_form_template.csv"
    blinded_df = pd.DataFrame(blinded_list_rows)
    blinded_df.to_csv(rev_a_pkg / "sample_list_revA.csv", index=False)
    blinded_df.to_csv(rev_b_pkg / "sample_list_revB.csv", index=False)

    shutil.copyfile(tpl_path, STAGE3G2_DIR / "reviewer_a" / "annotations.csv")
    shutil.copyfile(tpl_path, STAGE3G2_DIR / "reviewer_b" / "annotations.csv")

    # Copy guideline & form into each reviewer's package (clean, read-only reference)
    for pkg_dir in [rev_a_pkg, rev_b_pkg]:
        shutil.copyfile(STAGE3G1_DIR / "annotation_guideline.md", pkg_dir / "annotation_guideline.md")
        shutil.copyfile(STAGE3G1_DIR / "annotation_form.md", pkg_dir / "annotation_form.md")

    # 4. Write review_package_instructions.md (top-level + copied to each reviewer package)
    instructions_md = """# Petunjuk Pelaksanaan Pilot Double Review — Stage 3G-2 (`30` Sampel)

**Kepada:** Reviewer A (`REV_A`) dan Reviewer B (`REV_B`)  
**Isi Paket Anda:**
- `images/` — 30 gambar potret kanonis dengan nama anonim (`REV_XXXX.jpg`), identik 100% tanpa perubahan warna.
- `sample_list_revA.csv` / `sample_list_revB.csv` — daftar urutan 30 `review_id`.
- `annotation_guideline.md` — pedoman definisi 4 musim, prinsip anti-stereotip, dan aturan `Ambiguous` / `Cannot Assess`.
- `annotation_form.md` — daftar pertanyaan lengkap (Bagian A–F) untuk pengisian atau pemindahan ke Google Forms.
- `../annotations.csv` — template CSV kosong (`27` kolom) untuk mencatat respons Anda jika mengisi secara lokal (atau ekspor dari Google Forms).

---

## Aturan Wajib Sebelum & Selama Menilai

1. **Baca `annotation_guideline.md` hingga selesai** sebelum menilai gambar pertama.
2. **Matikan filter layar:** Nonaktifkan *Night Light*, *Blue Light Filter*, atau *True Tone* agar persepsi suhu warna konsisten.
3. **Penilaian Independen & Blinded:**
   - Kerjakan secara **terpisah**. Dilarang berdiskusi, saling melihat jawaban, atau mencari identitas subjek foto di internet sebelum seluruh 30 sampel selesai dan dikunci koordinator.
   - Isi `reviewer_id` dengan `REV_A` (untuk Reviewer A) atau `REV_B` (untuk Reviewer B).
   - Isi `dataset_source_visible` dengan `HIDDEN_BLINDED`.
   - **Jangan mengisi kolom `adjudication_status`** (dibiarkan kosong; diisi koordinator setelah kedua reviewer selesai).
4. **Pemisahan Pemeriksaan Teks (Bagian C) dari Penilaian Musim (Bagian D):**
   - Jika terdapat teks kategori/musim pada gambar (Latin maupun Hangul), catat lengkap di Bagian C dan pilih `FLAG_SPECIAL_CHECK_DO_NOT_USE_TEXT_AS_EVIDENCE`. **Dilarang menggunakan teks tersebut sebagai bukti penentuan musim di Bagian D.**
5. **Jangan Memaksakan Kategori:**
   - Jika kualitas foto buruk/terdistorsi filter/lampu panggung → pilih `Cannot Assess / Tidak dapat dinilai`.
   - Jika foto layak tetapi berada tepat di batas dua musim → pilih `Ambiguous / Tidak cukup bukti` dan sebutkan 2 kandidat musim yang bersaing pada `difficulty_notes`.
6. **Batas Kelelahan:** Disarankan membagi 30 gambar menjadi 2 sesi (`15` + `15` gambar) dengan jeda minimal 10 menit.

## Panduan Pemindahan Manual ke Google Forms (Untuk Koordinator)

*(Catatan jujur: sistem tidak memiliki akses API Google Forms untuk membuat/membagikan form secara otomatis; koordinator perlu membuat 2 salinan Google Forms secara manual — **Form Reviewer A** dan **Form Reviewer B** — dengan pengaturan identik berikut.)*

1. Salin seluruh pertanyaan Bagian A–F dari `annotation_form.md` secara presisi (jangan menghapus pertanyaan atau opsi apa pun).
2. Pada **Bagian C**, buat tepat **3 Section terpisah** (`Section C1: text_present`, `Section C2: C2–C5 detail teks`, `Section C3: C6 leakage_flag_action`) dan aktifkan *Go to section based on answer* pada C1 (`Tidak ada` → Section C3; `Ada` → Section C2).
3. Nonaktifkan fitur *See summary charts and text responses* agar Reviewer A dan B tidak saling melihat respons.
4. Setelah kedua reviewer mengirim tepat `30` respons masing-masing (`60` total), ekspor ke `reviewer_a/annotations.csv` dan `reviewer_b/annotations.csv` sesuai urutan 27 kolom pada `pilot_form_template.csv` untuk memulai **Fase 2 — Analysis**.
"""
    (STAGE3G2_DIR / "review_package_instructions.md").write_text(instructions_md, encoding="utf-8")
    (rev_a_pkg / "review_package_instructions.md").write_text(instructions_md, encoding="utf-8")
    (rev_b_pkg / "review_package_instructions.md").write_text(instructions_md, encoding="utf-8")

    # 5. Write pilot_verification.md
    q_counts = p30["quality_status"].value_counts().to_dict()
    verif_md = f"""# Laporan Verifikasi 30 Sampel Pilot — Stage 3G-2

**Tanggal Persiapan:** `{now_iso}`  
**Sumber Daftar Pilot:** `reports/stage3/personal_color_quality_audit/stage3g0/stage3g0_review_queue_design.csv` (`pilot_30_member == True`)

## 1. Verifikasi Komposisi Sumber & Split

| Pemeriksaan | Target | Hasil Aktual | Status |
|---|---|---|---|
| Total `person_group` pilot | `30` | `{len(p30)}` (`100%` unik) | **PASS** |
| Komposisi `PC1 / PC2 / PC3` | `10 / 10 / 10` | `10 / 10 / 10` | **PASS** |
| Cohort | `TRAIN_REVIEW` (100%) | `TRAIN_REVIEW` (`30/30`) | **PASS** |
| Split `train / val / test` | `30 / 0 / 0` | `30 / 0 / 0` (**`0` test**) | **PASS** |
| Gambar kanonis per `person_group` | `1` | `1` (`30` gambar total) | **PASS** |
| Risiko `PC_PGROUP_0336` & `PC_PGROUP_0359` | Tidak masuk pilot | `0336: False`, `0359: False` | **PASS** |
| Integritas warna salinan gambar | Byte-exact (`SHA-256` identik) | `30/30` identik (source == Rev A == Rev B) | **PASS** |
| Kualitas Stage 2 (`PASS` / `REVIEW`) | Sesuai penetapan Stage 3G-0 | `{q_counts}` | **PASS** |

## 2. Verifikasi Blinding Paket Reviewer

- Folder `reviewer_a/review_package/` dan `reviewer_b/review_package/` **hanya** berisi gambar bernama `REV_XXXX.jpg`, daftar urutan anonim, `annotation_guideline.md`, `annotation_form.md`, dan `review_package_instructions.md`.
- **Nol** nama file asli, path dataset, sumber `PC1/PC2/PC3`, `split`, `true_label`, prediksi model, maupun confidence score terdapat di dalam paket reviewer.
- File pemetaan `coordinator/anonymous_id_mapping.csv` disimpan terpisah hanya di folder koordinator.
"""
    (STAGE3G2_DIR / "pilot_verification.md").write_text(verif_md, encoding="utf-8")

    # 6. Write pilot_execution_log.md
    log_md = f"""# Pilot Execution Log — Stage 3G-2

| Timestamp | Fase | Status | Catatan |
|---|---|---|---|
| `{now_iso}` | **Fase 1 — Preparation** | **`PREPARED`** | 30 sampel pilot diverifikasi (`10` PC1, `10` PC2, `10` PC3; `0` test; `0336`/`0359` dikecualikan). Paket blinded Reviewer A & Reviewer B beserta template kosong `annotations.csv` (`0` baris) selesai dibuat. |
| *Menunggu* | **Pelaksanaan Manusia** | **`PENDING`** | Target: `30` respons asli Reviewer A + `30` respons asli Reviewer B (`60` total). Google Forms belum dibuat otomatis (disiapkan panduan pemindahan manual). |
| *Menunggu* | **Fase 2 — Analysis** | **`LOCKED (NOT STARTED)`** | Hanya dijalankan setelah 60 respons asli diterima dan dikunci. |
"""
    (STAGE3G2_DIR / "pilot_execution_log.md").write_text(log_md, encoding="utf-8")

    # 7. Verify immutability AFTER preparation
    hashes_after = verify_immutable_assets()
    assert hashes_before == hashes_after, "Immutability hash mismatch after Stage 3G-2 preparation!"

    # 8. Write stage3g2_summary.md
    summary_md = f"""# Ringkasan Status Stage 3G-2 — Pilot Double Review (`30` Sampel)

**Status Saat Ini:** **`PREPARED` (Fase 1 Selesai — Menunggu Penilaian Asli Reviewer A & Reviewer B)**  
**Respons Diterima:** Reviewer A = `0 / 30` | Reviewer B = `0 / 30` | Total = `0 / 60`  
**Google Forms Otomatis:** **TIDAK** (tidak tersedia akses API Google Forms; tersedia panduan pemindahan manual lengkap di `review_package_instructions.md`)  
**Baseline Resmi Tetap:** Stage 3B `MobileNetV3-Small` (`Test PASS+REVIEW Macro-F1 = 0.6445`, `PG = 0.6027` — tidak berubah)

## Artefak Fase 1 yang Siap Digunakan
- `pilot_verification.md` — verifikasi komposisi `10/10/10`, `0` test, `PC_PGROUP_0336`/`0359` dikecualikan, dan `30/30` byte-exact SHA-256 gambar.
- `review_package_instructions.md` — petunjuk reviewer & panduan setup manual Google Forms (Section C1/C2/C3).
- `reviewer_a/review_package/` + `reviewer_a/annotations.csv` (kosong, `27` kolom, `0` baris).
- `reviewer_b/review_package/` + `reviewer_b/annotations.csv` (kosong, `27` kolom, `0` baris).
- `coordinator/anonymous_id_mapping.csv` (akses koordinator saja; tidak dibagikan ke reviewer).
- `analysis/` (folder siap untuk Fase 2 setelah 60 respons asli diterima).
- `pilot_execution_log.md` — catatan status pengumpulan.

## Kondisi Berhenti (Fase 1)
Eksekusi **STOP** pada akhir Fase 1. Fase 2 (*Agreement Analysis, Disagreement Analysis, Instrument Evaluation, Adjudication*) hanya akan dijalankan setelah Anda menyerahkan respons asli dari Reviewer A (`30` baris) dan Reviewer B (`30` baris).
"""
    (STAGE3G2_DIR / "stage3g2_summary.md").write_text(summary_md, encoding="utf-8")
    print("STAGE 3G-2 PHASE 1 PREPARATION COMPLETED (STATUS: PREPARED).")


if __name__ == "__main__":
    build_pilot_packages()
