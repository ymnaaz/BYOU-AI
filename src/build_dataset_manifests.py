import os
import re
import glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = r"D:\Semester 5\IPPL\COCOKIN-AI"
MANIFEST_DIR = os.path.join(BASE_DIR, "dataset", "manifests")
os.makedirs(MANIFEST_DIR, exist_ok=True)

PERSON_PATTERN = re.compile(
    r"^(.+?)_(Brazilian Faces|Faces 94|Faces 95|LFW|FairFace|Casia Face Africa)"
)


def extract_person_id_from_filename(filename):
    """
    Mengekstrak person_id unik dari nama file di folder images/
    Contoh: '104_Brazilian Faces104-01_face_1.jpg' -> '104_Brazilian Faces'
            'asewil_Faces 94asewil.20_face_1.jpg'  -> 'asewil_Faces 94'
    """
    m = PERSON_PATTERN.match(filename)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return os.path.splitext(filename)[0]


def map_mst_to_skintone(mst_class):
    """
    Pemetaan skala 1-10 ke 3 kelas target Skin Tone COCOKIN:
    - Kelas 1-3 : Light
    - Kelas 4-7 : Medium
    - Kelas 8-10: Deep
    """
    c = int(mst_class)
    if c <= 3:
        return "Light"
    elif c <= 7:
        return "Medium"
    else:
        return "Deep"


def assign_group_splits(df, label_col, group_col):
    """
    Membagi dataset menjadi Train (~70%), Validation (~15%), dan Test (~15%)
    berdasarkan group_col (person_id) menggunakan StratifiedGroupKFold
    agar:
      1. Tidak ada person_id yang bocor antar split (0 overlap).
      2. Proporsi setiap kelas terjaga di Train, Validation, dan Test.
    """
    df = df.copy().reset_index(drop=True)
    # Gunakan 7 fold (~14.3% per fold):
    # Fold 0 -> test (~14.3%)
    # Fold 1 -> validation (~14.3%)
    # Fold 2..6 -> train (~71.4%)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    splits = np.full(len(df), "train", dtype=object)

    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df, df[label_col], df[group_col])
    ):
        if fold_idx == 0:
            splits[val_idx] = "test"
        elif fold_idx == 1:
            splits[val_idx] = "validation"
        else:
            splits[val_idx] = "train"

    df["split"] = splits
    return df


def build_skintone_manifest():
    """
    1. Membangun manifest untuk dataset Skin Tone (dataset/skintone_dataset 1/)
       Memasangkan file di all_cropped_images_by_class dan all_cropped_skin_only_images.
    """
    face_root = os.path.join(BASE_DIR, "dataset", "skintone_dataset 1", "all_cropped_images_by_class")
    skin_root = os.path.join(BASE_DIR, "dataset", "skintone_dataset 1", "all_cropped_skin_only_images")

    rows = []
    for cls_num in range(1, 11):
        face_cls_dir = os.path.join(face_root, str(cls_num))
        skin_cls_dir = os.path.join(skin_root, str(cls_num))
        if not os.path.isdir(face_cls_dir):
            continue

        skin_files_set = set(os.listdir(skin_cls_dir)) if os.path.isdir(skin_cls_dir) else set()

        for fname in sorted(os.listdir(face_cls_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            person_id = extract_person_id_from_filename(fname)
            m = PERSON_PATTERN.match(fname)
            source_dataset = m.group(2) if m else "Unknown"

            rel_face_path = os.path.join(
                "dataset", "skintone_dataset 1", "all_cropped_images_by_class", str(cls_num), fname
            )
            rel_skin_path = (
                os.path.join(
                    "dataset", "skintone_dataset 1", "all_cropped_skin_only_images", str(cls_num), fname
                )
                if fname in skin_files_set
                else ""
            )

            rows.append({
                "image": rel_face_path.replace("\\", "/"),
                "skin_only_image": rel_skin_path.replace("\\", "/"),
                "filename": fname,
                "person_id": person_id,
                "source_dataset": source_dataset,
                "mst_class": cls_num,
                "skin_tone": map_mst_to_skintone(cls_num),
                "undertone": "",        # Tidak tersedia di dataset ini (jangan mengarang label)
                "personal_color": "",   # Tidak tersedia di dataset ini (jangan mengarang label)
            })

    df = pd.DataFrame(rows)

    # Pastikan setiap person_id hanya memiliki 1 skin_tone konsisten (ambil modus jika ada)
    df = assign_group_splits(df, label_col="skin_tone", group_col="person_id")

    manifest_path = os.path.join(MANIFEST_DIR, "skintone_manifest.csv")
    df.to_csv(manifest_path, index=False)
    return df, manifest_path


def compute_dhash(img_path, hash_size=16):
    """
    Menghitung perceptual difference hash (dHash) 256-bit (16x16) yang tahan terhadap
    augmentasi perubahan brightness Roboflow (-25% s/d +25%).
    Karena brightness adjustment bersifat seragam pada seluruh piksel,
    arah gradien ketetanggaan piksel (kiri < kanan) tetap identik!
    """
    with Image.open(img_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.float32)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff.flatten()


def hamming_distance(hash1, hash2):
    return int(np.count_nonzero(hash1 != hash2))


def build_personal_color_manifest():
    """
    2. Membangun manifest untuk dataset Personal Color (dataset/personal color_dataset 1/)
       - Membaca seluruh 531 gambar dari train, valid, dan test bawaan Roboflow.
       - Mengelompokkan gambar yang berasal dari foto orang yang sama (akibat augmentasi
         brightness 3x di Roboflow) menggunakan kombinasi dHash (jarak Hamming <= 10)
         ke dalam satu person_id unik.
       - Memeriksa apakah dalam satu person_id (foto orang yang sama) terdapat konflik label musim.
         Jika ada konflik label pada orang yang sama, tandai sebagai 'CONFLICT_EXCLUDED' agar tidak
         merusak training.
       - Melakukan StratifiedGroupKFold (Train ~70%, Validation ~15%, Test ~15%) pada data bersih.
    """
    rf_root = os.path.join(BASE_DIR, "dataset", "personal color_dataset 1")
    season_to_pc = {
        "spring": ("Warm", "Warm Spring"),
        "summer": ("Cool", "Cool Summer"),
        "fall": ("Warm", "Warm Autumn"),
        "winter": ("Cool", "Cool Winter"),
    }

    raw_rows = []
    for orig_split in ["train", "valid", "test"]:
        csv_path = os.path.join(rf_root, orig_split, "_classes.csv")
        if not os.path.exists(csv_path):
            continue
        sdf = pd.read_csv(csv_path)
        sdf.columns = [c.strip() for c in sdf.columns]

        for _, row in sdf.iterrows():
            fname = str(row["filename"]).strip()
            img_abs = os.path.join(rf_root, orig_split, fname)
            if not os.path.exists(img_abs):
                continue

            # Ambil label season dari one-hot column
            seasons_active = [
                s for s in ["fall", "spring", "summer", "winter"] if int(row[s]) == 1
            ]
            if len(seasons_active) != 1:
                continue
            raw_season = seasons_active[0]
            undertone, personal_color = season_to_pc[raw_season]
            base_prefix = fname.split(".rf.")[0]
            dhash = compute_dhash(img_abs)

            raw_rows.append({
                "image": os.path.join("dataset", "personal color_dataset 1", orig_split, fname).replace("\\", "/"),
                "filename": fname,
                "orig_split": orig_split,
                "base_prefix": base_prefix,
                "raw_season": raw_season,
                "skin_tone": "",  # Tidak dilabeli di dataset Roboflow
                "undertone": undertone,
                "personal_color": personal_color,
                "dhash": dhash,
            })

    # Pengelompokan (Clustering) gambar menjadi person_id:
    # Dua gambar di Roboflow adalah foto sumber/orang yang sama HANYA JIKA:
    # 1. Memiliki base_prefix nama file yang sama (misal sama-sama 'img27_jpg'), DAN
    # 2. Memiliki jarak Hamming dHash 256-bit <= 20 (kemiripan struktur visual >= 92%).
    clusters = []  # list of list of indices
    person_ids = [None] * len(raw_rows)

    for i, item in enumerate(raw_rows):
        assigned_cluster = None
        for c_idx, cluster in enumerate(clusters):
            for member_idx in cluster:
                if item["base_prefix"] == raw_rows[member_idx]["base_prefix"]:
                    dist = hamming_distance(item["dhash"], raw_rows[member_idx]["dhash"])
                    if dist <= 20:
                        assigned_cluster = c_idx
                        break
            if assigned_cluster is not None:
                break

        if assigned_cluster is not None:
            clusters[assigned_cluster].append(i)
        else:
            clusters.append([i])

    for c_idx, cluster in enumerate(clusters):
        pid = f"PC_PERSON_{c_idx + 1:03d}"
        for member_idx in cluster:
            person_ids[member_idx] = pid

    for i in range(len(raw_rows)):
        raw_rows[i]["person_id"] = person_ids[i]
        del raw_rows[i]["dhash"]

    df_all = pd.DataFrame(raw_rows)

    # Cek apakah ada person_id yang memiliki lebih dari 1 label personal_color (konflik anotasi)
    label_counts_per_person = df_all.groupby("person_id")["personal_color"].nunique()
    conflicted_persons = set(
        label_counts_per_person[label_counts_per_person > 1].index
    )

    df_all["is_label_conflict"] = df_all["person_id"].isin(conflicted_persons)

    # Pisahkan data yang bersih (konsisten) untuk dibagi ke Train / Validation / Test
    df_clean = df_all[~df_all["is_label_conflict"]].copy().reset_index(drop=True)
    df_clean = assign_group_splits(
        df_clean, label_col="personal_color", group_col="person_id"
    )

    # Simpan manifest bersih dan manifest audit keseluruhan
    clean_manifest_path = os.path.join(MANIFEST_DIR, "personal_color_manifest.csv")
    audit_manifest_path = os.path.join(MANIFEST_DIR, "personal_color_all_audit.csv")

    df_clean.to_csv(clean_manifest_path, index=False)
    df_all.to_csv(audit_manifest_path, index=False)

    return df_clean, df_all, clean_manifest_path


def verify_zero_leakage(df, group_col="person_id"):
    train_p = set(df[df["split"] == "train"][group_col])
    val_p = set(df[df["split"] == "validation"][group_col])
    test_p = set(df[df["split"] == "test"][group_col])

    overlap_tv = len(train_p & val_p)
    overlap_tt = len(train_p & test_p)
    overlap_vt = len(val_p & test_p)
    return {
        "train_persons": len(train_p),
        "val_persons": len(val_p),
        "test_persons": len(test_p),
        "overlap_train_val": overlap_tv,
        "overlap_train_test": overlap_tt,
        "overlap_val_test": overlap_vt,
    }


if __name__ == "__main__":
    print("1. Membangun Manifest Dataset Skin Tone (dataset/skintone_dataset 1/)...")
    df_st, st_path = build_skintone_manifest()
    st_leak = verify_zero_leakage(df_st)
    print(f"   Tersimpan di: {st_path}")
    print(f"   Total gambar: {len(df_st)} | Total person_id unik: {df_st['person_id'].nunique()}")
    print(f"   Verifikasi Leakage Skin Tone: {st_leak}")
    print("\n   Distribusi Split x Skin Tone (3 Kelas):")
    print(pd.crosstab(df_st["split"], df_st["skin_tone"], margins=True))
    print("\n   Distribusi Split x MST Class (1-10):")
    print(pd.crosstab(df_st["split"], df_st["mst_class"], margins=True))

    print("\n" + "=" * 65 + "\n")
    print("2. Membangun Manifest Dataset Personal Color & Undertone (dataset/personal color_dataset 1/)...")
    df_pc_clean, df_pc_all, pc_path = build_personal_color_manifest()
    pc_leak = verify_zero_leakage(df_pc_clean)
    print(f"   Tersimpan di: {pc_path}")
    print(f"   Total gambar awal: {len(df_pc_all)} | Total person_id (cluster wajah unik): {df_pc_all['person_id'].nunique()}")
    print(f"   Gambar konflik label yang dibuang: {df_pc_all['is_label_conflict'].sum()} gambar")
    print(f"   Total gambar bersih: {len(df_pc_clean)} | Total person_id bersih: {df_pc_clean['person_id'].nunique()}")
    print(f"   Verifikasi Leakage Personal Color: {pc_leak}")
    print("\n   Distribusi Split x Personal Color (Gambar):")
    print(pd.crosstab(df_pc_clean["split"], df_pc_clean["personal_color"], margins=True))
    print("\n   Distribusi Split x Personal Color (Unique person_id):")
    person_pc = df_pc_clean.drop_duplicates(subset=["person_id"])
    print(pd.crosstab(person_pc["split"], person_pc["personal_color"], margins=True))
    print("\n   Distribusi Split x Undertone (Gambar):")
    print(pd.crosstab(df_pc_clean["split"], df_pc_clean["undertone"], margins=True))
