# E016: fitur wajah & tangan (MediaPipe) + fitur pose -> LightGBM 9 kelas. Dibanding E011 (pose saja, label sama)
# dan blend terbaik E015. Folds terkunci per subjek; label = argumen (default v3).
# Jalankan dari folder lomba:  python scripts/eval_facehand.py [v3|v4]

import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, N_FOLDS, OOF, PRED, cv_report, fold_per_subjek, log_experiment, save_oof

warnings.filterwarnings("ignore")
VERSI_LABEL = sys.argv[1] if len(sys.argv) > 1 else "v3"
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]
# Nomor blendshape MediaPipe 9-22 = kedipan & lirikan mata (eyeBlink, eyeLookDown/In/Out/Up, eyeSquint, eyeWide).
NAMA_BLENDSHAPE_MATA = ["eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft",
                        "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
                        "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight"]


def ringkas_nilai(fitur, nama, nilai):
    # Rata-rata, std, min, max, rentang, dan kecepatan (rata-rata perubahan antar frame) dari deret 30 frame.
    fitur[f"{nama}_mean"] = np.nanmean(nilai)
    fitur[f"{nama}_std"] = np.nanstd(nilai)
    fitur[f"{nama}_min"] = np.nanmin(nilai)
    fitur[f"{nama}_max"] = np.nanmax(nilai)
    fitur[f"{nama}_rentang"] = np.nanmax(nilai) - np.nanmin(nilai)
    fitur[f"{nama}_kecepatan"] = np.nanmean(np.abs(np.diff(nilai)))


def jumlah_ganti_arah(nilai, batas):
    gerak = np.diff(nilai)
    gerak = gerak[~np.isnan(gerak)]
    arah = np.sign(gerak[np.abs(gerak) > batas])
    if len(arah) < 2:
        return 0
    return int((np.diff(arah) != 0).sum())


def fitur_jendela(fh):
    # fh: (30, 148) fitur wajah & tangan per frame -> dict fitur 1 jendela.
    fitur = {}
    wajah_ada = fh[:, 3]
    fitur["wajah_ada_frac"] = np.mean(wajah_ada)
    if np.nansum(wajah_ada) >= 3:
        for i, nama in enumerate(["yaw", "pitch", "roll"]):
            ringkas_nilai(fitur, nama, fh[:, i])
        fitur["yaw_ganti_arah"] = jumlah_ganti_arah(fh[:, 0], 2.0)
        for j, nama in enumerate(NAMA_BLENDSHAPE_MATA):
            nilai = fh[:, 4 + 9 + j]
            fitur[f"{nama}_mean"] = np.nanmean(nilai)
            fitur[f"{nama}_max"] = np.nanmax(nilai)
    for urutan in range(2):
        awal = 56 + urutan * 46
        fitur[f"tangan{urutan}_ada_frac"] = np.mean(fh[:, awal])
        if np.nansum(fh[:, awal]) >= 3:
            ringkas_nilai(fitur, f"tangan{urutan}_ukuran", fh[:, awal + 43])
            ringkas_nilai(fitur, f"tangan{urutan}_x", fh[:, awal + 44])
            ringkas_nilai(fitur, f"tangan{urutan}_y", fh[:, awal + 45])
            # Bentuk tangan rata-rata: 21 titik relatif pergelangan (jari terbuka / menggenggam / tangan miring).
            bentuk = np.nanmean(fh[:, awal + 1:awal + 43], axis=0)
            for k in range(42):
                fitur[f"tangan{urutan}_bentuk{k:02d}"] = bentuk[k]
    # Jarak antar dua pergelangan (mis. tangan satu menyentuh jam di tangan lain).
    jarak = np.hypot(fh[:, 56 + 44] - fh[:, 102 + 44], fh[:, 56 + 45] - fh[:, 102 + 45])
    if np.sum(~np.isnan(jarak)) >= 3:
        fitur["jarak_pergelangan_mean"] = np.nanmean(jarak)
        fitur["jarak_pergelangan_min"] = np.nanmin(jarak)
    return fitur


def main():
    label = pd.read_csv(DATA / f"label_jendela_{VERSI_LABEL}.csv")
    sub = pd.read_csv(DATA / "sample_submission.csv")
    fold_arr = fold_per_subjek(label)
    y = label["label_jendela"].values
    daftar_kelas = sorted(label["kelas9"].unique())
    nomor_kelas = {nama: i for i, nama in enumerate(daftar_kelas)}
    y9 = label["kelas9"].map(nomor_kelas).values
    kolom_cheat = [nomor_kelas[n] for n in PERILAKU_CHEAT]

    # Fitur wajah & tangan per jendela (train & test).
    baris_train = []
    cache_video = {}
    for video_id, ke in zip(label["video_id"], label["jendela_ke"]):
        if video_id not in cache_video:
            cache_video[video_id] = np.load(FEAT / "facehand" / f"{video_id}.npy")
        baris_train.append(fitur_jendela(cache_video[video_id][ke * 30:(ke + 1) * 30]))
    F_train = pd.DataFrame(baris_train)
    fh_test = np.load(FEAT / "facehand" / "test.npy")
    F_test = pd.DataFrame([fitur_jendela(fh_test[i]) for i in range(len(fh_test))]).reindex(columns=F_train.columns)
    F_train.assign(id=label["id"]).to_parquet(FEAT / "facehand_v1_train.parquet")
    F_test.assign(id=sub["id"]).to_parquet(FEAT / "facehand_v1_test.parquet")

    # Gabung dengan fitur pose (urutan jendela sama).
    X_pose = pd.read_parquet(FEAT / "pose_v1_train.parquet").drop(columns=["id"])
    X_pose_test = pd.read_parquet(FEAT / "pose_v1_test.parquet").drop(columns=["id"])
    X = pd.concat([X_pose, F_train], axis=1)
    X_test = pd.concat([X_pose_test, F_test], axis=1)
    print("Jumlah fitur: pose", X_pose.shape[1], "+ wajah/tangan", F_train.shape[1], "=", X.shape[1], flush=True)

    oof = np.zeros(len(X))
    pred = np.zeros(len(X_test))
    for seed in range(3):
        for fold in range(N_FOLDS):
            latih = fold_arr != fold
            valid = fold_arr == fold
            model = lgb.LGBMClassifier(random_state=seed, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
            model.fit(X[latih], y9[latih])
            oof[valid] += model.predict_proba(X[valid])[:, kolom_cheat].sum(axis=1) / 3
            pred += model.predict_proba(X_test)[:, kolom_cheat].sum(axis=1) / (3 * N_FOLDS)

    nama = f"e016_lgb9_pose_facehand_{VERSI_LABEL}"
    lap = cv_report(y, oof, fold_arr)
    print(f"E016 pose+wajah/tangan : {lap['mean']:.4f} +- {lap['std']:.4f} | folds {lap['folds']}", flush=True)
    # Pembanding (dinilai dengan label yang sama).
    pembanding = {}
    for nama_oof in ["e011_lgb9_pose_v3", "e014_convnext", "e015_blend_convnext_e009", "e007_logreg_dino"]:
        pembanding[nama_oof] = pd.read_csv(OOF / f"{nama_oof}.csv")[nama_oof].values
        lap_p = cv_report(y, pembanding[nama_oof], fold_arr)
        print(f"  {nama_oof:28s}: {lap_p['mean']:.4f} | folds {lap_p['folds']}", flush=True)
    print("Korelasi OOF E016 vs E014 ConvNeXt:", round(np.corrcoef(oof, pembanding["e014_convnext"])[0, 1], 3))

    # Blend baru: ConvNeXt + (pose+wajah/tangan) + DINOv2, dibanding E015.
    blend = 0.5 * pembanding["e014_convnext"] + 0.25 * oof + 0.25 * pembanding["e007_logreg_dino"]
    lap_b = cv_report(y, blend, fold_arr)
    lap_15 = cv_report(y, pembanding["e015_blend_convnext_e009"], fold_arr)
    naik = int(np.sum(np.array(lap_b["folds"]) > np.array(lap_15["folds"])))
    print(f"Blend 0.5 ConvNeXt + 0.25 E016 + 0.25 DINOv2: {lap_b['mean']:.4f} | folds {lap_b['folds']} | naik {naik}/5 fold vs E015", flush=True)

    save_oof(nama, label["id"].values, oof, sub["id"].values, pred, overwrite=True)
    log_experiment(f"fitur wajah & tangan MediaPipe (crop kepala/tangan dari YOLO) + pose, LGBM 9 kelas, label {VERSI_LABEL}",
                   "model berbeda", "fitur", "LGBM 9 kelas, 3 seed", lap, "dicek",
                   f"pembanding E011 pose saja; blend baru {lap_b['mean']:.4f} vs E015 {lap_15['mean']:.4f} (naik {naik}/5 fold)")


if __name__ == "__main__":
    main()
