# Membuat ulang submission TERBAIK E042 (LB 0.8293, CV 0.8470) dari OOF/pred yang sudah tersimpan.
# Resep: rata-rata SEDERHANA (bobot sama) 5 anggota, threshold 0.35 (dipilih dari OOF train), label v4, folds terkunci.
#   1. pose9 LGBM v4          -> features/juri_S_cache.npz (dibuat scripts/juri_varian.py)
#   2. ConvNeXt badan v4      -> features/e020_convnext_v4_{oof,pred}_frame.npy (scripts/train_cnn.py e020_convnext_v4 4 orang v4)
#   3. DINOv2 logreg v4       -> features/juri_S_cache.npz
#   4. video R(2+1)D badan    -> rata-rata 2 seed: oof|pred/e036_video_r2p1d.csv + e038_video_r2p1d_s1.csv
#   5. video R(2+1)D tangan   -> oof|pred/e040_video_tangan.csv
# Catatan: ConvNeXt tangan (E017) sengaja TIDAK dipakai (digantikan video tangan; menambah keduanya = suara tangan dobel, E041).
# Jalankan dari folder lomba:  python scripts/rata_final.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, OOF, PRED, cv_report, fold_per_subjek

THRESHOLD = 0.35
NAMA_SUB = "e042_rata5_videotangan_t035.csv"
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]

# Tabel jendela train (urutan yang sama dengan cache pose9/DINOv2 di juri_varian.py).
videos = pd.read_csv(DATA / "videos.csv")
baris_jendela = []
for _, video in videos.iterrows():
    for ke in range(video["n_frame"] // 30):
        baris_jendela.append({"id": f"{video['video_id']}_w{ke:02d}", "subjek": video["subjek"]})
train = pd.DataFrame(baris_jendela)
sub = pd.read_csv(DATA / "sample_submission.csv")
fold_arr = fold_per_subjek(train)
label_v4 = pd.read_csv(DATA / "label_jendela_v4.csv").set_index("id").loc[train["id"]].reset_index()
yj = label_v4["label_jendela"].values
kelas9 = sorted(label_v4["kelas9"].unique())
idx_cheat = []
for nama in PERILAKU_CHEAT:
    idx_cheat.append(kelas9.index(nama))


def baca_frame_cnn(nama, versi_label):
    # Prob per frame CNN -> rata-rata 10 frame -> p(curang) = jumlah 4 kelas curang.
    urutan = pd.read_csv(DATA / f"label_jendela_{versi_label}.csv")
    posisi = pd.Series(np.arange(len(urutan)), index=urutan["id"]).loc[train["id"]].values
    oof = np.load(FEAT / f"{nama}_oof_frame.npy").mean(axis=1)[posisi]
    pred = np.load(FEAT / f"{nama}_pred_frame.npy").mean(axis=1)
    return oof[:, idx_cheat].sum(axis=1), pred[:, idx_cheat].sum(axis=1)


def baca_oof_pred(nama):
    oof = pd.read_csv(OOF / f"{nama}.csv").set_index("id").loc[train["id"]].iloc[:, 0].values
    pred = pd.read_csv(PRED / f"{nama}.csv").set_index("id").loc[sub["id"]].iloc[:, 0].values
    return oof, pred


cache = np.load(FEAT / "juri_S_cache.npz")
anggota = {}
anggota["pose9"] = (cache["oof_pose9"][:, idx_cheat].sum(axis=1), cache["pred_pose9"][:, idx_cheat].sum(axis=1))
anggota["convnext_badan_v4"] = baca_frame_cnn("e020_convnext_v4", "v4")
anggota["dino"] = (cache["oof_dino"], cache["pred_dino"])
oof_s1, pred_s1 = baca_oof_pred("e036_video_r2p1d")
oof_s2, pred_s2 = baca_oof_pred("e038_video_r2p1d_s1")
anggota["video_badan_2seed"] = ((oof_s1 + oof_s2) / 2, (pred_s1 + pred_s2) / 2)
anggota["video_tangan"] = baca_oof_pred("e040_video_tangan")

# Rata-rata sederhana: tiap anggota bobot 1/5.
oof_rata = np.zeros(len(train))
pred_rata = np.zeros(len(sub))
for nama in anggota:
    oof_rata += anggota[nama][0] / len(anggota)
    pred_rata += anggota[nama][1] / len(anggota)

lap = cv_report(yj, (oof_rata > THRESHOLD).astype(float), fold_arr)
print(f"Anggota: {list(anggota)}")
print(f"CV (t {THRESHOLD}): {lap['mean']:.4f} folds {lap['folds']} | rate curang OOF {(oof_rata > THRESHOLD).mean():.3f} test {(pred_rata > THRESHOLD).mean():.3f}")

hasil = pd.DataFrame({"id": sub["id"], "label": (pred_rata > THRESHOLD).astype(int)})
path_keluar = ROOT / "subs" / NAMA_SUB
if path_keluar.exists():
    # Cek reproduksi: harus identik dengan file yang sudah di-upload ke Kaggle.
    lama = pd.read_csv(path_keluar)
    beda = int((lama["label"].values != hasil["label"].values).sum())
    print(f"Bandingkan dengan {NAMA_SUB} yang ada: {beda} baris berbeda (harus 0)")
else:
    hasil.to_csv(path_keluar, index=False)
    print("Tersimpan:", path_keluar)
