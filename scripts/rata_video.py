# Rata-rata SEDERHANA (resep E031, LB terbaik 0.7736) + model video E036 sebagai anggota ke-5.
# Alasan rata-rata, bukan juri: juri/stacking terbukti overfit ke label kita (LB 0.745-0.751 vs rata-rata 0.774).
# Anggota (p(curang) per jendela):
#   1. pose9 LGBM v4      2. ConvNeXt badan v4     3. ConvNeXt tangan E017     4. DINOv2 v4     5. video R(2+1)D E036
# Threshold dipilih dari OOF train (bukan dari test). Dinilai label v4, folds terkunci.
# Jalankan dari folder lomba:  python scripts/rata_video.py [nama_video]
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, OOF, PRED, cv_report, fold_per_subjek

# Satu nama, atau beberapa nama dipisah koma (beberapa seed model video -> dirata-rata dulu jadi SATU anggota).
# Contoh: python scripts/rata_video.py e036_video_r2p1d,e038_video_r2p1d_s1
NAMA_VIDEO = sys.argv[1] if len(sys.argv) > 1 else "e036_video_r2p1d"
DAFTAR_VIDEO = NAMA_VIDEO.split(",")
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]

# Tabel jendela train (urutan sama dengan juri_varian.py, karena cache pose9/DINOv2 memakai urutan ini).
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
    # File oof/pred format seragam (id, p) -> diurutkan sesuai tabel train & sample_submission.
    oof = pd.read_csv(OOF / f"{nama}.csv").set_index("id").loc[train["id"]].iloc[:, 0].values
    pred = pd.read_csv(PRED / f"{nama}.csv").set_index("id").loc[sub["id"]].iloc[:, 0].values
    return oof, pred


cache = np.load(FEAT / "juri_S_cache.npz")
anggota = {}
anggota["pose9"] = (cache["oof_pose9"][:, idx_cheat].sum(axis=1), cache["pred_pose9"][:, idx_cheat].sum(axis=1))
anggota["badan_v4"] = baca_frame_cnn("e020_convnext_v4", "v4")
anggota["tangan"] = baca_frame_cnn("e017_convnext_tangan", "v3")
anggota["dino"] = (cache["oof_dino"], cache["pred_dino"])
# Model video: rata-rata semua seed yang diberikan (tetap dihitung sebagai 1 anggota dari 5).
oof_video = np.zeros(len(train))
pred_video = np.zeros(len(sub))
for nama in DAFTAR_VIDEO:
    oof_satu, pred_satu = baca_oof_pred(nama)
    oof_video += oof_satu / len(DAFTAR_VIDEO)
    pred_video += pred_satu / len(DAFTAR_VIDEO)
anggota["video"] = (oof_video, pred_video)
print("Model video:", DAFTAR_VIDEO)


def nilai(nama, oof, pred):
    # CV di threshold terbaik dari OOF + rate tebakan curang di OOF & test.
    daftar_t = np.round(np.arange(0.2, 0.71, 0.05), 2)
    skor_t = []
    for t in daftar_t:
        skor_t.append(f1_score(yj, oof > t, average="macro"))
    t = float(daftar_t[int(np.argmax(skor_t))])
    lap = cv_report(yj, (oof > t).astype(float), fold_arr)
    print(f"{nama:28s} t {t:.2f} -> CV {lap['mean']:.4f} folds {lap['folds']} | rate OOF {(oof > t).mean():.3f} test {(pred > t).mean():.3f}")
    return t, lap


print("=== Model sendiri-sendiri ===")
for nama in anggota:
    nilai(nama, anggota[nama][0], anggota[nama][1])

print("\n=== Rata-rata ===")
empat = ["pose9", "badan_v4", "tangan", "dino"]
oof_4 = np.zeros(len(yj))
pred_4 = np.zeros(len(sub))
for nama in empat:
    oof_4 += anggota[nama][0] / 4
    pred_4 += anggota[nama][1] / 4
t_4, lap_4 = nilai("E031 rata-rata 4 (acuan)", oof_4, pred_4)

oof_5 = oof_4 * 4 / 5 + anggota["video"][0] / 5
pred_5 = pred_4 * 4 / 5 + anggota["video"][1] / 5
t_5, lap_5 = nilai("rata-rata 5 (+ video)", oof_5, pred_5)
naik = int(np.sum(np.array(lap_5["folds"]) > np.array(lap_4["folds"])))
print(f"   -> selisih {lap_5['mean'] - lap_4['mean']:+.4f}, naik di {naik}/5 fold")
korelasi = np.corrcoef(anggota["video"][0], oof_4)[0, 1]
print(f"   korelasi OOF video vs rata-rata 4: {korelasi:.3f}")

# Simpan file submit rata-rata 5 + OOF/pred untuk dicatat.
awalan = "e037_rata5_video"
if len(DAFTAR_VIDEO) > 1:
    awalan = f"e039_rata5_video{len(DAFTAR_VIDEO)}seed"
nama_sub = f"{awalan}_t{int(round(t_5 * 100)):03d}.csv"
pd.DataFrame({"id": sub["id"], "label": (pred_5 > t_5).astype(int)}).to_csv(ROOT / "subs" / nama_sub, index=False)
pd.DataFrame({"id": train["id"], "rata5": oof_5}).to_csv(FEAT / "rata5_oof.csv", index=False)
pd.DataFrame({"id": sub["id"], "rata5": pred_5}).to_csv(FEAT / "rata5_pred.csv", index=False)
print("Submit:", "subs/" + nama_sub)

# ---------- Anggota TAMBAHAN (opsional, argumen ke-2, dipisah koma) -> rata-rata 6, 7, ... ----------
# Contoh: python scripts/rata_video.py e036_video_r2p1d,e038_video_r2p1d_s1 e040_video_tangan
if len(sys.argv) > 2:
    oof_n = oof_5 * 5
    pred_n = pred_5 * 5
    jumlah = 5
    for nama in sys.argv[2].split(","):
        oof_tambah, pred_tambah = baca_oof_pred(nama)
        nilai(nama + " (sendiri)", oof_tambah, pred_tambah)
        korelasi = np.corrcoef(oof_tambah, oof_5)[0, 1]
        print(f"   korelasi OOF {nama} vs rata-rata 5: {korelasi:.3f}")
        oof_n += oof_tambah
        pred_n += pred_tambah
        jumlah += 1
    oof_n = oof_n / jumlah
    pred_n = pred_n / jumlah
    t_n, lap_n = nilai(f"rata-rata {jumlah}", oof_n, pred_n)
    naik = int(np.sum(np.array(lap_n["folds"]) > np.array(lap_5["folds"])))
    print(f"   -> vs rata-rata 5: selisih {lap_n['mean'] - lap_5['mean']:+.4f}, naik di {naik}/5 fold")
    nama_sub_n = f"e041_rata{jumlah}_t{int(round(t_n * 100)):03d}.csv"
    pd.DataFrame({"id": sub["id"], "label": (pred_n > t_n).astype(int)}).to_csv(ROOT / "subs" / nama_sub_n, index=False)
    pd.DataFrame({"id": train["id"], "rata": oof_n}).to_csv(FEAT / f"rata{jumlah}_oof.csv", index=False)
    pd.DataFrame({"id": sub["id"], "rata": pred_n}).to_csv(FEAT / f"rata{jumlah}_pred.csv", index=False)
    print("Submit:", "subs/" + nama_sub_n)
