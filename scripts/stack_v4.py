# Uji ulang stacking E023 & blend E019 dengan ConvNeXt badan LABEL V4 (hasil train_cnn.py e020_convnext_v4).
# Resep sama persis dengan 07_labels.ipynb cell 13-19; satu-satunya perubahan: ConvNeXt badan E014 (v3) -> v4.
# Semua dinilai dengan label v4, folds terkunci.
# Hasil: cetak skor + simpan OOF/pred sementara di features/stack_v4_*.npy (dicatat ke experiments.csv sesudah dilihat).
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, N_FOLDS, OOF, PRED, cv_report, fold_per_subjek

warnings.filterwarnings("ignore")

# ConvNeXt tangan yang dipakai: nama model + versi label saat dilatih (default = E017, label v3).
# Contoh: python scripts/stack_v4.py e027_convnext_tangan_v4 v4
NAMA_TANGAN = sys.argv[1] if len(sys.argv) > 1 else "e017_convnext_tangan"
VERSI_TANGAN = sys.argv[2] if len(sys.argv) > 2 else "v3"
print("ConvNeXt tangan:", NAMA_TANGAN, "| label", VERSI_TANGAN)

# Tabel jendela train (urutan sama dengan 07_labels: tiap video dipotong per 30 frame).
videos = pd.read_csv(DATA / "videos.csv")
baris_jendela = []
for _, video in videos.iterrows():
    for ke in range(video["n_frame"] // 30):
        baris_jendela.append({"id": f"{video['video_id']}_w{ke:02d}", "subjek": video["subjek"]})
train = pd.DataFrame(baris_jendela)
sub = pd.read_csv(DATA / "sample_submission.csv")
fold_arr = fold_per_subjek(train)

# Label v4, diurutkan mengikuti tabel train. Target & penilai = label v4.
label_v4 = pd.read_csv(DATA / "label_jendela_v4.csv").set_index("id").loc[train["id"]].reset_index()
yj = label_v4["label_jendela"].values
perilaku_cheat_list = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]


def ringkas(nama, oof_p):
    # Laporan di threshold 0.5 + threshold terbaik (info saja).
    lap = cv_report(yj, oof_p, fold_arr)
    daftar_t = np.arange(0.2, 0.71, 0.05)
    skor_t = []
    for t in daftar_t:
        skor_t.append(f1_score(yj, oof_p > t, average="macro"))
    t_best = daftar_t[int(np.argmax(skor_t))]
    lap["t_best"] = round(float(t_best), 2)
    lap["skor_t_best"] = round(float(max(skor_t)), 4)
    print(f"{nama}: mean {lap['mean']:.4f} +- {lap['std']:.4f} | folds {lap['folds']} | t terbaik {t_best:.2f} -> {max(skor_t):.4f}")
    return lap


def banding(nama, lap_baru, lap_lama):
    # Selisih rata-rata & berapa fold yang naik.
    naik = np.sum(np.array(lap_baru["folds"]) > np.array(lap_lama["folds"]))
    print(f"   -> {nama}: selisih {lap_baru['mean'] - lap_lama['mean']:+.4f}, naik di {naik}/5 fold")


def baca_oof(nama):
    return pd.read_csv(OOF / f"{nama}.csv").set_index("id").loc[train["id"]].iloc[:, 0].values


def baca_pred(nama):
    return pd.read_csv(PRED / f"{nama}.csv").set_index("id").loc[sub["id"]].iloc[:, 0].values


def baca_frame_cnn(nama, versi_label):
    # Prob per frame (jendela, 10 frame, 8 kelas) -> rata-rata 10 frame, diurutkan ke urutan train lewat id.
    urutan = pd.read_csv(DATA / f"label_jendela_{versi_label}.csv")
    posisi = pd.Series(np.arange(len(urutan)), index=urutan["id"]).loc[train["id"]].values
    oof = np.load(FEAT / f"{nama}_oof_frame.npy").mean(axis=1)[posisi]
    pred = np.load(FEAT / f"{nama}_pred_frame.npy").mean(axis=1)
    kelas = sorted(urutan["kelas9"].unique())
    # Cek urutan: p(curang) dari matriks harus sama dengan OOF tersimpan.
    kolom_cheat = []
    for perilaku in perilaku_cheat_list:
        kolom_cheat.append(kelas.index(perilaku))
    selisih = np.abs(oof[:, kolom_cheat].sum(axis=1) - baca_oof(nama)).max()
    print(f"Cek urutan {nama} (harus ~0): {selisih:.6f} | kelas: {kelas}")
    return oof, pred


# ---------- 1. ConvNeXt badan: v3 (E014) vs v4, sama-sama dinilai label v4 ----------
print("=== 1. ConvNeXt badan, dinilai label v4 ===")
lap_badan_v3 = ringkas("ConvNeXt badan v3 (E014)", baca_oof("e014_convnext"))
lap_badan_v4 = ringkas("ConvNeXt badan v4       ", baca_oof("e020_convnext_v4"))
banding("v4 vs v3", lap_badan_v4, lap_badan_v3)
korelasi = np.corrcoef(baca_oof("e014_convnext"), baca_oof("e020_convnext_v4"))[0, 1]
print(f"   korelasi OOF v3 vs v4: {korelasi:.3f}")

# ---------- 2. Blend resep E019: 0.5 x rata(badan, tangan) + 0.5 x E009 ----------
print("\n=== 2. Blend resep E019 (badan diganti v4) ===")
oof_e019 = baca_oof("e019_blend_cnn2_e009")
lap_e019 = ringkas("E019 lama               ", oof_e019)
oof_blend = 0.5 * (0.5 * baca_oof("e020_convnext_v4") + 0.5 * baca_oof(NAMA_TANGAN)) + 0.5 * baca_oof("e009_blend_pose9_dino")
pred_blend = 0.5 * (0.5 * baca_pred("e020_convnext_v4") + 0.5 * baca_pred(NAMA_TANGAN)) + 0.5 * baca_pred("e009_blend_pose9_dino")
lap_blend = ringkas("E019 + badan v4         ", oof_blend)
banding("vs E019", lap_blend, lap_e019)

# ---------- 3. Stacking juri logreg (resep E023), badan diganti v4 ----------
print("\n=== 3. Stacking juri logreg (badan diganti v4) ===")
X_pose = pd.read_parquet(FEAT / "pose_v1_train.parquet").drop(columns=["id"])
X_pose_test = pd.read_parquet(FEAT / "pose_v1_test.parquet").drop(columns=["id"])
E_train = np.load(FEAT / "dino_win_train.npy")
E_test = np.load(FEAT / "dino_win_test.npy")

# Pose LGBM 9 kelas label v4 (rata-rata 3 seed), prob per kelas.
nomor_kelas9 = {}
for i, nama in enumerate(sorted(label_v4["kelas9"].unique())):
    nomor_kelas9[nama] = i
y9_v4 = label_v4["kelas9"].map(nomor_kelas9).values

oof9_list = []
pred9_list = []
for seed in range(3):
    oof9 = np.zeros((len(X_pose), len(nomor_kelas9)))
    pred9 = np.zeros((len(X_pose_test), len(nomor_kelas9)))
    for fold in range(N_FOLDS):
        idx_latih = fold_arr != fold
        idx_valid = fold_arr == fold
        model = lgb.LGBMClassifier(random_state=seed, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, verbose=-1, n_jobs=8)
        model.fit(X_pose[idx_latih], y9_v4[idx_latih])
        oof9[idx_valid] = model.predict_proba(X_pose[idx_valid])
        pred9 += model.predict_proba(X_pose_test) / N_FOLDS
    oof9_list.append(oof9)
    pred9_list.append(pred9)
oof_pose9 = np.mean(oof9_list, axis=0)
pred_pose9 = np.mean(pred9_list, axis=0)

# DINOv2 logreg biner label v4 (C=0.002).
oof_dino = np.zeros(len(E_train))
pred_dino = np.zeros(len(E_test))
for fold in range(N_FOLDS):
    idx_latih = fold_arr != fold
    idx_valid = fold_arr == fold
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=3000))
    model.fit(E_train[idx_latih], yj[idx_latih])
    oof_dino[idx_valid] = model.predict_proba(E_train[idx_valid])[:, 1]
    pred_dino += model.predict_proba(E_test)[:, 1] / N_FOLDS

oof_badan, pred_badan = baca_frame_cnn("e020_convnext_v4", "v4")
oof_tangan, pred_tangan = baca_frame_cnn(NAMA_TANGAN, VERSI_TANGAN)

# Tabel juri: prob per kelas tiap model berdampingan (8+8+8+1 kolom).
S_train = np.column_stack([oof_pose9, oof_badan, oof_tangan, oof_dino])
S_test = np.column_stack([pred_pose9, pred_badan, pred_tangan, pred_dino])
print("Tabel juri:", S_train.shape, S_test.shape)

oof_juri = np.zeros(len(S_train))
pred_juri = np.zeros(len(S_test))
for fold in range(N_FOLDS):
    idx_latih = fold_arr != fold
    idx_valid = fold_arr == fold
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    model.fit(S_train[idx_latih], yj[idx_latih])
    oof_juri[idx_valid] = model.predict_proba(S_train[idx_valid])[:, 1]
    pred_juri += model.predict_proba(S_test)[:, 1] / N_FOLDS

lap_e023 = ringkas("E023 lama               ", baca_oof("e023_stack_logreg"))
lap_juri = ringkas("Juri logreg + badan v4  ", oof_juri)
banding("vs E023", lap_juri, lap_e023)
banding("vs E019", lap_juri, lap_e019)
if NAMA_TANGAN != "e017_convnext_tangan":
    # Pembanding utama kalau tangan diganti: E026 (juri dengan tangan E017).
    lap_e026 = ringkas("E026 (tangan E017)      ", baca_oof("e026_stack_logreg_v4"))
    banding("vs E026", lap_juri, lap_e026)

# Simpan sementara untuk dicatat sesudah dilihat.
pd.DataFrame({"id": train["id"], "blend": oof_blend, "juri": oof_juri}).to_csv(FEAT / f"stack_v4_oof_{NAMA_TANGAN}.csv", index=False)
pd.DataFrame({"id": sub["id"], "blend": pred_blend, "juri": pred_juri}).to_csv(FEAT / f"stack_v4_pred_{NAMA_TANGAN}.csv", index=False)
print("Tersimpan: features/stack_v4_oof_" + NAMA_TANGAN + ".csv & stack_v4_pred_" + NAMA_TANGAN + ".csv")
