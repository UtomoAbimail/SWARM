# Varian juri stacking (tingkat 2) untuk ide #38, #39, #40 (APPROACHES.md, ideasi 2026-11-18 malam).
# Acuan: E026 = juri logreg C=0.1 di atas prob pose9 v4 + ConvNeXt badan v4 + ConvNeXt tangan E017 + DINOv2 v4.
# Tiap varian = SATU perubahan dari E026. Semua dinilai label v4, folds terkunci.
# Selain CV, dicetak "rate": berapa % jendela ditebak curang di OOF train vs di test.
#   Kalau rate test jauh di atas rate OOF -> model bergeser di orang baru (tanda rapuh, lihat F4).
#   (Ini hanya membaca prediksi test, tidak fit apa pun ke test -> bukan transductive.)
# Jalankan dari folder lomba:  python scripts/juri_varian.py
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

# ---------- 0. Tabel jendela train (urutan sama dengan stack_v4.py) ----------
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
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]


def baca_oof(nama):
    return pd.read_csv(OOF / f"{nama}.csv").set_index("id").loc[train["id"]].iloc[:, 0].values


def baca_frame_cnn(nama, versi_label):
    # Prob per frame (jendela, 10 frame, kelas) -> rata-rata 10 frame, diurutkan ke urutan train lewat id.
    urutan = pd.read_csv(DATA / f"label_jendela_{versi_label}.csv")
    posisi = pd.Series(np.arange(len(urutan)), index=urutan["id"]).loc[train["id"]].values
    oof = np.load(FEAT / f"{nama}_oof_frame.npy").mean(axis=1)[posisi]
    pred = np.load(FEAT / f"{nama}_pred_frame.npy").mean(axis=1)
    return oof, pred


# ---------- 1. Prob tingkat 1 (di-cache supaya varian berikutnya cepat) ----------
path_cache = FEAT / "juri_S_cache.npz"
if path_cache.exists():
    cache = np.load(path_cache)
    oof_pose9 = cache["oof_pose9"]
    pred_pose9 = cache["pred_pose9"]
    oof_dino = cache["oof_dino"]
    pred_dino = cache["pred_dino"]
    print("Prob pose9 & DINOv2 dibaca dari cache")
else:
    # Pose LGBM 9 kelas label v4, 3 seed (resep stack_v4.py).
    X_pose = pd.read_parquet(FEAT / "pose_v1_train.parquet").drop(columns=["id"])
    X_pose_test = pd.read_parquet(FEAT / "pose_v1_test.parquet").drop(columns=["id"])
    nomor_kelas9 = {}
    for i, nama in enumerate(sorted(label_v4["kelas9"].unique())):
        nomor_kelas9[nama] = i
    y9 = label_v4["kelas9"].map(nomor_kelas9).values
    oof9_list = []
    pred9_list = []
    for seed in range(3):
        oof9 = np.zeros((len(X_pose), len(nomor_kelas9)))
        pred9 = np.zeros((len(X_pose_test), len(nomor_kelas9)))
        for fold in range(N_FOLDS):
            idx_latih = fold_arr != fold
            idx_valid = fold_arr == fold
            model = lgb.LGBMClassifier(random_state=seed, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, verbose=-1, n_jobs=4)
            model.fit(X_pose[idx_latih], y9[idx_latih])
            oof9[idx_valid] = model.predict_proba(X_pose[idx_valid])
            pred9 += model.predict_proba(X_pose_test) / N_FOLDS
        oof9_list.append(oof9)
        pred9_list.append(pred9)
    oof_pose9 = np.mean(oof9_list, axis=0)
    pred_pose9 = np.mean(pred9_list, axis=0)
    # DINOv2 logreg biner label v4.
    E_train = np.load(FEAT / "dino_win_train.npy")
    E_test = np.load(FEAT / "dino_win_test.npy")
    oof_dino = np.zeros(len(E_train))
    pred_dino = np.zeros(len(E_test))
    for fold in range(N_FOLDS):
        idx_latih = fold_arr != fold
        idx_valid = fold_arr == fold
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=3000))
        model.fit(E_train[idx_latih], yj[idx_latih])
        oof_dino[idx_valid] = model.predict_proba(E_train[idx_valid])[:, 1]
        pred_dino += model.predict_proba(E_test)[:, 1] / N_FOLDS
    np.savez(path_cache, oof_pose9=oof_pose9, pred_pose9=pred_pose9, oof_dino=oof_dino, pred_dino=pred_dino)

oof_badan, pred_badan = baca_frame_cnn("e020_convnext_v4", "v4")
oof_tangan, pred_tangan = baca_frame_cnn("e017_convnext_tangan", "v3")

# Blok kolom tiap model (supaya mudah membuang satu model).
BLOK_TRAIN = {"pose9": oof_pose9, "badan": oof_badan, "tangan": oof_tangan, "dino": oof_dino.reshape(-1, 1)}
BLOK_TEST = {"pose9": pred_pose9, "badan": pred_badan, "tangan": pred_tangan, "dino": pred_dino.reshape(-1, 1)}


def susun(daftar_model):
    kiri = []
    kanan = []
    for nama in daftar_model:
        kiri.append(BLOK_TRAIN[nama])
        kanan.append(BLOK_TEST[nama])
    return np.column_stack(kiri), np.column_stack(kanan)


def juri(daftar_model, C, target):
    # Latih juri logreg per fold. target = label yang dipakai MELATIH (penilaian tetap label v4).
    S_train, S_test = susun(daftar_model)
    oof = np.zeros(len(S_train))
    pred = np.zeros(len(S_test))
    for fold in range(N_FOLDS):
        idx_latih = fold_arr != fold
        idx_valid = fold_arr == fold
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        model.fit(S_train[idx_latih], target[idx_latih])
        oof[idx_valid] = model.predict_proba(S_train[idx_valid])[:, 1]
        pred += model.predict_proba(S_test)[:, 1] / N_FOLDS
    return oof, pred


# ---------- 2. Label ketat (#38): jendela curang di TEPI segmen (tetangganya netral) dijadikan 0 ----------
# Dihitung per video: jendela ke-k = 1 tetap 1 hanya kalau jendela k-1 DAN k+1 juga 1.
y_ketat = yj.copy()
id_video = label_v4["video_id"].values
for i in range(len(yj)):
    if yj[i] == 1:
        kiri_ok = i > 0 and id_video[i - 1] == id_video[i] and yj[i - 1] == 1
        kanan_ok = i < len(yj) - 1 and id_video[i + 1] == id_video[i] and yj[i + 1] == 1
        if not (kiri_ok and kanan_ok):
            y_ketat[i] = 0
print(f"Rate label v4 {yj.mean():.3f} | label ketat {y_ketat.mean():.3f}")


# ---------- 3. Varian ----------
SEMUA = ["pose9", "badan", "tangan", "dino"]
hasil = []


def laporkan(kode, keterangan, oof, pred, t_tetap=None):
    lap = cv_report(yj, oof, fold_arr)
    daftar_t = np.round(np.arange(0.2, 0.71, 0.05), 2)
    skor_t = []
    for t in daftar_t:
        skor_t.append(f1_score(yj, oof > t, average="macro"))
    t_best = float(daftar_t[int(np.argmax(skor_t))])
    if t_tetap is not None:
        t_best = t_tetap
    skor_best = f1_score(yj, oof > t_best, average="macro")
    rate_oof = float((oof > t_best).mean())
    rate_test = float((pred > t_best).mean())
    hasil.append({"kode": kode, "keterangan": keterangan, "cv_t05": round(lap["mean"], 4), "folds_t05": lap["folds"],
                  "t": t_best, "cv_t": round(skor_best, 4), "rate_oof": round(rate_oof, 3), "rate_test": round(rate_test, 3),
                  "geser": round(rate_test - rate_oof, 3)})
    print(f"{kode:5s} {keterangan:42s} CV@0.5 {lap['mean']:.4f} | t {t_best:.2f} -> {skor_best:.4f} | "
          f"rate OOF {rate_oof:.3f} test {rate_test:.3f} (geser {rate_test - rate_oof:+.3f})")
    return oof, pred


simpan = {}
simpan["V0"] = laporkan("V0", "E026 ulang (acuan)", *juri(SEMUA, 0.1, yj))
simpan["V1"] = laporkan("V1", "#40 C=0.01 (regularisasi lebih kuat)", *juri(SEMUA, 0.01, yj))
simpan["V2"] = laporkan("V2", "#40 tanpa DINOv2", *juri(["pose9", "badan", "tangan"], 0.1, yj))
simpan["V3"] = laporkan("V3", "#40 tanpa pose9", *juri(["badan", "tangan", "dino"], 0.1, yj))
simpan["V4"] = laporkan("V4", "#40 tanpa ConvNeXt tangan", *juri(["pose9", "badan", "dino"], 0.1, yj))

# #40 rata-rata tetap: p(curang) tiap model dirata-rata tanpa bobot yang dipelajari.
kelas9 = sorted(label_v4["kelas9"].unique())
idx_cheat9 = []
for nama in PERILAKU_CHEAT:
    idx_cheat9.append(kelas9.index(nama))
oof_rata = (oof_pose9[:, idx_cheat9].sum(1) + oof_badan[:, idx_cheat9].sum(1) + oof_tangan[:, idx_cheat9].sum(1) + oof_dino) / 4
pred_rata = (pred_pose9[:, idx_cheat9].sum(1) + pred_badan[:, idx_cheat9].sum(1) + pred_tangan[:, idx_cheat9].sum(1) + pred_dino) / 4
cek = np.abs(oof_badan[:, idx_cheat9].sum(1) - baca_oof("e020_convnext_v4")).max()
print(f"(cek urutan kelas ConvNeXt, harus ~0: {cek:.6f})")
simpan["V5"] = laporkan("V5", "#40 rata-rata tetap 4 model", oof_rata, pred_rata)

# #39 prior lebih rendah: juri dilatih dengan bobot kelas curang 0.7 (model lebih ragu menuduh).
S_train, S_test = susun(SEMUA)
oof_w = np.zeros(len(S_train))
pred_w = np.zeros(len(S_test))
for fold in range(N_FOLDS):
    idx_latih = fold_arr != fold
    idx_valid = fold_arr == fold
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight={0: 1.0, 1: 0.7}))
    model.fit(S_train[idx_latih], yj[idx_latih])
    oof_w[idx_valid] = model.predict_proba(S_train[idx_valid])[:, 1]
    pred_w += model.predict_proba(S_test)[:, 1] / N_FOLDS
simpan["V6"] = laporkan("V6", "#39 bobot kelas curang 0.7", oof_w, pred_w)

# #38 juri dilatih label KETAT (dinilai tetap label v4 -> CV tidak adil, lihat rate test).
simpan["V7"] = laporkan("V7", "#38 juri dilatih label ketat", *juri(SEMUA, 0.1, y_ketat))
print("     (V7: skor CV dinilai label v4 sehingga pasti turun; yang penting rate test & LB)")

tabel = pd.DataFrame(hasil)
tabel.to_csv(FEAT / "juri_varian_hasil.csv", index=False)
oof_simpan = pd.DataFrame({"id": train["id"]})
pred_simpan = pd.DataFrame({"id": sub["id"]})
for kode in simpan:
    oof_simpan[kode] = simpan[kode][0]
    pred_simpan[kode] = simpan[kode][1]
oof_simpan.to_csv(FEAT / "juri_varian_oof.csv", index=False)
pred_simpan.to_csv(FEAT / "juri_varian_pred.csv", index=False)
print("Tersimpan: features/juri_varian_hasil.csv, juri_varian_oof.csv, juri_varian_pred.csv")
