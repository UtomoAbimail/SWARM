# Ide #41: model SPESIALIS pasangan sulit, ditambahkan sebagai kolom ke juri E026.
#   Spesialis A: hanya video Looking_Around (normal) & Repeated_Peeking (curang)
#   Spesialis B: hanya video Checking_Smartwatch (normal) & Using_Smartwatch (curang)
#   Target = label jendela v4 (jendela menulis di video curang tetap 0).
#   Model: LGBM biner pada fitur pose_v1 (3 seed), di dalam fold terkunci.
#   Spesialis memprediksi SEMUA jendela (juga video lain) -> 2 kolom baru untuk juri.
# Satu perubahan dari E026: juri = 4 model lama + 2 kolom spesialis. Butuh features/juri_S_cache.npz (dari juri_varian.py).
# Jalankan dari folder lomba:  python scripts/spesialis.py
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
from src.common import DATA, FEAT, N_FOLDS, cv_report, fold_per_subjek

warnings.filterwarnings("ignore")

# Tabel jendela train (urutan sama dengan stack_v4.py / juri_varian.py).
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
perilaku = label_v4["perilaku"].values

# Fitur pose per jendela. Cek urutan id sama dengan tabel train.
pose_train = pd.read_parquet(FEAT / "pose_v1_train.parquet")
X_pose = pose_train.set_index("id").loc[train["id"]].reset_index(drop=True)
X_pose_test = pd.read_parquet(FEAT / "pose_v1_test.parquet").set_index("id").loc[sub["id"]].reset_index(drop=True)


def latih_spesialis(daftar_perilaku):
    # LGBM biner hanya pada jendela dari perilaku pasangan; prediksi untuk semua jendela (OOF) & test.
    oof = np.zeros(len(X_pose))
    pred = np.zeros(len(X_pose_test))
    for seed in range(3):
        for fold in range(N_FOLDS):
            idx_latih = (fold_arr != fold) & np.isin(perilaku, daftar_perilaku)
            idx_valid = fold_arr == fold
            model = lgb.LGBMClassifier(random_state=seed, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                       n_estimators=300, learning_rate=0.03, verbose=-1, n_jobs=4)
            model.fit(X_pose[idx_latih], yj[idx_latih])
            oof[idx_valid] += model.predict_proba(X_pose[idx_valid])[:, 1] / 3
            pred += model.predict_proba(X_pose_test)[:, 1] / (3 * N_FOLDS)
    # Skor spesialis di wilayahnya sendiri (info).
    wilayah = np.isin(perilaku, daftar_perilaku)
    skor = f1_score(yj[wilayah], oof[wilayah] > 0.5, average="macro")
    print(f"Spesialis {daftar_perilaku}: F1 di wilayahnya {skor:.4f}")
    return oof, pred


oof_A, pred_A = latih_spesialis(["Looking_Around", "Repeated_Peeking"])
oof_B, pred_B = latih_spesialis(["Checking_Smartwatch", "Using_Smartwatch"])

# Kolom juri lama (resep E026).
cache = np.load(FEAT / "juri_S_cache.npz")


def baca_frame_cnn(nama, versi_label):
    urutan = pd.read_csv(DATA / f"label_jendela_{versi_label}.csv")
    posisi = pd.Series(np.arange(len(urutan)), index=urutan["id"]).loc[train["id"]].values
    return np.load(FEAT / f"{nama}_oof_frame.npy").mean(axis=1)[posisi], np.load(FEAT / f"{nama}_pred_frame.npy").mean(axis=1)


oof_badan, pred_badan = baca_frame_cnn("e020_convnext_v4", "v4")
oof_tangan, pred_tangan = baca_frame_cnn("e017_convnext_tangan", "v3")
S_lama = np.column_stack([cache["oof_pose9"], oof_badan, oof_tangan, cache["oof_dino"]])
S_lama_test = np.column_stack([cache["pred_pose9"], pred_badan, pred_tangan, cache["pred_dino"]])


def juri(S_train, S_test):
    oof = np.zeros(len(S_train))
    pred = np.zeros(len(S_test))
    for fold in range(N_FOLDS):
        idx_latih = fold_arr != fold
        idx_valid = fold_arr == fold
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        model.fit(S_train[idx_latih], yj[idx_latih])
        oof[idx_valid] = model.predict_proba(S_train[idx_valid])[:, 1]
        pred += model.predict_proba(S_test)[:, 1] / N_FOLDS
    return oof, pred


def laporan(nama, oof, pred):
    lap = cv_report(yj, oof, fold_arr)
    ts = np.round(np.arange(0.2, 0.71, 0.05), 2)
    skor = []
    for t in ts:
        skor.append(f1_score(yj, oof > t, average="macro"))
    t = float(ts[int(np.argmax(skor))])
    # Salah tuduh Looking_Around & recall Repeated_Peeking aktif (segmen terburuk).
    la = perilaku == "Looking_Around"
    rp = (perilaku == "Repeated_Peeking") & (yj == 1)
    print(f"{nama}: CV@0.5 {lap['mean']:.4f} folds {lap['folds']} | t {t:.2f} -> {max(skor):.4f} | "
          f"salah tuduh LA {(oof[la] > t).mean():.3f} | recall RP {(oof[rp] > t).mean():.3f} | "
          f"rate OOF {(oof > t).mean():.3f} test {(pred > t).mean():.3f}")
    return lap


lap_lama = laporan("E026 (acuan)      ", *juri(S_lama, S_lama_test))
oof_baru, pred_baru = juri(np.column_stack([S_lama, oof_A, oof_B]), np.column_stack([S_lama_test, pred_A, pred_B]))
lap_baru = laporan("E026 + spesialis  ", oof_baru, pred_baru)
naik = int(np.sum(np.array(lap_baru["folds"]) > np.array(lap_lama["folds"])))
print(f"selisih {lap_baru['mean'] - lap_lama['mean']:+.4f}, naik di {naik}/5 fold")
pd.DataFrame({"id": train["id"], "spesialis": oof_baru}).to_csv(FEAT / "spesialis_oof.csv", index=False)
pd.DataFrame({"id": sub["id"], "spesialis": pred_baru}).to_csv(FEAT / "spesialis_pred.csv", index=False)
