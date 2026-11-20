"""Helper bersama untuk notebook & script lomba.

Isi bagian KONFIGURASI di awal lomba (samakan dengan COMPETITION.md).
Pakai dari notebook / script:  from src.common import *
"""
import csv
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import GroupKFold, StratifiedKFold, KFold

# ===================== KONFIGURASI (isi per lomba) =====================
ID_COL = "id"
TARGET = "label"         # 0 = normal, 1 = cheat
TASK = "binary"          # "binary" | "multiclass" | "regression"
METRIC = "f1_macro"      # salah satu kunci di METRICS
THRESHOLD = 0.5          # dipakai metrik berbasis label (f1, accuracy)
N_FOLDS = 5
SEED = 42
# =======================================================================

ROOT = Path(__file__).resolve().parents[1]
DATA, FEAT, OOF, PRED, SUBS = (ROOT / d for d in ("data", "features", "oof", "pred", "subs"))
EXP_LOG = ROOT / "experiments.csv"


def _ks(y, p):
    fpr, tpr, _ = skm.roc_curve(y, p)
    return float(np.max(tpr - fpr))


# nama -> (fungsi(y, p), lebih_besar_lebih_baik)
METRICS = {
    "auc": (skm.roc_auc_score, True),
    "ks": (_ks, True),
    "logloss": (skm.log_loss, False),
    "f1": (lambda y, p: skm.f1_score(y, p > THRESHOLD), True),
    "f1_macro": (lambda y, p: skm.f1_score(y, p > THRESHOLD, average="macro"), True),
    "accuracy": (lambda y, p: skm.accuracy_score(y, p > THRESHOLD), True),
    "rmse": (lambda y, p: float(np.sqrt(skm.mean_squared_error(y, p))), False),
    "mae": (skm.mean_absolute_error, False),
}


def score(y, p, metric=None):
    return float(METRICS[metric or METRIC][0](y, p))


def higher_is_better(metric=None):
    return METRICS[metric or METRIC][1]


# ----------------------------- folds -----------------------------------
def make_folds(train, groups=None, n_splits=N_FOLDS, seed=SEED, kind=None):
    """Buat & simpan data/folds.csv (kolom ID_COL, fold). Gagal kalau sudah ada (folds dikunci)."""
    path = DATA / "folds.csv"
    if path.exists():
        raise FileExistsError(f"{path} sudah ada. Folds dikunci; hapus manual kalau memang mau diganti.")
    y = train[TARGET].values
    if groups is not None:
        splitter = GroupKFold(n_splits=n_splits).split(train, y, groups)
    elif kind == "kfold" or TASK == "regression":
        splitter = KFold(n_splits, shuffle=True, random_state=seed).split(train)
    else:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(train, y)
    fold = np.full(len(train), -1)
    for k, (_, va) in enumerate(splitter):
        fold[va] = k
    out = pd.DataFrame({ID_COL: train[ID_COL].values, "fold": fold})
    out.to_csv(path, index=False)
    return out


def load_folds(train=None):
    """Kembalikan array fold yang urutannya sama dengan `train` (kalau diberikan)."""
    f = pd.read_csv(DATA / "folds.csv")
    if train is None:
        return f
    return train[[ID_COL]].merge(f, on=ID_COL, how="left")["fold"].values


def fold_per_subjek(tabel):
    """Data Slayer: folds.csv dikunci per subjek (kolom subjek, fold). Kembalikan array fold sesuai urutan `tabel`."""
    f = pd.read_csv(DATA / "folds.csv")
    return tabel[["subjek"]].merge(f, on="subjek", how="left")["fold"].values


def cv_report(y, oof, folds, metric=None):
    """Skor per fold + rata-rata + std."""
    per = [score(y[folds == k], oof[folds == k], metric) for k in np.unique(folds)]
    return {"mean": float(np.mean(per)), "std": float(np.std(per)), "folds": [round(s, 5) for s in per],
            "overall": score(y, oof, metric)}


# --------------------------- OOF & pred --------------------------------
def save_oof(name, train_ids, oof, test_ids, pred, overwrite=False):
    """Simpan oof/<name>.csv dan pred/<name>.csv dengan format seragam (ID_COL, name)."""
    for d, ids, v in ((OOF, train_ids, oof), (PRED, test_ids, pred)):
        path = d / f"{name}.csv"
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} sudah ada. Pakai nama baru atau overwrite=True.")
        pd.DataFrame({ID_COL: ids, name: v}).to_csv(path, index=False)


def load_oofs(names, train_ids=None, test_ids=None):
    """Gabungkan beberapa OOF/pred jadi DataFrame (kolom = nama model), diurutkan sesuai ids."""
    def _load(d, ids):
        df = pd.concat([pd.read_csv(d / f"{n}.csv", index_col=ID_COL) for n in names], axis=1)
        return df if ids is None else df.loc[ids]
    return _load(OOF, train_ids), _load(PRED, test_ids)


# --------------------------- experiment log ----------------------------
def best_cv(metric=None):
    """CV terbaik dari eksperimen berstatus 'pakai' di experiments.csv (None kalau belum ada)."""
    log = pd.read_csv(EXP_LOG)
    log = log[log.keputusan.astype(str).str.startswith("pakai")]
    if log.empty:
        return None
    return log.cv_mean.max() if higher_is_better(metric) else log.cv_mean.min()


def log_experiment(ide, keluarga, tuas, model, report, keputusan="", catatan=""):
    """Tambah 1 baris ke experiments.csv. `report` = hasil cv_report. Mengembalikan exp_id."""
    log = pd.read_csv(EXP_LOG)
    # Nomor baru = nomor terbesar yang sudah ada + 1 (bukan jumlah baris, karena ada nomor yang terlewat).
    nomor_terbesar = 0
    for teks in log["exp_id"]:
        nomor_terbesar = max(nomor_terbesar, int(str(teks)[1:]))
    exp_id = f"E{nomor_terbesar + 1:03d}"
    best = best_cv()
    delta = "" if best is None else round(report["mean"] - best, 5)
    row = [exp_id, dt.datetime.now().strftime("%Y-%m-%d %H:%M"), ide, keluarga, tuas, model,
           round(report["mean"], 5), round(report["std"], 5), " ".join(map(str, report["folds"])),
           delta, keputusan, catatan]
    with open(EXP_LOG, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)
    return exp_id
