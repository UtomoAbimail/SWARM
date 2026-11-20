"""Template training LightGBM untuk dijalankan di background.

Konvensi fitur: features/<nama>.parquet berisi ID_COL + kolom fitur untuk train DAN test.
features/base.parquet wajib punya ID_COL, TARGET (NaN untuk test), is_test (0/1).

Contoh (dari folder lomba):
  ..\\..\\.venv\\Scripts\\python.exe scripts\\train_lgb.py --name lgb_base --feats base --seeds 42,7,2024
  ..\\..\\.venv\\Scripts\\python.exe scripts\\train_lgb.py --name lgb_v2 --feats base harga --log "fitur harga" --keluarga relatif

Hasil: oof/<name>.csv, pred/<name>.csv, dan (kalau --log diisi) 1 baris di experiments.csv.
Untuk binary & regression. Salin & ubah file ini untuk model lain (xgb, catboost, nn).
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (FEAT, ID_COL, TARGET, TASK, cv_report, load_folds, log_experiment,  # noqa: E402
                        save_oof)

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--feats", nargs="+", default=["base"])
ap.add_argument("--seeds", default="42")
ap.add_argument("--lr", type=float, default=0.03)
ap.add_argument("--n_jobs", type=int, default=-1)
ap.add_argument("--log", default="", help="deskripsi ide; kosong = tidak dicatat ke experiments.csv")
ap.add_argument("--keluarga", default="")
ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

df = pd.read_parquet(FEAT / f"{args.feats[0]}.parquet")
for f in args.feats[1:]:
    df = df.merge(pd.read_parquet(FEAT / f"{f}.parquet"), on=ID_COL, how="left")
tr = df[df.is_test == 0].reset_index(drop=True)
te = df[df.is_test == 1].reset_index(drop=True)
FEATS = [c for c in df.columns if c not in (ID_COL, TARGET, "is_test")]
for c in FEATS:
    if not pd.api.types.is_numeric_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype):
        cats = pd.Categorical(df[c]).categories
        tr[c], te[c] = pd.Categorical(tr[c], cats), pd.Categorical(te[c], cats)
y = tr[TARGET].values
folds = load_folds(tr)
assert not np.isnan(folds.astype(float)).any(), "ada baris train tanpa fold di data/folds.csv"

params = dict(objective="binary" if TASK == "binary" else "regression", learning_rate=args.lr,
              num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.7, reg_lambda=1.0, n_estimators=10000, n_jobs=args.n_jobs, verbose=-1)
seeds = [int(s) for s in args.seeds.split(",")]
oof, pred = np.zeros(len(tr)), np.zeros(len(te))
t0 = time.time()
for s in seeds:
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        m = lgb.LGBMRegressor(**params, random_state=s) if TASK != "binary" else lgb.LGBMClassifier(**params, random_state=s)
        m.fit(tr.loc[a, FEATS], y[a], eval_set=[(tr.loc[b, FEATS], y[b])],
              callbacks=[lgb.early_stopping(200, verbose=False)])
        pr = (lambda X: m.predict_proba(X)[:, 1]) if TASK == "binary" else m.predict
        oof[b] += pr(tr.loc[b, FEATS]) / len(seeds)
        pred += pr(te[FEATS]) / (len(seeds) * len(np.unique(folds)))
        print(f"seed {s} fold {k}: iter {m.best_iteration_}  ({time.time() - t0:.0f}s)", flush=True)

rep = cv_report(y, oof, folds)
print(f"CV {rep['mean']:.5f} +- {rep['std']:.5f}  per fold {rep['folds']}  ({len(FEATS)} fitur)")
save_oof(args.name, tr[ID_COL].values, oof, te[ID_COL].values, pred, overwrite=args.overwrite)
if args.log:
    eid = log_experiment(args.log, args.keluarga, "fitur" if len(args.feats) > 1 else "model",
                         f"lgb {args.name} seeds={args.seeds}", rep, catatan=f"feats={'+'.join(args.feats)}")
    print("dicatat sebagai", eid, "(isi kolom keputusan setelah dinilai)")
