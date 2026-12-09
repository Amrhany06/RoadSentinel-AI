"""Audit: label leakage + honest evaluation for the tabular models.

1. Triage features (data/engineered_features.csv, one row per video):
   - categorical feature vs. label cross-tabs (a level that only occurs with one
     label is a red flag), single-feature ROC-AUC for numeric features
   - XGBoost evaluated with 10x repeated stratified 5-fold CV grouped by video,
     with and without each categorical feature, plus train-vs-held-out gap
2. Response-time regressor (data/nyc_ems_response.csv):
   - checks whether the CSV is identical to the synthetic seed generator output
   - held-out MAE / RMSE / R2, a predict-the-mean baseline and 5-fold CV

Usage (run from the repo root):  python audit/tabular_audit.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())

from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import KFold, StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import src.preprocessing as P  # noqa: E402
from src.models import train_xgb  # noqa: E402
from src.regression import REG_CAT_COLS, REG_NUM_COLS, build_regression_preprocessor, split_regression_data  # noqa: E402


def grouped_cv_auc(df, cat_cols, num_cols, n_repeats=10):
    old = (list(P.CAT_COLS), list(P.NUM_COLS))
    P.CAT_COLS[:], P.NUM_COLS[:] = cat_cols, num_cols
    try:
        X, y, g = df[cat_cols + num_cols], df["is_accident"].values, df["video_file"].values
        te, tr = [], []
        for rep in range(n_repeats):
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, g):
                m = train_xgb(X.iloc[a], pd.Series(y[a]))
                te.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
                tr.append(roc_auc_score(y[a], m.predict_proba(X.iloc[a])[:, 1]))
        return np.mean(te), np.std(te), np.mean(tr)
    finally:
        P.CAT_COLS[:], P.NUM_COLS[:] = old


def triage_audit():
    df = pd.read_csv("data/engineered_features.csv")
    print(f"== Triage features: {len(df)} rows / {df['video_file'].nunique()} videos, labels {df['is_accident'].value_counts().to_dict()}")
    if df["video_file"].duplicated().any():
        print("   WARNING: a video appears in more than one row")
    cats = [c for c in ["road_type", "weather", "time_of_day"] if c in df.columns]
    nums = [c for c in P.NUM_COLS if c in df.columns]
    print(f"   model features: {P.CAT_COLS + P.NUM_COLS}")
    print("   road_type column present in CSV:", "road_type" in df.columns)
    for c in cats:
        ct = pd.crosstab(df[c], df["is_accident"])
        pure = [lvl for lvl in ct.index if (ct.loc[lvl] == 0).any()]
        print(f"\n   {c} vs label:\n{ct.to_string()}\n   levels seen with only one label: {pure}")
    print()
    for c in nums:
        print(f"   single-feature ROC-AUC {c:22s} {roc_auc_score(df['is_accident'], df[c]):.3f}")

    print("\n== XGBoost, 10x repeated 5-fold CV grouped by video ==")
    configs = [("model features", list(P.CAT_COLS), nums)]
    if "road_type" in df.columns:
        configs.insert(0, ("+ road_type (leaky)", ["road_type"] + list(P.CAT_COLS), nums))
    configs.append(("numeric features only", [], nums))
    for name, cc, nn in configs:
        m, s, t = grouped_cv_auc(df, cc, nn)
        print(f"   {name:24s} held-out ROC-AUC {m:.3f} ± {s:.3f} | train ROC-AUC {t:.3f} | gap {t - m:+.3f}")


def regression_audit():
    print("\n== Response-time regressor ==")
    ems = pd.read_csv("data/nyc_ems_response.csv")
    from scripts.seed_data_generator import generate_ems_response_data
    syn = generate_ems_response_data(output_path=os.path.join(tempfile.mkdtemp(), "ems.csv"))
    same = len(syn) == len(ems) and np.allclose(syn["response_minutes"], ems["response_minutes"]) and (syn["borough"].values == ems["borough"].values).all()
    print(f"   data/nyc_ems_response.csv identical to synthetic generator output: {same}")
    Xa, Xb, ya, yb = split_regression_data(ems)
    print(f"   split: random 80/20 -> train {len(ya)}, test {len(yb)}")
    import joblib
    rf = joblib.load("models/response_time_regressor.joblib")
    for nm, X, y in [("train", Xa, ya), ("test", Xb, yb)]:
        p = rf.predict(X)
        print(f"   {nm:5s}: MAE {mean_absolute_error(y, p):.3f}  RMSE {np.sqrt(mean_squared_error(y, p)):.3f}  R2 {r2_score(y, p):.3f}")
    print(f"   baseline (predict train mean) test MAE {mean_absolute_error(yb, np.full(len(yb), ya.mean())):.3f}")
    pipe = Pipeline([("prep", build_regression_preprocessor()),
                     ("reg", RandomForestRegressor(n_estimators=250, max_depth=8, random_state=42, n_jobs=-1))])
    maes = []
    for a, b in KFold(5, shuffle=True, random_state=0).split(ems):
        pipe.fit(ems.iloc[a][REG_CAT_COLS + REG_NUM_COLS], ems.iloc[a]["response_minutes"])
        maes.append(mean_absolute_error(ems.iloc[b]["response_minutes"], pipe.predict(ems.iloc[b][REG_CAT_COLS + REG_NUM_COLS])))
    print(f"   5-fold CV MAE {np.mean(maes):.3f} ± {np.std(maes):.3f}")
    print(f"   noise floor of the generator (sd 1.2): MAE ~ {1.2 * np.sqrt(2 / np.pi):.3f}")


if __name__ == "__main__":
    triage_audit()
    regression_audit()
