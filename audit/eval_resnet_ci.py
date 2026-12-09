"""Audit: evaluate saved ResNet-18 weights on every split, with 95% confidence intervals.

Reports accuracy / precision / recall (Accident = positive class) for train,
val and test, with Wilson and Clopper-Pearson intervals (which assume frames
are independent) and a video-level cluster bootstrap (which does not).

Usage (run from the repo root):
    python audit/eval_resnet_ci.py                 # per-video split (data/image_split_by_video.csv)
    python audit/eval_resnet_ci.py --folders       # original folder split
    python audit/eval_resnet_ci.py --weights path/to/other.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import beta
from torchvision import models, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_image_leakage import SPLITS, load_records  # noqa: E402

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
CLASSES = ["Accident", "Non Accident"]


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_pearson(k, n, a=0.05):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return (lo, hi)


def rates(p, y):
    tp = ((p == 0) & (y == 0)).sum(); fp = ((p == 0) & (y == 1)).sum()
    fn = ((p == 1) & (y == 0)).sum(); tn = ((p == 1) & (y == 1)).sum()
    return int(tp), int(fp), int(fn), int(tn)


def video_bootstrap(p, y, g, fn, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    idx_by = {v: np.where(g == v)[0] for v in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[v] for v in rng.choice(uniq, len(uniq))])
        v = fn(p[idx], y[idx])
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/accident_images")
    ap.add_argument("--manifest", default="data/image_split_by_video.csv")
    ap.add_argument("--folders", action="store_true")
    ap.add_argument("--weights", default="models/accident_resnet18.pth")
    args = ap.parse_args()

    df = load_records(args.data_dir, None if args.folders else args.manifest)
    model = models.resnet18()
    model.fc = nn.Linear(512, 2)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    acc_fn = lambda p, y: float((p == y).mean())
    prec_fn = lambda p, y: (lambda tp, fp, fn, tn: tp / (tp + fp) if tp + fp else np.nan)(*rates(p, y))
    rec_fn = lambda p, y: (lambda tp, fp, fn, tn: tp / (tp + fn) if tp + fn else np.nan)(*rates(p, y))

    for s in SPLITS:
        d = df[df["split"] == s]
        y = np.array([CLASSES.index(lbl) for lbl in d["label"]])
        preds = []
        with torch.no_grad():
            for i in range(0, len(d), 64):
                x = torch.stack([TF(Image.open(os.path.join(args.data_dir, p)).convert("RGB")) for p in d["path"].iloc[i:i + 64]])
                preds.append(model(x).argmax(1).numpy())
        p = np.concatenate(preds)
        g = d["group"].values
        tp, fp, fn, tn = rates(p, y)
        print(f"\n== {s}: {len(d)} frames / {d['group'].nunique()} videos (Accident={int((y == 0).sum())}, Non Accident={int((y == 1).sum())}) ==")
        print(f"   confusion: TP={tp} FP={fp} FN={fn} TN={tn}")
        for name, k, n, f in [("accuracy", tp + tn, len(y), acc_fn), ("precision", tp, tp + fp, prec_fn), ("recall", tp, tp + fn, rec_fn)]:
            w, cp, vb = wilson(k, n), clopper_pearson(k, n), video_bootstrap(p, y, g, f)
            print(f"   {name:9s} {k}/{n} = {k / n if n else float('nan'):.3f} | Wilson [{w[0]:.3f}, {w[1]:.3f}] | "
                  f"Clopper-Pearson [{cp[0]:.3f}, {cp[1]:.3f}] | video-bootstrap [{vb[0]:.3f}, {vb[1]:.3f}]")


if __name__ == "__main__":
    main()
