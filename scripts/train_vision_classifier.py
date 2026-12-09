"""Train PyTorch ResNet-18 on the Accident / Non Accident frame dataset, split BY SOURCE VIDEO.

The 989 images in data/accident_images/ are frames cut from ~30 traffic videos
(file names encode the video: `test10_33.jpg` = video `test10`, frame 33).
Consecutive frames are near-identical, so a random per-frame split puts
near-copies of test images into training and inflates test accuracy.

This script therefore:
1. Assigns every image to a source-video group (filename prefix, then merges
   prefixes whose frames are perceptual-hash near-duplicates of each other).
2. Splits GROUPS (not frames) into train / val / test, so no video is shared
   between splits. The assignment is written to data/image_split_by_video.csv.
3. Fine-tunes ResNet-18 (frozen backbone, trainable layer4 + new head).
4. Reports accuracy / precision / recall on the held-out test videos with
   Wilson 95% CIs (frame-level) and video-level cluster-bootstrap 95% CIs.

Usage:
    python scripts/train_vision_classifier.py              # build split (if missing), train, evaluate
    python scripts/train_vision_classifier.py --grouped-cv # also run 5-fold CV grouped by video
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["Accident", "Non Accident"]  # index 0 = Accident (same order ImageFolder used)
ACCIDENT_IDX = 0
MANIFEST_PATH = os.path.join("data", "image_split_by_video.csv")
NEAR_DUP_PHASH = 4  # Hamming distance at/below which two frames count as the same footage

TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ----------------------------------------------------------------------------
# Video grouping & split manifest
# ----------------------------------------------------------------------------
def video_prefix(filename: str) -> str:
    """`test10_33.jpg` -> `test10`; `acc1 (7).jpg` -> `acc1`; `5_23.jpg` -> `5`."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"^(.*?)[_ ]\(?(\d+)\)?$", stem)
    return m.group(1) if m else stem


def list_images(data_dir: str) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(data_dir):
        cls = os.path.basename(root)
        if cls not in CLASSES:
            continue
        for f in sorted(files):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rel = os.path.relpath(os.path.join(root, f), data_dir).replace("\\", "/")
                rows.append({"path": rel, "label": cls, "prefix": video_prefix(f)})
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


def assign_video_groups(df: pd.DataFrame, data_dir: str) -> pd.Series:
    """Union filename prefixes whose frames are perceptual-hash near-duplicates
    (same footage published under two names, e.g. test8/test9)."""
    import imagehash

    hashes = np.array([
        np.packbits(imagehash.phash(Image.open(os.path.join(data_dir, p)).convert("RGB")).hash.flatten())
        for p in df["path"]
    ])
    dist = np.unpackbits(np.bitwise_xor(hashes[:, None, :], hashes[None, :, :]), axis=2).sum(axis=2)

    parent = {p: p for p in df["prefix"].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pref = df["prefix"].values
    for i, j in zip(*np.where(dist <= NEAR_DUP_PHASH)):
        a, b = find(pref[i]), find(pref[j])
        if a != b:
            parent[max(a, b)] = min(a, b)
            print(f"[Group] merging '{max(a, b)}' into '{min(a, b)}' (near-duplicate frames)")
    return pd.Series([find(p) for p in pref], index=df.index)


def build_split_manifest(data_dir: str, out_csv: str = MANIFEST_PATH, seed: int = 42,
                         frac: float = 0.15, min_videos: int = 5, n_candidates: int = 500) -> pd.DataFrame:
    """Split source videos ~70/15/15 into train/val/test.

    Videos are added to test (then val) in a seeded random order until each holds
    ~`frac` of the frames. Among `n_candidates` seeded orders, the one whose val/test
    accident-frame ratio is closest to the overall ratio (with >= `min_videos`
    videos in each) is kept, so the split is deterministic and class-balanced.
    """
    df = list_images(data_dir)
    df["video_id"] = assign_video_groups(df, data_dir)
    stats = df.groupby("video_id")["label"].agg(n="size", acc=lambda s: int((s == "Accident").sum()))
    total, overall = int(stats["n"].sum()), stats["acc"].sum() / stats["n"].sum()
    target = frac * total

    best = None
    for k in range(n_candidates):
        order = np.random.default_rng(seed + k).permutation(stats.index.values)
        parts, i = [], 0
        for _ in range(2):  # test, then val
            chosen, n = [], 0
            while i < len(order) and n < target:
                chosen.append(order[i]); n += stats.loc[order[i], "n"]; i += 1
            parts.append(chosen)
        if any(len(p) < min_videos for p in parts):
            continue
        dev = sum(abs(stats.loc[p, "acc"].sum() / stats.loc[p, "n"].sum() - overall) for p in parts)
        size_dev = sum(abs(stats.loc[p, "n"].sum() - target) / target for p in parts)
        score = dev + 0.25 * size_dev
        if best is None or score < best[0]:
            best = (score, parts)
    test_vids, val_vids = best[1]

    df["split"] = "train"
    df.loc[df["video_id"].isin(test_vids), "split"] = "test"
    df.loc[df["video_id"].isin(val_vids), "split"] = "val"

    # Sanity: no video in more than one split
    assert df.groupby("video_id")["split"].nunique().max() == 1
    df[["path", "label", "video_id", "split"]].to_csv(out_csv, index=False)
    print(f"[Split] wrote {out_csv}")
    return df


def describe_split(df: pd.DataFrame) -> None:
    for s in ["train", "val", "test"]:
        d = df[df["split"] == s]
        print(f"  {s:5s}: {len(d):4d} frames from {d['video_id'].nunique():2d} videos "
              f"(Accident={int((d['label'] == 'Accident').sum())}, Non Accident={int((d['label'] == 'Non Accident').sum())}) "
              f"videos={sorted(d['video_id'].unique())}")


# ----------------------------------------------------------------------------
# Data / model
# ----------------------------------------------------------------------------
class FrameDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: str, tf):
        self.paths = [os.path.join(data_dir, p) for p in df["path"]]
        self.labels = [CLASSES.index(lbl) for lbl in df["label"]]
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def build_model() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu().numpy())
            labels.append(np.asarray(y))
    return np.concatenate(preds), np.concatenate(labels)


def fit(train_df, val_df, data_dir, epochs, batch_size, lr, device, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model().to(device)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    tl = DataLoader(FrameDataset(train_df, data_dir, TRAIN_TF), batch_size=batch_size, shuffle=True, num_workers=0)
    vl = DataLoader(FrameDataset(val_df, data_dir, EVAL_TF), batch_size=batch_size, num_workers=0) if val_df is not None and len(val_df) else None
    for epoch in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        msg = f"Epoch [{epoch}/{epochs}] - Loss: {tot / n:.4f}"
        if vl is not None:
            p, t = predict(model, vl, device)
            msg += f" - Val Acc (held-out videos): {(p == t).mean():.2%}"
        print(msg)
    return model


# ----------------------------------------------------------------------------
# Metrics with uncertainty
# ----------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def counts(pred, true):
    tp = int(((pred == ACCIDENT_IDX) & (true == ACCIDENT_IDX)).sum())
    fp = int(((pred == ACCIDENT_IDX) & (true != ACCIDENT_IDX)).sum())
    fn = int(((pred != ACCIDENT_IDX) & (true == ACCIDENT_IDX)).sum())
    tn = int(((pred != ACCIDENT_IDX) & (true != ACCIDENT_IDX)).sum())
    return tp, fp, fn, tn


def metric_values(pred, true):
    tp, fp, fn, tn = counts(pred, true)
    return {
        "accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }


def summarize(pred, true, videos, n_boot: int = 5000, seed: int = 0) -> dict:
    """Point estimates + Wilson CIs (treat frames as independent: too narrow)
    + cluster-bootstrap CIs resampling whole videos (honest for correlated frames)."""
    tp, fp, fn, tn = counts(pred, true)
    out = {
        "n_frames": int(len(true)),
        "n_videos": int(len(set(videos))),
        "n_accident_frames": int((true == ACCIDENT_IDX).sum()),
        "n_non_accident_frames": int((true != ACCIDENT_IDX).sum()),
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
    }
    pt = metric_values(pred, true)
    wil = {
        "accuracy": wilson(tp + tn, tp + fp + fn + tn),
        "precision": wilson(tp, tp + fp),
        "recall": wilson(tp, tp + fn),
    }
    rng = np.random.default_rng(seed)
    vids = np.asarray(videos)
    uniq = np.unique(vids)
    idx_by_vid = {v: np.where(vids == v)[0] for v in uniq}
    boots = {k: [] for k in pt}
    for _ in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_vid[v] for v in sample])
        mv = metric_values(pred[idx], true[idx])
        for k, v in mv.items():
            if not np.isnan(v):
                boots[k].append(v)
    for k in pt:
        out[k] = {
            "value": pt[k],
            "wilson_95ci_frames": wil[k],
            "video_bootstrap_95ci": [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))] if boots[k] else [float("nan")] * 2,
        }
    return out


def print_summary(title: str, s: dict) -> None:
    print(f"\n--- {title}: {s['n_frames']} frames from {s['n_videos']} videos "
          f"(Accident={s['n_accident_frames']}, Non Accident={s['n_non_accident_frames']}) ---")
    print(f"Confusion: {s['confusion']}")
    for k in ["accuracy", "precision", "recall"]:
        v = s[k]
        print(f"{k.capitalize():9s}: {v['value']:.3f}  | Wilson 95% CI (frames) [{v['wilson_95ci_frames'][0]:.3f}, {v['wilson_95ci_frames'][1]:.3f}]"
              f"  | video-bootstrap 95% CI [{v['video_bootstrap_95ci'][0]:.3f}, {v['video_bootstrap_95ci'][1]:.3f}]")


# ----------------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------------
def train_accident_classifier(
    data_dir: str = "data/accident_images",
    models_dir: str = "models",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-4,
    rebuild_split: bool = False,
    grouped_cv: bool = False,
):
    print("=" * 60)
    print("  TRAINING RESNET-18 ACCIDENT DETECTOR (SPLIT BY SOURCE VIDEO)  ")
    print("=" * 60)
    if not os.path.isdir(data_dir):
        print(f"Error: dataset directory not found at {data_dir}")
        return None

    if rebuild_split or not os.path.exists(MANIFEST_PATH):
        df = build_split_manifest(data_dir)
    else:
        df = pd.read_csv(MANIFEST_PATH)
        print(f"[Split] using existing {MANIFEST_PATH}")
    describe_split(df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    metrics_dir = os.path.join(models_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    t0 = time.time()
    tr, va, te = (df[df["split"] == s] for s in ["train", "val", "test"])
    model = fit(tr, va, data_dir, epochs, batch_size, lr, device)
    print(f"[Done] trained in {time.time() - t0:.0f}s")

    results = {"split": "by source video (no video shared between train/val/test)",
               "epochs": epochs, "manifest": MANIFEST_PATH}
    for name, part in [("train", tr), ("val", va), ("test", te)]:
        loader = DataLoader(FrameDataset(part, data_dir, EVAL_TF), batch_size=64, num_workers=0)
        p, t = predict(model, loader, device)
        results[name] = summarize(p, t, part["video_id"].values)
        if name == "test":
            test_pred, test_true = p, t
        print_summary(f"{name.upper()} (held-out videos)" if name != "train" else "TRAIN", results[name])

    weights_path = os.path.join(models_dir, "accident_resnet18.pth")
    torch.save(model.state_dict(), weights_path)
    print(f"\n[Saved] weights -> {weights_path}")

    cm = confusion_matrix(test_true, test_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", values_format="d")
    acc = results["test"]["accuracy"]
    ax.set_title(f"ResNet-18 — held-out test videos ({results['test']['n_videos']} videos)\n"
                 f"Accuracy {acc['value']:.1%} (video-bootstrap 95% CI {acc['video_bootstrap_95ci'][0]:.0%}–{acc['video_bootstrap_95ci'][1]:.0%})")
    plt.tight_layout()
    plt.savefig(os.path.join(metrics_dir, "resnet18_confusion_matrix.png"), dpi=200)
    plt.close()

    if grouped_cv:
        results["grouped_cv_5fold"] = run_grouped_cv(df, data_dir, epochs, batch_size, lr, device)

    with open(os.path.join(metrics_dir, "resnet18_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] metrics -> {os.path.join(metrics_dir, 'resnet18_metrics.json')}")
    return results


def run_grouped_cv(df, data_dir, epochs, batch_size, lr, device, n_splits=5, seed=42) -> dict:
    """5-fold CV where each fold holds out whole videos; pools out-of-fold predictions
    so every frame is scored by a model that never saw its video."""
    print(f"\n=== {n_splits}-fold cross-validation grouped by source video ===")
    y = (df["label"] == "Accident").astype(int).values
    oof = np.full(len(df), -1)
    fold_acc = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(df, y, df["video_id"])):
        m = fit(df.iloc[a], None, data_dir, epochs, batch_size, lr, device, seed=seed + k)
        p, t = predict(m, DataLoader(FrameDataset(df.iloc[b], data_dir, EVAL_TF), batch_size=64), device)
        oof[b] = p
        fold_acc.append(float((p == t).mean()))
        print(f"Fold {k + 1}: {len(b)} frames / {df.iloc[b]['video_id'].nunique()} videos -> acc {fold_acc[-1]:.3f}")
    true = np.array([CLASSES.index(lbl) for lbl in df["label"]])
    s = summarize(oof, true, df["video_id"].values)
    s["fold_accuracy"] = fold_acc
    print_summary("POOLED OUT-OF-FOLD (all videos held out once)", s)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rebuild-split", action="store_true")
    ap.add_argument("--grouped-cv", action="store_true")
    args = ap.parse_args()
    train_accident_classifier(epochs=args.epochs, rebuild_split=args.rebuild_split, grouped_cv=args.grouped_cv)
