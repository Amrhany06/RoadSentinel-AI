"""Audit: are train / val / test images drawn from the same source videos?

Checks two things for the ResNet-18 image dataset:
  1. Source-video overlap: frames are named `<video>_<frame>.jpg`; any video
     prefix appearing in more than one split is leakage.
  2. Perceptual-hash (pHash + dHash) near-duplicates across splits, at several
     Hamming-distance thresholds.

Usage (run from the repo root):
    python audit/check_image_leakage.py                       # per-video split (data/image_split_by_video.csv)
    python audit/check_image_leakage.py --folders             # original folder split (data/accident_images/{train,val,test})

Requires: pip install imagehash
"""
from __future__ import annotations

import argparse
import collections
import os
import re

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ["train", "val", "test"]


def video_prefix(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"^(.*?)[_ ]\(?(\d+)\)?$", stem)
    return m.group(1) if m else stem


def load_records(data_dir: str, manifest: str | None) -> pd.DataFrame:
    if manifest:
        df = pd.read_csv(manifest)
        df["group"] = df["video_id"]
    else:
        rows = []
        for s in SPLITS:
            for cls in ["Accident", "Non Accident"]:
                d = os.path.join(data_dir, s, cls)
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        rows.append({"path": f"{s}/{cls}/{f}", "label": cls, "split": s})
        df = pd.DataFrame(rows)
        df["group"] = df["path"].map(video_prefix)
    return df


def hamming_matrix(hashes) -> np.ndarray:
    packed = np.array([np.packbits(h.hash.flatten()) for h in hashes])
    return np.unpackbits(np.bitwise_xor(packed[:, None, :], packed[None, :, :]), axis=2).sum(axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/accident_images")
    ap.add_argument("--manifest", default="data/image_split_by_video.csv")
    ap.add_argument("--folders", action="store_true", help="audit the original folder-based split instead")
    args = ap.parse_args()

    manifest = None if args.folders else args.manifest
    df = load_records(args.data_dir, manifest)
    print(f"Split source: {'folders' if manifest is None else manifest}")
    print(f"Total images: {len(df)}")
    for s in SPLITS:
        d = df[df["split"] == s]
        print(f"  {s:5s}: {len(d):4d} images, {d['group'].nunique():2d} videos, "
              f"{collections.Counter(d['label'])}")

    print("\n== 1. Source-video overlap between splits ==")
    groups = {s: set(df.loc[df["split"] == s, "group"]) for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = groups[a] & groups[b]
        print(f"  {a}-{b}: {len(shared)} shared videos {sorted(shared)[:10]}")
    for s in ["val", "test"]:
        n = int(df.loc[df["split"] == s, "group"].isin(groups["train"]).sum())
        print(f"  {s}: {n}/{int((df['split'] == s).sum())} images come from a video that is also in train")

    print("\n== 2. Perceptual-hash near-duplicates across splits ==")
    imgs = [Image.open(os.path.join(args.data_dir, p)).convert("RGB") for p in df["path"]]
    HP = hamming_matrix([imagehash.phash(im) for im in imgs])
    HD = hamming_matrix([imagehash.dhash(im) for im in imgs])
    split = df["split"].values
    tr, va, te = (np.where(split == s)[0] for s in SPLITS)
    for thr in [0, 4, 8, 10]:
        for name, idx in [("val", va), ("test", te)]:
            hit = sum((HP[i, tr] <= thr).any() for i in idx)
            both = sum(((HP[i, tr] <= thr) & (HD[i, tr] <= thr)).any() for i in idx)
            print(f"  pHash <= {thr:2d}: {name:4s} {hit:3d}/{len(idx)} have a near-duplicate in train (pHash AND dHash: {both})")
        print(f"  pHash <= {thr:2d}: test {sum((HP[i, va] <= thr).any() for i in te):3d}/{len(te)} have a near-duplicate in val")

    label = df["label"].values
    x = HP.copy()
    np.fill_diagonal(x, 99)
    cross = int(((x <= 4) & (label[:, None] != label[None, :])).sum() // 2)
    print(f"\n  Opposite-label near-duplicate pairs (pHash <= 4): {cross} "
          f"(frames just before/after a crash in the same video -> noisy labels near the crash moment)")


if __name__ == "__main__":
    main()
