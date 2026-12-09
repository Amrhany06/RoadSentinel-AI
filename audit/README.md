# Evaluation audit (overfitting & data leakage)

Scripts to reproduce the leakage / overfitting checks behind the numbers in the main README.
Run everything from the repository root.

```bash
pip install -r requirements.txt imagehash

python audit/check_image_leakage.py            # per-video split  -> expect 0 shared videos
python audit/check_image_leakage.py --folders  # original folder split -> shows the leak
python audit/eval_resnet_ci.py                 # saved ResNet weights on the per-video split, with 95% CIs
python audit/tabular_audit.py                  # triage label-leak checks + grouped CV, response-time model checks
```

## What the audit found (Dec 2026) and what was changed

| Problem | Evidence | Fix |
|---|---|---|
| **ResNet image split leaked frames.** The 989 images are frames from ~30 videos (`test10_33.jpg` = video `test10`, frame 33), split per frame. | Every val/test image came from a video also in train; 88/100 test images had a train near-duplicate (pHash ≤ 8), 37/100 had an identical hash. | Images are now split **by source video** (`data/image_split_by_video.csv`, written by `scripts/train_vision_classifier.py`). Prefixes whose frames are near-duplicates (`test8`/`test9`, `test15`/`test16`) are merged into one video first. |
| **`road_type` leaked the label.** `extract_features_from_videos.py` set `road_type = "highway" if is_accident and idx % 2 == 0 else "urban"`. | All 34 "highway" rows were accidents. Video-grouped CV ROC-AUC dropped from 0.87 to 0.77 without it. | Feature removed from the extractor, `src/preprocessing.py`, `src/features.py`, the dashboard and the feature CSVs. No real road-type source exists. |
| **Tiny single test splits.** XGBoost was scored on 28 videos; ResNet on 100 correlated frames. | Bootstrap 95% CI for the old 0.872 AUC: 0.71–0.98. | XGBoost: 10× repeated stratified 5-fold CV grouped by video. ResNet: held-out test videos + 5-fold CV grouped by video, with CIs that resample whole videos. |
| **Response-time data is synthetic.** `data/nyc_ems_response.csv` is byte-for-byte the output of `scripts/seed_data_generator.py`. | `tabular_audit.py` regenerates it and compares. | Labelled as synthetic in code, README, dashboard and docs. (`data/us_accidents_sample.csv`, used for the hotspot map, is synthetic too.) |
| **Docs said 5 epochs; code trains 3.** | `scripts/train_vision_classifier.py` default `epochs=3`. | Docs corrected. |

Not changed: `scripts/extract_features_from_images.py` is a deprecated script whose kinematic
features are sampled from label-dependent ranges (a label leak by construction). It is not used for any
reported number; a warning was added to its docstring.

## Why frame-level confidence intervals are too narrow

Frames from the same video are strongly correlated, so a Wilson/Clopper-Pearson interval that treats
each frame as an independent trial overstates certainty. The training and audit scripts therefore also
report a **video-level cluster bootstrap**: resample whole videos with replacement, recompute the metric,
take the 2.5th / 97.5th percentiles. With only a handful of held-out videos, that interval is wide; that
width is the honest uncertainty.
