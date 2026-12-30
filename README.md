<a href="https://roadsentinal-ai.streamlit.app"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/cover-dark.png"><source media="(prefers-color-scheme: light)" srcset="docs/theme/cover-light.png"><img src="docs/theme/cover-dark.png" alt="RoadSentinel AI dashboard: camera feed controls, a scenario note and a Grad-CAM heatmap of a night crash clip" width="100%"></picture></a>

# RoadSentinel AI

**An end-to-end prototype that watches traffic footage, scores it for a crash and drafts an emergency dispatch ticket, with every model's evidence on screen.**

<p>
<a href="https://roadsentinal-ai.streamlit.app"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/badge-live-demo-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/badge-live-demo-light.svg"><img src="docs/theme/badge-live-demo-dark.svg" alt="Live demo"></picture></a>
<a href="requirements.txt"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/badge-python-3-12-3-13-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/badge-python-3-12-3-13-light.svg"><img src="docs/theme/badge-python-3-12-3-13-dark.svg" alt="Python 3.12 | 3.13"></picture></a>
<a href="requirements.txt"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/badge-streamlit-1-64-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/badge-streamlit-1-64-light.svg"><img src="docs/theme/badge-streamlit-1-64-dark.svg" alt="Streamlit 1.64"></picture></a>
<a href="#tech-stack"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/badge-yolov8-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/badge-yolov8-light.svg"><img src="docs/theme/badge-yolov8-dark.svg" alt="YOLOv8"></picture></a>
<a href="#tech-stack"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/badge-xgboost-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/badge-xgboost-light.svg"><img src="docs/theme/badge-xgboost-dark.svg" alt="XGBoost"></picture></a>
<a href="#tech-stack"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/badge-resnet-18-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/badge-resnet-18-light.svg"><img src="docs/theme/badge-resnet-18-dark.svg" alt="ResNet-18"></picture></a>
</p>

> [!WARNING]
> **This is a prototype, not a working crash detector.** The triage model scores 0.78 ROC-AUC on held-out videos from its own dataset, but about 0.5 (chance) on footage from other sources. The numbers and how they were measured are in [Results](#results).

RoadSentinel AI was the graduation project of the NTI Artificial Intelligence program (Jul to Sep 2026), built by a team of four led by Amr Hany.

## What it does

- **Detects and tracks vehicles** in a video with YOLOv8n and ByteTrack, and turns their boxes into motion features: speed, deceleration, trajectory variance and box overlap.
- **Triages the clip** with an XGBoost classifier. Clips under a 0.50 crash probability stop here, so the heavier stages only run on flagged footage.
- **Explains the decision** with SHAP for the tabular model and Grad-CAM heatmaps from a fine-tuned ResNet-18 on the frames.
- **Assigns a severity tier (1 to 5)** with a rubric-based reasoning step. It calls Claude or Gemini when an API key is set and falls back to deterministic local rules when not.
- **Drafts a dispatch ticket** for tier 4 and above, with a predicted EMS arrival time, and stores it in SQLite. A mock FastAPI dispatch API is included in `src/dispatch_service.py`.

The [live dashboard](https://roadsentinal-ai.streamlit.app) runs this on two real traffic clips from Wikimedia Commons ([credits](demo/CREDITS.md)), a photo gallery, or your own upload.

## How it works

```mermaid
flowchart LR
    V[/"Video, image<br/>or upload"/] --> P["<b>1 · Perceive</b><br/>YOLOv8n + ByteTrack<br/>motion features"]
    P --> T{"<b>2 · Triage</b><br/>XGBoost<br/>P(crash) ≥ 0.50"}
    T -- yes --> R["<b>3 · Verify & reason</b><br/>Grad-CAM · SHAP<br/>severity tier 1–5"]
    R -- "tier ≥ 4" --> D[("<b>4 · Dispatch</b><br/>ETA regressor<br/>CAD ticket in SQLite")]
    T -. no .-> X(["No incident"])
    R -. "tier < 4" .-> Y(["Advisory only"])

    classDef stage fill:#172419,stroke:#73ACD9,color:#F2EAD3
    classDef gate fill:#73ACD9,stroke:#F2EAD3,stroke-width:3px,color:#1C2A18
    classDef io fill:#F2EAD6,stroke:#8C6400,color:#1C2A18
    class P,R,D stage
    class T gate
    class V,X,Y io
```

The gate thresholds come from `src/pipeline.py` (`triage_threshold=0.50`, `dispatch_tier_threshold=4`). The dashboard is a single Streamlit page, `app.py`. Precomputed results for the demo clips live in `demo/precomputed/`, so the demo loads without running YOLO on the server.

## Results

Every number below was measured on data the model never saw **at the level of the source video**, because frames and clips from one video are near-duplicates. An earlier version of this project reported inflated scores (95% ResNet accuracy, 0.87 XGBoost AUC) caused by frame-level splits and a feature derived from the label. Both leaks were found and fixed in December 2026; [`audit/README.md`](audit/README.md) has the evidence and the scripts that reproduce it.

### 1. Crash triage on motion features

136 real dashcam clips (68 crash, 68 normal), one feature row per clip. 10× repeated stratified 5-fold cross-validation grouped by video, preprocessing refit inside every fold. Mean ± std over 50 folds, from `models/metrics/triage_grouped_cv.json`.

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | Train ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost (deployed)** | 0.778 ± 0.083 | 0.715 ± 0.104 | 73.5% | 73.1% | 75.3% | 0.996 |
| Random Forest | 0.796 ± 0.077 | 0.736 ± 0.098 | 75.3% | 73.3% | 80.6% | 0.994 |
| SVM (nested grid search) | 0.811 ± 0.082 | 0.761 ± 0.106 | 76.5% | 76.6% | 77.2% | 0.848 |
| Logistic Regression | 0.814 ± 0.090 | 0.797 ± 0.097 | 75.3% | 78.0% | 71.4% | 0.829 |

All four are within one standard deviation of each other, and the tree models overfit (train ROC-AUC near 1.0). XGBoost stays as the gate for its speed and SHAP support, not because it scored best.

**On outside footage the score does not carry over.** In December 2026 the shipped models were run on clips from other sources, none used in training:

| Outside test set | Clips (crash / normal) | XGBoost ROC-AUC (95% CI) | Crashes caught | False alarms |
|---|---|---|---|---|
| [Australian dashcams](https://huggingface.co/datasets/qutegocentric/Australian_Roads_Dashcam_Driving) + [UniData samples](https://huggingface.co/datasets/UniDataPro/car-accident-video), 30 fps | 43 (27 / 16) | **0.51** (0.32–0.68) | 8 / 27 | 4 / 16 |
| Random sample of the [Car Crash Dataset](https://github.com/Cogito2012/CarCrashDataset), 10 fps | 200 (100 / 100) | **0.53** (0.44–0.61) | 4 / 100 | 3 / 100 |

Likely causes: only 136 training clips; every training crash is a motorcycle crash while most normal clips are car dashcams; simple box-motion features; and YOLOv8n often loses vehicles at the moment of impact. The model is also sensitive to frame rate: on half of its own training clips it catches 31 of 34 crashes at full frame rate but only 4 of 34 at 10 fps.

### 2. ResNet-18 frame classifier (experimental)

989 frames (462 accident, 527 normal) from 30 CCTV videos of a public Kaggle dataset, split **by source video**. ImageNet-pretrained ResNet-18 with `layer4` and a new 2-class head fine-tuned for 3 epochs. 95% CIs resample whole videos. From `models/metrics/resnet18_metrics.json`.

| Evaluation | Frames / videos | Accuracy | Precision | Recall |
|---|---|---|---|---|
| 5-fold CV grouped by video | 989 / 30 | **57.7%** (48.5–66.2%) | 55.1% | 51.5% |
| Held-out test videos (shipped weights) | 151 / 6 | 50.3% (38.6–63.2%) | 45.1% | 32.9% |
| Training videos (shipped weights) | 668 / 19 | 97.2% | 98.0% | 95.8% |

The majority-class baseline is 53.3%. The model fits its training videos but does not generalise to new ones, so in the app this stage is a Grad-CAM visualisation, not a verifier.

### 3. Arrival-time regressor and hotspot map (synthetic data)

Both run on **synthetic** data from `scripts/seed_data_generator.py` that follows real public schemas (NYC EMS dispatch, US-Accidents) but contains no real records. The Random Forest regressor reaches MAE 1.01 min on a random 80/20 split (2,800 / 700 rows) against a predict-the-mean baseline of 2.30 min. That shows it recovers the generator's formula, not that it predicts real arrival times. The hotspot map clusters synthetic coordinates with K-Means (k chosen by silhouette).

## Tech stack

| Layer | Tools |
|---|---|
| Perception | Ultralytics YOLOv8n, ByteTrack, OpenCV |
| Tabular ML | XGBoost, scikit-learn (Random Forest, SVM, Logistic Regression, K-Means), imbalanced-learn |
| Deep learning | PyTorch, torchvision ResNet-18 |
| Explainability | SHAP (TreeExplainer), pytorch-grad-cam |
| Reasoning | Anthropic and Google Gemini APIs, with a deterministic local fallback |
| App and services | Streamlit, Folium, SQLAlchemy + SQLite, FastAPI (mock dispatch API) |

## Getting started

Tested on Windows with Python 3.12 and 3.13. The repo includes the trained models (about 45 MB for the ResNet weights) and the demo clips. On macOS or Linux, use `.venv/bin/python` wherever you see `.venv/Scripts/python.exe`.

```bash
git clone https://github.com/Amrhany06/RoadSentinel-AI.git
cd RoadSentinel-AI
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

The app opens at `http://localhost:8501`. No API key is needed: without one, the severity step uses its local rules. To use Claude, set `ANTHROPIC_API_KEY` in your environment. Gemini (`GEMINI_API_KEY`) also needs the `google-genai` package, which is not in `requirements.txt`.

Run the unit and end-to-end tests:

```bash
.venv/Scripts/python.exe -m unittest discover -s tests
```

On a fresh install, `test_cached_demo_scores_are_model_output` can fail: `ultralytics` and `torch` are not pinned, and newer versions track the demo clips slightly differently from the versions the demo cache was built with.

Retraining and the leakage audit are covered in [`audit/README.md`](audit/README.md). The training scripts are `scripts/train_models.py` (triage, clustering, regressor) and `scripts/train_vision_classifier.py` (ResNet-18), and they need the raw datasets, which are not in the repo.

## Project structure

| Path | What lives there |
|---|---|
| `app.py` | The Streamlit dashboard |
| `src/` | Pipeline stages: detection, features, preprocessing, models, XAI, reasoning, regression, clustering, dispatch service |
| `scripts/` | Dataset download, feature extraction, training and demo precompute |
| `models/` | Trained models and `metrics/` (evaluation JSON and plots) |
| `audit/` | Leakage and overfitting checks behind the numbers above |
| `notebooks/` | EDA, feature engineering, modelling and XAI notebooks |
| `data/` | Feature tables, the per-video image split and the synthetic tables |
| `demo/` | Demo clips, gallery photos, precomputed results and credits |
| `tests/` | Unit and end-to-end tests |
| `docs/` | Study guide and the original build plan |

## Team

NTI Artificial Intelligence graduation project, Jul to Sep 2026. A team of four, led by **[Amr Hany](https://github.com/Amrhany06)**, who also maintains this repository. After the program, Amr audited the evaluation for leakage and re-reported every number (December 2026).

## License

There is no license file yet, so the code is not licensed for reuse. The demo footage and photos keep their own licenses, listed in [`demo/CREDITS.md`](demo/CREDITS.md) and [`demo/gallery/CREDITS.md`](demo/gallery/CREDITS.md).

<a href="https://github.com/Amrhany06"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/theme/footer-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/theme/footer-light.svg"><img src="docs/theme/footer-dark.svg" alt="More projects by Amr Hany"></picture></a>
