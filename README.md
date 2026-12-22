# RoadSentinel AI — Real-Time Road Incident Detection & CAD Dispatch System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C.svg)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-0.78_AUC_(video--grouped_CV)-orange.svg)](https://xgboost.readthedocs.io/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Perception-00FFFF.svg)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Command_Center-FF4B4B.svg)](https://streamlit.io/)

**RoadSentinel AI** is an enterprise-grade autonomous roadway surveillance auditor and emergency Computer-Aided Dispatch (CAD) command center. 

It implements a hierarchical, asymmetric 4-stage pipeline that detects and tracks vehicles in traffic footage, extracts kinematic physics, triages collision incidents using leak-safe classical machine learning, performs deep visual verification using fine-tuned residual networks, assesses multi-tier severity, predicts emergency arrival times, and generates automated CAD dispatch tickets with Explainable AI (XAI) overlays.

---

## 🏛️ System Architecture

```
[ Roadway Surveillance Stream / Video / Images ]
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 1: PERCEPTION & KINEMATICS                            │
│ • YOLOv8n Object Detection + ByteTrack Multi-Object Tracker │
│ • Kinematic Telemetry: Velocity, Deceleration, Overlap (IoU)│
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 2: ASYMMETRIC ML TRIAGE CLASSIFIER                    │
│ • XGBoost Classifier (0.78 ROC-AUC, video-grouped 5-fold CV)│
│ • Benchmarked vs. Random Forest, SVM, Logistic Regression   │
│ • Cheap CPU gate before the heavier stages                  │
└──────────────────────────────┬──────────────────────────────┘
                               │ (Incident Flagged: P >= 0.50)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 3: MULTIMODAL VERIFICATION & SEVERITY ASSESSMENT      │
│ • Deep Visual Backbone: ResNet-18 Transfer Learning         │
│   (58% accuracy on unseen videos: experimental, see below)  │
│ • Explainability: Grad-CAM (layer4[-1]) & SHAP Beeswarm     │
│ • Kinematic Severity Clustering: K-Means (k=2)              │
│ • Strategic Reasoning Agent: Multi-Tier Rubric (Tiers 1–5)  │
│   (Claude/Gemini API support + Deterministic Local Fallback)│
└──────────────────────────────┬──────────────────────────────┘
                               │ (Urgent Dispatch: Tier >= 4)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 4: ACTION, ETA REGRESSION & CAD DISPATCH              │
│ • Response-Time Regressor: Random Forest (SYNTHETIC data)   │
│ • Automated CAD Ticketing Service (SQLite / REST API)       │
│ • Unit Allocation: Trauma EMS, Heavy Rescue, Highway Patrol │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔬 Model Benchmarks & Evaluation

### Evaluation protocol (read this first)
Every reported number comes from data the model never saw **at the level of the source video**:

* **Triage classifiers** (136 real dashcam videos: 68 crash, 68 normal; one feature row per video): 10× repeated stratified 5-fold cross-validation **grouped by video**. Preprocessing is refit inside every training fold. Mean ± std over the 50 folds.
* **ResNet-18** (989 frames cut from 30 source videos): frames from the same video are near-identical, so images are split **by source video**, never by frame (`data/image_split_by_video.csv`). Video prefixes whose frames are perceptual-hash duplicates of each other (`test8`/`test9`, `test15`/`test16`) are merged first. We report a held-out test split (6 videos) and 5-fold CV grouped by video (every video held out once). The 95% CIs **resample whole videos** (cluster bootstrap). Frame-level Wilson intervals would be far too narrow because frames are correlated.
* An earlier version of this README reported 95.0% accuracy / 100% precision (ResNet) and 0.872 ROC-AUC (XGBoost). Those numbers were inflated: test frames were near-duplicates of training frames from the same videos, and a `road_type` feature was derived from the label. Both issues are fixed; see [`audit/README.md`](audit/README.md) for the evidence and the scripts that reproduce it.

### 1. Classical Triage Classifiers (Tabular Kinematic Telemetry)
Features: `weather`, `time_of_day` (one-hot) and `avg_speed`, `max_speed`, `max_deceleration`, `trajectory_variance`, `max_iou` (min-max scaled), extracted with YOLOv8 + ByteTrack from each video.

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | Train ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost (deployed)** | 0.778 ± 0.083 | 0.715 ± 0.104 | 73.5% | 73.1% | 75.3% | 0.996 |
| Random Forest | 0.796 ± 0.077 | 0.736 ± 0.098 | 75.3% | 73.3% | 80.6% | 0.994 |
| SVM (GridSearch, nested) | 0.811 ± 0.082 | 0.761 ± 0.106 | 76.5% | 76.6% | 77.2% | 0.848 |
| Logistic Regression | 0.814 ± 0.090 | 0.797 ± 0.097 | 75.3% | 78.0% | 71.4% | 0.829 |

All four models lie within one standard deviation of each other on 136 videos. The tree models overfit heavily (train ROC-AUC ≈ 1.0). XGBoost is kept as the deployed gate for speed and SHAP support, not because it scored best. Source: `models/metrics/triage_grouped_cv.json`.

#### Outside videos: the 0.78 does not carry over
The scores above come from held-out videos of the **same dataset**. In December 2026 the shipped models were also run on footage from other sources, none of it used in training:

| Outside test set | Clips (crash / normal) | XGBoost ROC-AUC (95% CI) | Crashes caught | False alarms | Random Forest / SVM ROC-AUC |
|---|---|---|---|---|---|
| [Australian dashcams](https://huggingface.co/datasets/qutegocentric/Australian_Roads_Dashcam_Driving) + [UniData samples](https://huggingface.co/datasets/UniDataPro/car-accident-video), converted to 30 fps | 43 (27 / 16) | **0.51** (0.32–0.68) | 8 / 27 | 4 / 16 | 0.38 / 0.45 |
| Random sample of the [Car Crash Dataset](https://github.com/Cogito2012/CarCrashDataset), 10 fps | 200 (100 / 100) | **0.53** (0.44–0.61) | 4 / 100 | 3 / 100 | 0.50 / 0.56 |

An AUC of 0.5 is guessing, so **the triage model does not yet recognise crashes in new footage**. Treat this project as an end-to-end prototype, not a working crash detector.

* The 43-clip set is small, and its Australian clips come from only two source videos. The 200-clip set is at 10 fps, and the model is sensitive to frame rate: on half of its own training clips it catches 31 of 34 crashes at full frame rate but only 4 of 34 at 10 fps.
* Likely causes: only 136 training clips; every crash clip is a motorcycle crash while most normal clips are car dashcams; simple box-motion features; and YOLOv8n often loses vehicles at the moment of impact.
* Tracker state used to carry over from one video to the next, which made scores depend on run order. That is fixed, and the outside results above were measured after the fix. The cross-validation table was measured before it; re-extracting the features with the fix gave XGBoost 0.81 ± 0.11 (4 repeats).

### 2. Deep Learning Vision Backbone (PyTorch ResNet-18): experimental
* **Data:** 989 frames (462 Accident / 527 Non Accident) from 30 source videos of a public Kaggle CCTV accident dataset (`data/accident_images/`).
* **Training:** ImageNet-pretrained ResNet-18, early layers frozen, `layer4` + new `nn.Linear(512, 2)` head fine-tuned for **3 epochs** (Adam, lr 1e-4).
* **Results on unseen videos** (accident = positive class; 95% CI = video-level bootstrap):

| Evaluation | Frames / videos | Accuracy | Precision | Recall |
|---|---|---|---|---|
| 5-fold CV grouped by video (pooled) | 989 / 30 | **57.7%** (48.5–66.2%) | 55.1% (36.9–71.0%) | 51.5% (32.2–68.6%) |
| Held-out test videos (shipped weights) | 151 / 6 | 50.3% (38.6–63.2%) | 45.1% (31.1–92.9%) | 32.9% (9.8–76.7%) |
| Training frames (shipped weights) | 668 / 19 | 97.2% | 98.0% | 95.8% |

Majority-class baseline is 53.3%. Per-fold CV accuracy ranges from 38% to 73%. **The model fits the training videos but does not yet generalise to new videos**: frame-level crash/no-crash labels from ~30 clips are not enough signal. Treat this stage as a Grad-CAM visualisation demo, not a validated verifier. Source: `models/metrics/resnet18_metrics.json`.

### 3. Emergency Response-Time Regressor: ⚠️ synthetic data
* **Data:** `data/nyc_ems_response.csv` is **synthetic**. It is generated by `scripts/seed_data_generator.py::generate_ems_response_data()` (a hand-written formula of severity, call density and borough, plus Gaussian noise with sd 1.2 min). It follows the NYC EMS dispatch *schema* but contains no real NYC records.
* **Model:** Random Forest Regressor (`n_estimators=250`, `max_depth=8`); features: borough, time of day, severity level (1–5), call-volume density.
* **Held-out error** (random 80/20 split, 2,800 / 700 rows): MAE **1.01 min**, RMSE 1.25 min, R² 0.80 (train MAE 0.85). Predict-the-mean baseline MAE is 2.30; the generator's noise floor is ≈0.96. This shows the model recovers the synthetic formula. It is **not** evidence of real-world ETA accuracy.

### 4. Geospatial Hotspot Intelligence: ⚠️ synthetic data
* **Algorithm:** K-Means ($k$ chosen by silhouette, currently $k=5$) with PCA 2-D projection.
* **Data:** `data/us_accidents_sample.csv` is **synthetic** (Gaussian clusters around five US metro centres, from `scripts/seed_data_generator.py`), in the US-Accidents schema.
* **Visualization:** Interactive Folium density map saved to `demo/hotspot_map.html`.

### Reproducing the evaluation
```bash
python scripts/train_models.py                          # triage models + grouped CV, regressor, clustering
python scripts/train_vision_classifier.py --grouped-cv  # ResNet-18 per-video split + grouped 5-fold CV
python audit/check_image_leakage.py                     # verifies no video / near-duplicate crosses splits
python audit/tabular_audit.py                           # label-leak checks, grouped CV, synthetic-data check
```

---

## 🔍 Explainable AI (XAI)

RoadSentinel AI embeds dual-modality interpretability to satisfy municipal audit standards:
1. **Visual Attention (Grad-CAM):** Gradient-weighted Class Activation Mapping computes gradients with respect to ResNet-18's final convolutional layer (`layer4[-1]`), generating spatial thermal overlays that highlight crumpled vehicle chassis and shattered windshields.
2. **Feature Attribution (SHAP):** TreeExplainer generates Shapley additive explanations for XGBoost, showing which kinematic features drive each triage decision (see `models/metrics/shap_summary.png`).

---

## 📂 Repository Structure

```
roadsentinel-ai/
├── app.py                     # Single-Page Bento Command Center (Streamlit)
├── requirements.txt           # Environment dependencies
├── dispatch_tickets.db        # SQLite database storing auto-generated CAD tickets
├── src/
│   ├── detection.py           # YOLOv8 + ByteTrack detection & tracking
│   ├── features.py            # Kinematic velocity, acceleration & IoU extraction
│   ├── preprocessing.py       # Leak-safe ColumnTransformer & Pipeline builder
│   ├── models.py              # XGBoost, RF, SVM, LogReg triage training & evaluation
│   ├── clustering.py          # Severity K-Means & Geospatial Hotspot clustering (PCA/Folium)
│   ├── regression.py          # Emergency arrival time regression (Random Forest, synthetic data)
│   ├── reasoning_agent.py     # Multi-tier reasoning agent (Claude/Gemini + Deterministic Fallback)
│   ├── xai.py                 # Grad-CAM (ResNet-18) & SHAP (XGBoost) visualizers
│   ├── pipeline.py            # RoadSentinelPipeline 4-stage orchestrator
│   ├── dispatch_service.py    # CAD ticket creation & SQLite persistence
│   └── precompute.py          # Precomputed telemetry loader for zero-latency demoing
├── scripts/
│   ├── train_models.py        # Master training script for tabular ML, clustering, and regression
│   ├── train_vision_classifier.py  # PyTorch training loop for fine-tuning ResNet-18
│   ├── seed_data_generator.py # Synthetic & benchmark seed data generator
│   └── precompute_all.py      # Telemetry precomputation for demo video streams
├── models/
│   ├── accident_resnet18.pth  # Trained PyTorch ResNet-18 weights (44.7 MB)
│   ├── xgb_triage_pipeline.joblib   # Fitted XGBoost triage pipeline
│   ├── rf_triage_pipeline.joblib    # Fitted Random Forest triage pipeline
│   ├── svm_triage_pipeline.joblib   # Fitted SVM triage pipeline
│   ├── severity_kmeans.joblib       # Fitted K-Means severity clusterer
│   ├── response_time_regressor.joblib # Fitted EMS arrival time regressor
│   ├── hotspot_kmeans.joblib        # Fitted geospatial clustering model
│   └── metrics/               # Evaluation plots (ROC/PR curves, confusion matrices, SHAP)
├── audit/                     # Leakage / overfitting audit scripts (see audit/README.md)
├── data/                      # Accident images (+ per-video split manifest), video features, synthetic EMS & hotspot data
├── demo/                      # Video test clips, keyframes, and precomputed telemetry
└── docs/                      # Technical presentation slides, study guides, and full build plan
```

---

## 🚀 Quick Start

### 1. Installation & Environment Setup
```bash
# Clone the repository
git clone https://github.com/Amrhany06/RoadSentinel-AI.git
cd RoadSentinel-AI

# Create virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Streamlit Command Center
```bash
streamlit run app.py
```

### 3. Model Training & Re-evaluation
To retrain the complete suite of ML and DL models from scratch:
```bash
# Retrain classical ML, K-Means clustering, and response-time regression:
python scripts/train_models.py

# Retrain the PyTorch ResNet-18 deep vision backbone (split by source video; add --grouped-cv for 5-fold CV):
python scripts/train_vision_classifier.py
```

---

## 📊 Datasets & Sourcing

| Data | Real or synthetic | Used for |
|---|---|---|
| **Accident frames** (`data/accident_images/`, 989 frames from ~30 CCTV videos, public Kaggle dataset) | Real | ResNet-18 + Grad-CAM |
| **Motorcycle dashcam videos** (136 clips: 68 crash / 68 normal) → `data/engineered_features.csv` | Real | YOLOv8 + ByteTrack features, triage classifiers |
| **Demo clips** (`demo/real_crash.mp4`, `demo/normal_motorway.mp4`) | Real, reusable footage ([credits](demo/CREDITS.md)), not used in training | Dashboard demo |
| **EMS dispatch records** (`data/nyc_ems_response.csv`) | **Synthetic**, NYC EMS schema | Response-time regressor |
| **Accident coordinates** (`data/us_accidents_sample.csv`) | **Synthetic**, US-Accidents schema | Hotspot clustering |

---

## 👥 Authors & Acknowledgments

* **Project:** RoadSentinel AI — Real-Time Road Incident Detection & CAD Dispatch System
* **Graduation Project:** NTI AI Professional Track (2026)
* **Team Lead:** Amr Hany (Team of 4)
