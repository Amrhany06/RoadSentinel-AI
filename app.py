"""RoadSentinel AI — Autonomous Roadway Incident Auditor & CAD Command Center.

Enterprise-Grade Single-Page Bento Command Center.
Consolidates Live Surveillance, YOLOv8 Tracking HUD, ResNet-18 Grad-CAM Attention,
Kinematic Physics Telemetry, SHAP Explainability, Automated CAD Tickets,
Scientific Model Leaderboards, and GIS Spatial Hotspot Intelligence.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any, Dict

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.detection import annotate_video, extract_keyframe, extract_tracks
from src.dispatch_service import (
    create_ticket,
    get_tickets_df,
    list_tickets,
    update_ticket_status,
)
from src.pipeline import RoadSentinelPipeline
from src.precompute import DEMO_CACHE_DIR, load_cached_result
from src.reasoning_agent import reason_about_clip
from src.xai import explain_frame_gradcam, get_vision_classifier

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RoadSentinel AI | Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# High-End Cyber / Defense Command Center Theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #07090E !important;
        color: #E2E8F0 !important;
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
    }

    [data-testid="stHeader"] {
        background: rgba(7, 9, 14, 0.85) !important;
        backdrop-filter: blur(12px) !important;
    }

    /* Top Command Header */
    .command-header {
        background: linear-gradient(180deg, #0F172A 0%, #0B0F19 100%);
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 16px 24px;
        margin-bottom: 22px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.5);
    }
    .brand-title {
        font-size: 1.80rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 50%, #C084FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .brand-tagline {
        font-size: 0.80rem;
        color: #94A3B8;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-top: 4px;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Live pill indicator */
    .status-badge-live {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.12);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.04em;
    }
    .status-pulse {
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 10px #10B981;
        animation: pulse-dot 2s infinite ease-in-out;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.4; transform: scale(0.8); }
    }

    /* Section Bento Cards */
    .bento-card {
        background: #0D1322;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    .bento-card-title {
        font-size: 0.88rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 14px;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Metric Display */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-bottom: 16px;
    }
    .metric-panel {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 14px 10px;
        text-align: center;
    }
    .metric-panel-num {
        font-size: 1.85rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: -0.02em;
    }
    .metric-panel-label {
        font-size: 0.70rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 4px;
        font-weight: 600;
    }

    /* Pipeline stage steps */
    .step-track {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        margin-bottom: 16px;
    }
    .step-node {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 10px 8px;
        text-align: center;
        font-size: 0.74rem;
        font-weight: 700;
        color: #64748B;
        font-family: 'JetBrains Mono', monospace;
    }
    .step-node.active-success {
        background: rgba(16, 185, 129, 0.15);
        border-color: #059669;
        color: #34D399;
    }
    .step-node.active-alert {
        background: rgba(239, 68, 68, 0.18);
        border-color: #DC2626;
        color: #FCA5A5;
    }
    .step-node.active-warn {
        background: rgba(245, 158, 11, 0.18);
        border-color: #D97706;
        color: #FCD34D;
    }

    /* Diagnostic boxes */
    .reasoning-box {
        background: #0D1322;
        border-left: 3px solid #38BDF8;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        font-size: 0.86rem;
        line-height: 1.55;
        color: #E2E8F0;
        margin-bottom: 12px;
    }
    .action-box {
        background: rgba(245, 158, 11, 0.08);
        border-left: 3px solid #F59E0B;
        border-radius: 0 10px 10px 0;
        padding: 12px 18px;
        font-size: 0.84rem;
        color: #FDE68A;
        margin-bottom: 14px;
    }

    /* CAD Ticket Card */
    .ticket-card {
        background: linear-gradient(135deg, #1E1B2E 0%, #0F172A 100%);
        border: 1px solid #EF4444;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 14px rgba(239, 68, 68, 0.2);
    }
    .ticket-safe-card {
        background: linear-gradient(135deg, #06231A 0%, #0F172A 100%);
        border: 1px solid #10B981;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.15);
    }

    button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        letter-spacing: 0.03em !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35) !important;
    }

    /* Compact scrollable container */
    div[data-testid="stExpander"] {
        background: #0B0F19 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Directories & Presets
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEMO_DIR = os.path.join(BASE_DIR, "demo")
DATASET_DIR = os.path.join(BASE_DIR, "data", "accident_images")

SAMPLE_CLIPS = {
    "⚡ Fast Demo 01 | Simulated Collision (drawn animation)": {
        "file": os.path.join(DEMO_DIR, "clip_1.mp4"),
        "cache_id": "Clear collision",
        "type": "Clear collision",
        "desc": "Drawn animation of two vehicles colliding. Not real footage.",
    },
    "⚡ Fast Demo 02 | Simulated Near-Miss (drawn animation)": {
        "file": os.path.join(DEMO_DIR, "clip_2.mp4"),
        "cache_id": "Near-miss",
        "type": "Near-miss",
        "desc": "Drawn animation of a swerve without contact. Not real footage.",
    },
    "⚡ Fast Demo 03 | Simulated Normal Traffic (drawn animation)": {
        "file": os.path.join(DEMO_DIR, "clip_3.mp4"),
        "cache_id": "Normal traffic",
        "type": "Normal traffic",
        "desc": "Drawn animation of two vehicles passing normally. Not real footage.",
    },
    "🏍️ Real Video Crash #1 | High-Impact Crash (accident_000.mp4)": {
        "file": "data/motorcycle_accident_videos/train/train/accident_000.mp4",
        "cache_id": None,
        "type": "live_video",
        "desc": "Verified high-impact motorcycle collision from real-world video dataset (30 FPS native).",
    },
    "🏍️ Real Video Crash #2 | Multi-Vehicle Crash (accident_0014.mp4)": {
        "file": "data/motorcycle_accident_videos/train/train/accident_0014.mp4",
        "cache_id": None,
        "type": "live_video",
        "desc": "Severe multi-vehicle collision with intense deceleration and bounding box overlap.",
    },
    "🏍️ Real Video Crash #3 | Roadway Obstacle Impact (accident_001.mp4)": {
        "file": "data/motorcycle_accident_videos/train/train/accident_001.mp4",
        "cache_id": None,
        "type": "live_video",
        "desc": "Sudden collision impact with vehicle loss of control and emergency response.",
    },
    "🏍️ Real Video Normal #1 | Urban Driving (driving_001.mp4)": {
        "file": "data/motorcycle_accident_videos/train/train/driving_001.mp4",
        "cache_id": None,
        "type": "live_video",
        "desc": "Verified normal daylight urban traffic driving with smooth vehicle progression.",
    },
    "🏍️ Real Video Normal #2 | Highway Transit (driving_00100.mp4)": {
        "file": "data/motorcycle_accident_videos/train/train/driving_00100.mp4",
        "cache_id": None,
        "type": "live_video",
        "desc": "Continuous normal traffic passage with safe headway and uniform velocity.",
    },
    "🏍️ Real Video Normal #3 | Multi-Car Transit (driving_00105.mp4)": {
        "file": "data/motorcycle_accident_videos/train/train/driving_00105.mp4",
        "cache_id": None,
        "type": "live_video",
        "desc": "Normal roadway cruising with continuous movement and zero incident triggers.",
    },
}

DATASET_SAMPLES = {
    # Free-to-reuse photos; credits in demo/gallery/CREDITS.md
    "Crash photo 1 | Car against a tree, Copenhagen": os.path.join(DEMO_DIR, "gallery", "car_crash_1.jpg"),
    "Crash photo 2 | Damaged car on a tow ramp": os.path.join(DEMO_DIR, "gallery", "car_crash_airbags_deployed.jpg"),
    "Crash photo 3 | Car wrecked in woodland": os.path.join(DEMO_DIR, "gallery", "car_collision_with_tree.jpg"),
}

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "last_result" not in st.session_state or st.session_state.last_result is None:
    try:
        st.session_state.last_result = load_cached_result("Clear collision")
    except Exception:
        st.session_state.last_result = None

if "selected_cctv_key" not in st.session_state:
    st.session_state.selected_cctv_key = list(SAMPLE_CLIPS.keys())[0]

# ---------------------------------------------------------------------------
# Cached Model Resources
# ---------------------------------------------------------------------------
@st.cache_resource
def load_system_models():
    models = {}
    svm_p = os.path.join(MODELS_DIR, "svm_triage_pipeline.joblib")
    rf_p = os.path.join(MODELS_DIR, "rf_triage_pipeline.joblib")
    xgb_p = os.path.join(MODELS_DIR, "xgb_triage_pipeline.joblib")
    kmeans_p = os.path.join(MODELS_DIR, "severity_kmeans.joblib")
    reg_p = os.path.join(MODELS_DIR, "response_time_regressor.joblib")
    hotspot_p = os.path.join(MODELS_DIR, "hotspot_kmeans.joblib")
    resnet_p = os.path.join(MODELS_DIR, "accident_resnet18.pth")

    if os.path.exists(rf_p):
        models["rf"] = joblib.load(rf_p)
    if os.path.exists(svm_p):
        models["svm"] = joblib.load(svm_p)
    if os.path.exists(xgb_p):
        models["xgb"] = joblib.load(xgb_p)
    if os.path.exists(kmeans_p):
        models["kmeans"] = joblib.load(kmeans_p)
    if os.path.exists(reg_p):
        models["regressor"] = joblib.load(reg_p)
    if os.path.exists(hotspot_p):
        models["hotspot"] = joblib.load(hotspot_p)
    if os.path.exists(resnet_p):
        models["resnet18"] = get_vision_classifier(weights_path=resnet_p)

    return models

system_models = load_system_models()
has_models = ("rf" in system_models or "svm" in system_models or "xgb" in system_models) and "kmeans" in system_models

def get_pipeline():
    if not has_models:
        return None

    def response_time_fn(severity_tier: int, context: dict) -> float:
        if "regressor" in system_models:
            df_in = pd.DataFrame([{
                "borough": "MANHATTAN",
                "time_of_day": context.get("time_of_day", "day"),
                "incident_severity_level": severity_tier,
                "call_volume_density": 0.5,
            }])
            return float(system_models["regressor"].predict(df_in)[0])
        return 8.5

    def dispatch_fn(severity_tier: int, explanation: str, frame_path: str, predicted_eta_minutes: float):
        return create_ticket(
            severity_tier=severity_tier,
            explanation=explanation,
            frame_path=frame_path,
            predicted_eta_minutes=predicted_eta_minutes,
        )

    triage_model = system_models.get("xgb", system_models.get("rf", system_models.get("svm")))

    return RoadSentinelPipeline(
        triage_pipeline=triage_model,
        kmeans_model=system_models["kmeans"],
        reasoning_fn=reason_about_clip,
        dispatch_fn=dispatch_fn,
        response_time_fn=response_time_fn,
        triage_threshold=0.50,
        dispatch_tier_threshold=4,
    )

def predict_image_deep_learning(img_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Run trained ResNet-18 Deep Learning model + Grad-CAM on an image."""
    from torchvision import transforms
    device = torch.device("cpu")
    model = get_vision_classifier(weights_path=os.path.join(MODELS_DIR, "accident_resnet18.pth"))
    model.eval()

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = transform(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        acc_prob = float(probs[0])

    gradcam_overlay = explain_frame_gradcam(img_bgr)
    return acc_prob, gradcam_overlay


# ===========================================================================
# 1. TOP GLOBAL EXECUTIVE HEADER
# ===========================================================================
def _load_json(name: str):
    path = os.path.join(MODELS_DIR, "metrics", name)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# Honest headline metrics, written by scripts/train_models.py and scripts/train_vision_classifier.py.
# Both are evaluated on held-out VIDEOS (no source video shared between training and evaluation).
TRIAGE_CV = _load_json("triage_grouped_cv.json") or {}
RESNET_METRICS = _load_json("resnet18_metrics.json") or {}
_xgb_cv = TRIAGE_CV.get("XGBoost", {}).get("roc_auc", {})
XGB_BADGE = f"{_xgb_cv['mean']:.2f} AUC, VIDEO CV" if _xgb_cv else "AUC N/A"
_resnet_eval = RESNET_METRICS.get("grouped_cv_5fold") or RESNET_METRICS.get("test") or {}
RESNET_BADGE = (f"{_resnet_eval['accuracy']['value']:.0%} ACC, UNSEEN VIDEOS" if _resnet_eval else "ACC N/A")

st.markdown(
    f"""
    <div class="command-header">
        <div>
            <div class="brand-title">
                <span>🛡️</span> RoadSentinel AI
            </div>
            <div class="brand-tagline">
                Autonomous Roadway Incident Auditor & Emergency Dispatch CAD Command Center
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
            <div class="status-badge-live">
                <div class="status-pulse"></div>
                4-STAGE PIPELINE ONLINE
            </div>
            <div style="background:#0F172A; border:1px solid #334155; padding:6px 12px; border-radius:9999px; font-size:0.75rem; font-family:'JetBrains Mono'; color:#38BDF8;">
                XGBOOST ({XGB_BADGE})
            </div>
            <div style="background:#0F172A; border:1px solid #334155; padding:6px 12px; border-radius:9999px; font-size:0.75rem; font-family:'JetBrains Mono'; color:#34D399;">
                RESNET-18 ({RESNET_BADGE})
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===========================================================================
# 2. SECTION 1: LIVE SURVEILLANCE & DUAL-VISION PERCEPTION (2 COLUMNS)
# ===========================================================================
col_stream, col_vision = st.columns([12, 12], gap="large")

with col_stream:
    st.markdown('<div class="bento-card-title">📡 1. Surveillance Stream & Multi-Modal Incident Feed</div>', unsafe_allow_html=True)

    mode = st.radio(
        "Surveillance Feed Mode",
        [
            "🎥 Roadway CCTV Feeds (Instant Cache + Real 30FPS Clips)",
            "📸 Real Incident Photo Gallery (ResNet-18 Vision)",
            "📤 Live Video / Image Upload",
        ],
        label_visibility="collapsed",
        horizontal=True,
    )

    raw_video_path = None
    annotated_video_path = None
    selected_img_bgr = None

    def sync_result_to_feed(feed_key: str, cache_id: str | None = None) -> None:
        """Never leave one feed's score on screen next to another feed's video or photo."""
        if st.session_state.get("result_feed") != feed_key:
            st.session_state.result_feed = feed_key
            st.session_state.last_result = load_cached_result(cache_id) if cache_id else None

    if "CCTV Feeds" in mode:
        cctv_choice = st.selectbox("Select Active Surveillance Camera Feed", list(SAMPLE_CLIPS.keys()), index=0)
        st.session_state.selected_cctv_key = cctv_choice
        meta = SAMPLE_CLIPS[cctv_choice]
        raw_video_path = meta["file"]
        cache_id = meta["cache_id"]
        sync_result_to_feed(cctv_choice, cache_id)

        st.caption(f"ℹ️ **Scenario Profile**: {meta['desc']}")

        cached_ann = os.path.join(DEMO_CACHE_DIR, f"{cache_id}_annotated.mp4") if cache_id else None
        if cached_ann and os.path.exists(cached_ann):
            annotated_video_path = cached_ann

        c_e1, c_e2 = st.columns(2)
        with c_e1:
            weather = st.selectbox("Atmosphere", ["clear", "rain", "fog"], index=0, key="c_wx")
        with c_e2:
            time_of_day = st.selectbox("Lighting", ["day", "night"], index=0, key="c_time")
        context = {"weather": weather, "time_of_day": time_of_day}

        btn_analyze = st.button("⚡ AUDIT TELEMETRY & RUN PIPELINE", type="primary", use_container_width=True)
        if btn_analyze:
            cached = load_cached_result(cache_id) if cache_id else None
            if cached and cached.get("precomputed", {}).get("context") == context:
                try:
                    res = cached
                    st.session_state.last_result = res
                    st.toast(f"Audited {cctv_choice} (precomputed model output)", icon="⚡")
                except Exception:
                    pipe = get_pipeline()
                    if pipe and os.path.exists(raw_video_path):
                        with st.spinner("Processing computer vision and triage models..."):
                            res = pipe.run(raw_video_path, context)
                            st.session_state.last_result = res
            else:
                pipe = get_pipeline()
                if pipe and os.path.exists(raw_video_path):
                    with st.spinner("Executing YOLOv8 + ByteTrack & Triage ML on 30FPS stream..."):
                        res = pipe.run(raw_video_path, context)
                        st.session_state.last_result = res
                        st.toast(f"Audited {cctv_choice} with Live Neural Models!", icon="🚀")

        # Video Viewports: Raw Feed vs YOLOv8 HUD
        st.markdown("<br>", unsafe_allow_html=True)
        v_opt = st.radio("Display Video Layer", ["🎯 YOLOv8 + ByteTrack HUD (Trajectories & Velocities)", "📹 Raw Camera Stream"], horizontal=True)
        if "HUD" in v_opt:
            last_res = st.session_state.last_result
            ann_path = None
            if last_res and "annotated_video_path" in last_res and last_res["annotated_video_path"]:
                ann_path = last_res["annotated_video_path"]
            elif annotated_video_path:
                ann_path = annotated_video_path

            if ann_path and os.path.exists(ann_path):
                st.video(ann_path)
                pre = (last_res or {}).get("precomputed")
                if pre:
                    st.caption(
                        f"⏱️ **Precomputed**: real {pre['triage_model']} output for this clip "
                        f"({pre['context']['weather']}, {pre['context']['time_of_day']}), saved so it loads instantly."
                    )
            elif raw_video_path and os.path.exists(raw_video_path):
                st.video(raw_video_path)
            else:
                st.info("Select a camera feed and click 'AUDIT TELEMETRY'.")
        else:
            if raw_video_path and os.path.exists(raw_video_path):
                st.video(raw_video_path)
            else:
                st.info("Select a camera feed above.")

    elif "Real Incident Photo" in mode:
        st.info("Real crash photos from Wikimedia Commons. The model never saw them in training, so expect misses.")
        img_choice = st.selectbox("Select Test Image Capture", list(DATASET_SAMPLES.keys()))
        img_path = DATASET_SAMPLES[img_choice]
        sync_result_to_feed(img_choice)

        if os.path.exists(img_path):
            selected_img_bgr = cv2.imread(img_path)

        btn_run_img = st.button("🔍 AUDIT DATASET INCIDENT (RESNET-18 + XAI)", type="primary", use_container_width=True)
        if btn_run_img and selected_img_bgr is not None:
            with st.spinner("Executing fine-tuned ResNet-18 vision backbone & Grad-CAM..."):
                acc_prob, gradcam_rgb = predict_image_deep_learning(selected_img_bgr)
                is_acc = acc_prob >= 0.50
                tier = 4 if acc_prob > 0.85 else (3 if is_acc else 0)
                eta = 6.8 if is_acc else 0.0

                explanation = (
                    "Deep visual evidence confirms vehicle structural collision and wreckage in roadway."
                    if is_acc
                    else "The model's score is below the 50% alert threshold. That is not proof that no crash happened."
                )
                action = (
                    "CODE 3 IMMEDIATE DISPATCH: 1x ALS Paramedic, 1x FDNY Rescue, 2x Traffic Units."
                    if is_acc
                    else "No dispatch: score below the alert threshold."
                )

                t_id = None
                if is_acc:
                    t = create_ticket(tier, explanation, img_path, eta)
                    t_id = t.get("ticket_id")

                st.session_state.last_result = {
                    "accident_probability": round(acc_prob, 4),
                    "severity_tier": tier,
                    "stage": "dispatched" if is_acc else "triage_only",
                    "predicted_response_minutes": eta,
                    "explanation": explanation,
                    "recommended_action": action,
                    "telemetry": {
                        "is_static": True,
                        "avg_speed": 0.0,
                        "max_speed": 0.0,
                        "max_deceleration": 0.0,
                        "max_iou": None,
                    },
                    "dispatch_ticket": {"ticket_id": t_id, "status": "DISPATCHED", "units_dispatched": "EMS-104, FDNY-Rescue"} if is_acc else None,
                    "gradcam_img": gradcam_rgb,
                    "orig_img": selected_img_bgr,
                }
                st.toast("ResNet-18 Visual Inference Complete!", icon="📸")

        st.markdown("<br>", unsafe_allow_html=True)
        if selected_img_bgr is not None:
            st.image(cv2.cvtColor(selected_img_bgr, cv2.COLOR_BGR2RGB), caption="Photo: Wikimedia Commons (credits in demo/gallery/CREDITS.md)", use_container_width=True)

    else:
        st.info("Upload any traffic MP4 video clip or JPG/PNG image:")
        up = st.file_uploader("Upload Traffic File", type=["mp4", "mov", "avi", "jpg", "jpeg", "png"])
        sync_result_to_feed(f"upload:{up.file_id}" if up else "upload")
        if up:
            is_video = up.name.lower().endswith((".mp4", ".mov", ".avi"))
            ext = up.name.split('.')[-1]
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
            
            # Read complete file bytes safely and flush to disk
            file_bytes = up.getvalue()
            with open(tfile.name, "wb") as f:
                f.write(file_bytes)

            if is_video:
                raw_video_path = tfile.name
                st.video(raw_video_path)
                if st.button("🚀 EXECUTE MULTI-STAGE PIPELINE ON UPLOAD", type="primary", use_container_width=True):
                    pipe = get_pipeline()
                    if pipe:
                        with st.spinner("Processing video through YOLOv8 + Triage ML..."):
                            res = pipe.run(raw_video_path, {"weather": "clear", "time_of_day": "day"})
                            st.session_state.last_result = res
                            st.toast("Live Upload Processed!", icon="✅")
            else:
                # Direct in-memory buffer decode to prevent empty tempfile errors on Streamlit Cloud
                np_arr = np.frombuffer(file_bytes, np.uint8)
                up_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if up_img is not None:
                    st.image(cv2.cvtColor(up_img, cv2.COLOR_BGR2RGB), caption="Uploaded Photographic Frame", use_container_width=True)
                    if st.button("🚀 AUDIT IMAGE INCIDENT (RESNET-18 + XAI)", type="primary", use_container_width=True):
                        acc_p, gcam = predict_image_deep_learning(up_img)
                        is_acc = acc_p >= 0.50
                        tier = 4 if is_acc else 0
                        eta = 7.1 if is_acc else 0.0
                        t = create_ticket(tier, "Incident flagged from user visual upload.", tfile.name, eta) if is_acc else None
                        st.session_state.last_result = {
                            "accident_probability": round(acc_p, 4),
                            "severity_tier": tier,
                            "stage": "dispatched" if is_acc else "triage_only",
                            "predicted_response_minutes": eta,
                            "explanation": "Visual assessment complete via fine-tuned ResNet-18 vision backbone.",
                            "telemetry": {"is_static": True, "max_speed": 0.0, "max_deceleration": 0.0, "max_iou": None},
                            "dispatch_ticket": t,
                            "gradcam_img": gcam,
                            "orig_img": up_img,
                        }
                        st.toast("Image Audit Complete!", icon="📸")
                else:
                    st.error("Could not decode the uploaded image. Please ensure it is a valid JPG or PNG file.")


with col_vision:
    st.markdown('<div class="bento-card-title">🧠 2. Neural Vision & Grad-CAM Spatial Heatmap</div>', unsafe_allow_html=True)
    res = st.session_state.last_result

    display_gradcam = None
    if res and "gradcam_img" in res and res["gradcam_img"] is not None:
        display_gradcam = res["gradcam_img"]
    else:
        cctv_key = st.session_state.get("selected_cctv_key", list(SAMPLE_CLIPS.keys())[0])
        cid = SAMPLE_CLIPS[cctv_key]["cache_id"] if ("CCTV Feeds" in mode and cctv_key in SAMPLE_CLIPS) else None
        if cid:
            g_path = os.path.join(DEMO_CACHE_DIR, "gradcam", f"{cid}_gradcam.png")
            if os.path.exists(g_path):
                g_raw = cv2.imread(g_path)
                if g_raw is not None:
                    display_gradcam = cv2.cvtColor(g_raw, cv2.COLOR_BGR2RGB)

    if display_gradcam is not None:
        st.image(display_gradcam, caption="ResNet-18 Grad-CAM Attention Focus: Highlights High-Gradient Impact Deformations", use_container_width=True)
        st.markdown(
            r"""
            <div style="background:#0F172A; border:1px solid #1E293B; border-radius:8px; padding:12px 14px; font-size:0.80rem; color:#94A3B8; line-height:1.5;">
                <b style="color:#38BDF8;">Explainable Deep Vision:</b> Gradient-weighted Class Activation Mapping computes \(\alpha_k^c = \frac{1}{Z}\sum_i\sum_j \frac{\partial Y^c}{\partial A_{i,j}^k}\) on the final ResNet-18 convolutional layer (<code>layer4[-1]</code>), localizing the exact spatial receptive field that drove the neural crash classification.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="background:#0F172A; border:1px dashed #334155; border-radius:10px; padding:45px 20px; text-align:center;">
                <div style="font-size:2.5rem; margin-bottom:8px;">🔬</div>
                <div style="font-weight:700; color:#F8FAFC;">Neural Attention Waiting</div>
                <div style="font-size:0.80rem; color:#64748B; margin-top:4px;">
                    Click <b>AUDIT TELEMETRY</b> to generate real-time Grad-CAM heatmaps.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# 3. SECTION 2: HIGH-DENSITY BENTO TELEMETRY & CAD DISPATCH (3 COLUMNS)
# ===========================================================================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="bento-card-title">📊 3. Real-Time Telemetry, Multimodal Rationale & CAD Dispatch</div>', unsafe_allow_html=True)

col_t1, col_t2, col_t3 = st.columns([8, 8, 8], gap="medium")

res = st.session_state.last_result
prob = res.get("accident_probability", 0.0) if res else 0.0
is_incident = prob >= 0.50
tier = res.get("severity_tier", 1) if res else 0
eta = res.get("predicted_response_minutes", 8.5) if res else 0.0
tel = res.get("telemetry", {}) if res else {}
is_static = tel.get("is_static", False)
has_result = bool(res)
is_precomputed = bool(res and res.get("precomputed"))
no_vehicles = has_result and tel.get("vehicles_detected") == 0
prob_text = f"{prob*100:.1f}%" if has_result else "—"

with col_t1:
    st.markdown('<div style="font-size:0.78rem; font-weight:700; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:10px; font-family:\'JetBrains Mono\';">4-Stage Gated Pipeline</div>', unsafe_allow_html=True)
    
    s1_style = "active-success"
    s2_style = "active-alert" if is_incident else "active-success"
    s3_style = ("active-alert" if tier >= 4 else "active-warn") if is_incident else ""
    s4_style = "active-alert" if (is_incident and tier >= 4) else ("active-warn" if is_incident else "")

    st.markdown(
        f"""
        <div class="step-track">
            <div class="step-node {s1_style}">
                1. PERCEIVE<br><span style="font-size:0.62rem; color:#94A3B8;">YOLOv8</span>
            </div>
            <div class="step-node {s2_style}">
                2. TRIAGE<br><span style="font-size:0.62rem; color:#94A3B8;">ML P={prob_text}</span>
            </div>
            <div class="step-node {s3_style}">
                3. REASON<br><span style="font-size:0.62rem; color:#94A3B8;">Tier {tier if is_incident else '0'}</span>
            </div>
            <div class="step-node {s4_style}">
                4. DISPATCH<br><span style="font-size:0.62rem; color:#94A3B8;">{'CAD Logged' if (is_incident and tier>=4) else ('Advisory' if is_incident else 'Idle')}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p_color = "#F87171" if is_incident else "#34D399"
    t_color = "#F87171" if tier >= 4 else ("#FBBF24" if is_incident else "#34D399")
    t_label = f"TIER {tier}" if is_incident else ("NO ALERT" if has_result else "—")

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-panel">
                <div class="metric-panel-num" style="color:{p_color};">{prob_text}</div>
                <div class="metric-panel-label">P(Accident){" · precomputed" if is_precomputed else ""}</div>
            </div>
            <div class="metric-panel">
                <div class="metric-panel-num" style="color:{t_color}; font-size:1.35rem; line-height:1.9;">{t_label}</div>
                <div class="metric-panel-label">Severity</div>
            </div>
            <div class="metric-panel">
                <div class="metric-panel-num" style="color:#38BDF8;">{f"{eta:.1f}m" if is_incident else "N/A"}</div>
                <div class="metric-panel-label">EMS ETA (synthetic model)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_t2:
    st.markdown('<div style="font-size:0.78rem; font-weight:700; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:10px; font-family:\'JetBrains Mono\';">Kinematic & Motion Physics</div>', unsafe_allow_html=True)
    k_col1, k_col2 = st.columns(2)
    with k_col1:
        if is_static:
            st.metric("Max Velocity", "N/A (Static)")
        else:
            spd = float(tel.get("max_speed", 0.0))
            st.metric("Max Velocity", f"{spd:.1f} km/h")
    with k_col2:
        if is_static:
            st.metric("Peak Deceleration", "N/A (Static)")
        else:
            decel = abs(float(tel.get("max_deceleration", 0.0)))
            st.metric("Peak Deceleration", f"{decel:.1f} m/s²")

    k_col3, k_col4 = st.columns(2)
    with k_col3:
        st.metric("Max Bounding Overlap", "N/A (Static)" if is_static else f"IoU: {tel.get('max_iou', 0.0):.2f}")
    with k_col4:
        st.metric("Kinematic State", "Static Frame" if is_static else "30 FPS Dynamic")

with col_t3:
    st.markdown('<div style="font-size:0.78rem; font-weight:700; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:10px; font-family:\'JetBrains Mono\';">Diagnostic Rationale & CAD Ticket</div>', unsafe_allow_html=True)
    
    explanation = res.get("explanation", "Awaiting stream audit.") if res else "Awaiting stream audit."
    action = res.get("recommended_action", "No emergency response required.") if res else "No emergency response required."

    st.markdown(
        f"""
        <div class="reasoning-box" style="margin-bottom:8px; padding:10px 14px;">
            <b>Diagnostic:</b> {explanation}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_incident and res and "dispatch_ticket" in res and res["dispatch_ticket"]:
        t = res["dispatch_ticket"]
        st.markdown(
            f"""
            <div class="ticket-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-family:'JetBrains Mono'; font-weight:800; color:#FCA5A5; font-size:1.05rem;">EMERGENCY TICKET #{t.get('ticket_id', 'AUTO')}</span>
                    <span style="background:rgba(239,68,68,0.25); color:#F87171; border:1px solid #EF4444; padding:3px 8px; border-radius:6px; font-weight:700; font-size:0.72rem; font-family:'JetBrains Mono';">PRIORITY DISPATCHED</span>
                </div>
                <div style="font-size:0.78rem; color:#CBD5E1; margin-top:6px;">
                    Units Dispatched: <b style="color:#FDE68A;">{t.get('units_dispatched', 'EMS-104, FDNY Rescue')}</b>
                </div>
                <div style="font-size:0.75rem; color:#94A3B8; margin-top:3px;">
                    Protocol: {action}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if not has_result:
            card = ("NO RESULT YET", "WAITING", "Run an audit to score this feed.")
        elif no_vehicles:
            card = ("NO VEHICLES DETECTED", "NOT ASSESSED",
                    "YOLOv8 found no vehicles, so the score only reflects empty motion data. It says nothing about whether the road is safe.")
        else:
            card = ("NO ALERT", "BELOW 50%", "The score is below the alert threshold, so no ticket was created.")
        st.markdown(
            f"""
            <div class="ticket-safe-card" style="background:#0F172A; border-color:#334155;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-family:'JetBrains Mono'; font-weight:800; color:#CBD5E1; font-size:1.0rem;">{card[0]}</span>
                    <span style="color:#94A3B8; border:1px solid #475569; padding:3px 8px; border-radius:6px; font-weight:700; font-size:0.72rem; font-family:'JetBrains Mono';">{card[1]}</span>
                </div>
                <div style="font-size:0.78rem; color:#94A3B8; margin-top:6px;">
                    {card[2]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# 4. SECTION 3: EXPLAINABLE AI (XAI) & MODEL BENCHMARKS (2 COLUMNS)
# ===========================================================================
st.markdown("<br>", unsafe_allow_html=True)
col_xai_left, col_xai_right = st.columns([12, 12], gap="large")

with col_xai_left:
    st.markdown('<div class="bento-card-title">🧠 4. Explainable AI (XAI) — Tabular SHAP Feature Attribution</div>', unsafe_allow_html=True)
    shap_path = os.path.join(MODELS_DIR, "metrics", "shap_summary.png")
    if os.path.exists(shap_path):
        st.image(shap_path, caption="SHAP Global Feature Importance (Beeswarm Plot across All Kinematic Attributes)", use_container_width=True)
        st.markdown(
            """
            <div style="background:#0F172A; border:1px solid #1E293B; border-radius:8px; padding:10px 14px; font-size:0.78rem; color:#94A3B8;">
                <b style="color:#A78BFA;">Causal Telemetry Attribution:</b> SHAP (SHapley Additive exPlanations) values reveal that <b>Peak Deceleration (m/s²)</b> and <b>Bounding Box Overlap (Max IoU)</b> are the two dominant statistical drivers forcing the classifier into the positive crash threshold.
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_xai_right:
    st.markdown('<div class="bento-card-title">🏆 5. Dual-Engine Machine Learning & Vision Leaderboard</div>', unsafe_allow_html=True)
    
    # Highlight Card: ResNet-18 (numbers come from models/metrics/resnet18_metrics.json)
    def _fmt_metric(m, key):
        v = m.get(key, {})
        if not v:
            return "N/A", ""
        lo, hi = v.get("video_bootstrap_95ci", [float("nan")] * 2)
        return f"{v['value']:.1%}", f"95% CI {lo:.0%}–{hi:.0%}"

    if _resnet_eval:
        scope = ("5-FOLD CV · HELD-OUT VIDEOS" if RESNET_METRICS.get("grouped_cv_5fold") else "HELD-OUT TEST VIDEOS")
        cells = ""
        for key, color in [("accuracy", "#38BDF8"), ("precision", "#34D399"), ("recall", "#FBBF24")]:
            val, ci = _fmt_metric(_resnet_eval, key)
            cells += (
                f'<div style="background:#0B0F19; border:1px solid #334155; border-radius:6px; padding:6px;">'
                f'<div style="font-family:JetBrains Mono, monospace; font-size:1.05rem; font-weight:700; color:{color};">{val}</div>'
                f'<div style="font-size:0.65rem; color:#94A3B8;">{key.upper()}<br>{ci}</div></div>'
            )
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); border: 1px solid #38BDF8; border-radius: 10px; padding: 14px 18px; margin-bottom: 12px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="font-size:1.05rem; font-weight:800; color:#F8FAFC;">🔥 ResNet-18 Deep Vision Classifier</span>
                        <span style="background:rgba(56,189,248,0.2); color:#38BDF8; border:1px solid #38BDF8; font-size:0.70rem; font-weight:700; padding:2px 6px; border-radius:4px; margin-left:8px; font-family:'JetBrains Mono';">{scope}</span>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin-top:10px; text-align:center;">{cells}</div>
                <div style="font-size:0.7rem; color:#94A3B8; margin-top:8px;">{_resnet_eval.get('n_frames', '?')} frames from {_resnet_eval.get('n_videos', '?')} videos; CIs resample whole videos.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Classical ML triage leaderboard: repeated 5-fold CV grouped by video
    if TRIAGE_CV:
        rows = []
        for name, r in TRIAGE_CV.items():
            rows.append({
                "Model": name,
                "ROC-AUC": f"{r['roc_auc']['mean']:.3f} ± {r['roc_auc']['std']:.3f}",
                "Accuracy": round(r["accuracy"]["mean"], 3),
                "Precision": round(r["precision"]["mean"], 3),
                "Recall": round(r["recall"]["mean"], 3),
                "Train ROC-AUC": round(r["train_roc_auc"]["mean"], 3),
            })
        st.caption("Triage classifiers — 10× repeated 5-fold CV grouped by video (136 videos)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=180, hide_index=True)

    # Expandable Diagnostic Plots
    with st.expander("🔬 View Diagnostic Curves (ROC, PR Curves, Confusion Matrices, Regressor Fit)"):
        p_c1, p_c2 = st.columns(2)
        with p_c1:
            roc_path = os.path.join(MODELS_DIR, "metrics", "roc_curves_comparison.png")
            if os.path.exists(roc_path):
                st.image(roc_path, caption="ROC Curves on one 28-video split (see CV table for headline numbers)", use_container_width=True)
            res_cm = os.path.join(MODELS_DIR, "metrics", "resnet18_confusion_matrix.png")
            if os.path.exists(res_cm):
                st.image(res_cm, caption="ResNet-18 Confusion Matrix (held-out test videos)", use_container_width=True)
        with p_c2:
            pr_path = os.path.join(MODELS_DIR, "metrics", "pr_curves_comparison.png")
            if os.path.exists(pr_path):
                st.image(pr_path, caption="Precision-Recall Curves", use_container_width=True)
            cm_path = os.path.join(MODELS_DIR, "metrics", "confusion_matrices.png")
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Classical ML Confusion Matrices", use_container_width=True)

# ===========================================================================
# 5. SECTION 4: GIS SPATIAL HOTSPOTS & CAD REGISTRY (2 COLUMNS)
# ===========================================================================
st.markdown("<br>", unsafe_allow_html=True)
col_geo, col_db = st.columns([12, 12], gap="large")

with col_geo:
    st.markdown('<div class="bento-card-title">🗺️ 6. Geospatial Hotspot Intelligence (K-Means & PCA)</div>', unsafe_allow_html=True)
    map_path = os.path.join(DEMO_DIR, "hotspot_map.html")
    if os.path.exists(map_path):
        with open(map_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=440, scrolling=True)

    with st.expander("📍 View Spatial PCA Cluster Projection & Silhouette Curve"):
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            pca_p = os.path.join(MODELS_DIR, "metrics", "spatial_pca_clusters.png")
            if os.path.exists(pca_p):
                st.image(pca_p, caption="PCA 2D Cluster Space Projection", use_container_width=True)
        with c_p2:
            sil_p = os.path.join(MODELS_DIR, "metrics", "spatial_silhouette_curve.png")
            if os.path.exists(sil_p):
                st.image(sil_p, caption="Silhouette Analysis for Spatial K", use_container_width=True)

with col_db:
    st.markdown('<div class="bento-card-title">🚨 7. Live SQLite CAD Emergency Dispatch Database</div>', unsafe_allow_html=True)
    tickets_df = get_tickets_df()
    if not tickets_df.empty:
        st.dataframe(tickets_df, use_container_width=True, height=260)

        st.markdown("<br>", unsafe_allow_html=True)
        u_col1, u_col2, u_col3 = st.columns([3, 3, 2])
        with u_col1:
            t_ids = tickets_df["ID"].tolist()
            ticket_id = st.selectbox("Select Ticket ID", t_ids, key="sb_cad_id")
        with u_col2:
            new_status = st.selectbox("Operational State", ["LOGGED", "DISPATCHED", "EN_ROUTE", "ON_SCENE", "RESOLVED"], key="sb_cad_state")
        with u_col3:
            st.write("")
            st.write("")
            if st.button("UPDATE STATE", type="primary", use_container_width=True):
                update_ticket_status(ticket_id, new_status)
                st.success(f"Ticket #{ticket_id} updated to {new_status}!")
                st.rerun()

        csv_bytes = tickets_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Export CAD Log (CSV)", csv_bytes, "dispatch_tickets.csv", "text/csv")
    else:
        st.info("No active emergency CAD tickets logged yet. Audit an incident to trigger autonomous ticketing.")

# ===========================================================================
# 6. COLLAPSIBLE SYSTEM DIAGNOSTICS & RETRAINING PANEL
# ===========================================================================
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("⚙️ System Health Diagnostics, Model Integrity & Batch Retraining"):
    c_diag1, c_diag2 = st.columns(2)
    with c_diag1:
        st.markdown("##### Model Artifact Status")
        for m_file in [
            "accident_resnet18.pth",
            "xgb_triage_pipeline.joblib",
            "svm_triage_pipeline.joblib",
            "rf_triage_pipeline.joblib",
            "severity_kmeans.joblib",
            "response_time_regressor.joblib",
            "hotspot_kmeans.joblib",
        ]:
            fpath = os.path.join(MODELS_DIR, m_file)
            exists = os.path.exists(fpath)
            icon = "🟢" if exists else "🔴"
            sz = f"({os.path.getsize(fpath)/1024:.1f} KB)" if exists else ""
            st.markdown(f"{icon} `{m_file}` {sz}")

    with c_diag2:
        st.markdown("##### Retraining & Precomputation Runners")
        if st.button("🔄 Retrain All Models & Deep Vision Backbone", use_container_width=True):
            with st.spinner("Retraining ResNet-18, SVM, RF, XGBoost, and updating figures..."):
                from scripts.train_vision_classifier import train_accident_classifier
                from scripts.train_models import run_training_pipeline
                train_accident_classifier()
                run_training_pipeline()
                st.cache_resource.clear()
                st.success("All models successfully retrained and metrics updated!")
                st.rerun()

        if st.button("⚡ Rebuild Precomputed Demo Cache", use_container_width=True):
            from scripts.precompute_all import run_precompute
            with st.spinner("Executing precomputation cache rebuild..."):
                run_precompute()
                st.success("Precomputed demo cache successfully updated!")
                st.rerun()
