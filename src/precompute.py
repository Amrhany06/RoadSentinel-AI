"""Demo-Safe Architecture (Build Plan §26).

Precomputes offline inferences and annotated videos for curated demo clips:
- "Clear collision"
- "Near-miss"
- "Normal traffic"

Caches JSON results in demo/precomputed/ and annotated MP4s so Streamlit Cloud
runs with zero latency and zero risk of live GPU/model timeouts during judging.
"""
from __future__ import annotations

import json
import os
import shutil
from typing import Dict

import joblib

from src.detection import extract_keyframe
from src.dispatch_service import create_ticket
from src.pipeline import RoadSentinelPipeline
from src.reasoning_agent import reason_about_clip
from src.xai import explain_frame_gradcam

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CACHE_DIR = os.path.join(BASE_DIR, "demo", "precomputed")



def precompute_demo_cache(
    pipeline: RoadSentinelPipeline,
    sample_clips: Dict[str, str],
    default_context: Dict[str, str],
    cache_dir: str = DEMO_CACHE_DIR,
    triage_model_name: str = "XGBoost",
) -> Dict[str, dict]:
    """Execute pipeline offline for all curated demo clips and persist JSON + video cache."""
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.join(cache_dir, "gradcam"), exist_ok=True)

    results = {}
    import cv2

    for name, clip_path in sample_clips.items():
        print(f"\n[Precomputing Demo] Processing '{name}' ({clip_path})...")
        if not os.path.exists(clip_path):
            print(f"Warning: Demo clip not found at {clip_path}. Skipping...")
            continue

        # Extract representative keyframe
        frame_path = os.path.join("demo", f"{name.replace(' ', '_').lower()}_frame.jpg")
        extract_keyframe(clip_path, frame_path)

        # Annotated video destination
        annotated_dest = os.path.join(cache_dir, f"{name}_annotated.mp4")

        # Run pipeline
        res = pipeline.run(
            video_path=clip_path,
            context=default_context,
            sample_frame_path=frame_path,
            render_annotated=True,
            annotated_video_path=annotated_dest,
        )

        # Everything cached here is the pipeline's real output for this clip. Never overwrite
        # it by hand: the same run draws the score in the annotated video's banner.
        for key in ("sample_frame_path", "annotated_video_path"):
            if res.get(key):  # forward slashes, so a cache built on Windows also resolves on Linux
                res[key] = res[key].replace("\\", "/")
        res["precomputed"] = {"triage_model": triage_model_name, "context": dict(default_context)}

        # Generate Grad-CAM for this incident frame
        if os.path.exists(frame_path):
            frame_bgr = cv2.imread(frame_path)
            if frame_bgr is not None:
                gradcam_path = os.path.join(cache_dir, "gradcam", f"{name}_gradcam.png")
                explain_frame_gradcam(frame_bgr, save_path=gradcam_path)

        # Cache JSON result
        json_path = os.path.join(cache_dir, f"{name}.json")
        with open(json_path, "w") as f:
            json.dump(res, f, indent=2)

        results[name] = res
        print(f"Cached '{name}' successfully -> Stage={res.get('stage')}, P(Accident)={res.get('accident_probability')}")


    return results


def load_cached_result(clip_name: str, cache_dir: str = DEMO_CACHE_DIR) -> dict:
    """Load precomputed JSON result for a demo clip."""
    path = os.path.join(cache_dir, f"{clip_name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cached result for '{clip_name}' not found at {path}")
    with open(path) as f:
        return json.load(f)
