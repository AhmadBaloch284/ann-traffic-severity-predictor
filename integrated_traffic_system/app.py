"""AIC 380 Deep Learning Capstone — Integrated Multimodal Web Application.

Combines:
- Part 1: ResNet-18 Partially Fine-Tuned Computer Vision Classifier (23 traffic classes)
- Multimodal Semantic Bridge: Maps visual detections to Montgomery County stop attributes
- Part 2: Regularized Tabular ANN Accident Severity Predictor (4 severity classes, 159 features)
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from pipeline import (
    ASSETS_DIR,
    DEFAULT_ANN_MODEL_FILENAME,
    DEFAULT_PREPROCESSOR_FILENAME,
    MODELS_DIR,
    REGION_MODES,
    SAMPLE_IMAGES_DIR,
    MultimodalTrafficPipeline,
    _get_visual_mapping,
    bridge_vision_to_tabular,
    generate_sample_images,
)

st.set_page_config(
    page_title="AIC 380 — Traffic Violation & Accident Severity Predictor",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle academic-grade CSS styling
st.markdown(
    """
    <style>
    .main-banner {
        background: linear-gradient(135deg, #0f2942 0%, #1d4e78 100%);
        color: #ffffff;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
    }
    .main-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #dbeafe;
    }
    .visual-badge {
        display: inline-block;
        background: #1d4e78;
        color: #ffffff;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.02em;
    }
    .bridge-card {
        background: #f4f8fc;
        border: 1px solid #cbd9e8;
        border-left: 5px solid #1d4e78;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    .bridge-title {
        font-weight: 700;
        color: #0f2942;
        font-size: 1.02rem;
        margin-bottom: 0.45rem;
    }
    .risk-card {
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-top: 0.45rem;
        margin-bottom: 0.55rem;
        border: 1px solid rgba(0, 0, 0, 0.12);
    }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #dbe4ee;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f2942;
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ResNet-18 (PyTorch) and Regularized ANN (Keras)...")
def get_pipeline() -> MultimodalTrafficPipeline:
    if not SAMPLE_IMAGES_DIR.exists() or len(list(SAMPLE_IMAGES_DIR.glob("*.png"))) < 4:
        generate_sample_images(SAMPLE_IMAGES_DIR)
    return MultimodalTrafficPipeline(models_dir=MODELS_DIR)


@st.cache_data(show_spinner="Sampling video frames (1 FPS, max 30 frames) and running detection...")
def analyze_video_bytes(
    _pipeline: MultimodalTrafficPipeline,
    video_bytes: bytes,
    suffix: str = ".mp4",
    sample_fps: float = 1.0,
    region_mode: str = "Full Frame",
    auto_crop: bool = True,
) -> Dict[str, Any]:
    """Write uploaded video bytes to a temp file, run predict_video, and clean up safely."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        result = _pipeline.vision.predict_video(
            tmp_path,
            sample_fps=sample_fps,
            max_frames=30,
            region_mode=region_mode,
            auto_crop=auto_crop,
        )
        return result
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def compute_operational_risk(probs: Dict[str, float]) -> Dict[str, Any]:
    """Compute calibrated operational risk tier from combined crash & severe probabilities.

    Thresholds:
        - High Risk     : P(Crash) > 50% or P(Severe) >= 35%
        - Elevated Risk : 20% <= P(Crash) <= 50% or P(Severe) >= 15%
        - Low Risk      : P(Crash) < 20% and P(Severe) < 15%
    """
    p_no_acc = float(probs.get("No Accident", 0.0))
    p_crash = max(0.0, min(1.0, 1.0 - p_no_acc))
    p_severe = max(
        0.0,
        min(1.0, float(probs.get("Personal Injury", 0.0)) + float(probs.get("Fatal", 0.0))),
    )

    if p_crash > 0.50 or p_severe >= 0.35:
        return {
            "tier": "High Risk",
            "icon": "🔴",
            "badge_bg": "#dc2626",
            "badge_text": "#ffffff",
            "p_crash": p_crash,
            "p_severe": p_severe,
        }
    if p_crash >= 0.20 or p_severe >= 0.15:
        return {
            "tier": "Elevated Risk",
            "icon": "🟠",
            "badge_bg": "#d97706",
            "badge_text": "#ffffff",
            "p_crash": p_crash,
            "p_severe": p_severe,
        }
    return {
        "tier": "Low Risk",
        "icon": "🟢",
        "badge_bg": "#059669",
        "badge_text": "#ffffff",
        "p_crash": p_crash,
        "p_severe": p_severe,
    }


def render_horizontal_bar(
    labels: List[str],
    values: List[float],
    title: str,
    colors: List[str],
    figsize=(5.4, 2.8),
):
    fig, ax = plt.subplots(figsize=figsize)
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, [v * 100.0 for v in values], color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probability (%)", fontsize=9)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v * 100:.2f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )
    plt.tight_layout()
    return fig


RISK_STYLES: Dict[int, Dict[str, str]] = {
    0: {
        "bg": "#ecfdf5",
        "border": "#10b981",
        "text": "#065f46",
        "level": "LOW RISK",
        "icon": "🟢",
    },
    1: {
        "bg": "#fffbeb",
        "border": "#f59e0b",
        "text": "#92400e",
        "level": "MODERATE RISK",
        "icon": "🟠",
    },
    2: {
        "bg": "#fef2f2",
        "border": "#ef4444",
        "text": "#991b1b",
        "level": "HIGH RISK",
        "icon": "🔴",
    },
    3: {
        "bg": "#450a0a",
        "border": "#dc2626",
        "text": "#fef2f2",
        "level": "CRITICAL RISK",
        "icon": "🚨",
    },
}

DAY_OPTIONS = [
    ("Monday", 0),
    ("Tuesday", 1),
    ("Wednesday", 2),
    ("Thursday", 3),
    ("Friday", 4),
    ("Saturday", 5),
    ("Sunday", 6),
]

SAMPLE_DISPLAY_MAP = {
    "Red Traffic Light": "red_light_sample.jpg",
    "Stop Sign": "stop_sign_sample.jpg",
    "Speed Limit 80 Sign": "speed_limit_80_sample.jpg",
}


def main() -> None:
    st.markdown(
        """
        <div class="main-banner">
            <h1>🚦 Automated Traffic Violation &amp; Accident Severity Predictor</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline = get_pipeline()
    top_k_cats = pipeline.preprocessor.get("top_k_categories", {})

    subagency_options = [
        c for c in top_k_cats.get("SubAgency", ["4th District, Wheaton", "2nd District, Bethesda", "3rd District, Silver Spring"])
        if c != "Missing"
    ]
    color_options = [
        c for c in top_k_cats.get("Color", ["BLACK", "SILVER", "WHITE", "GRAY", "BLUE", "RED"])
        if c != "Missing"
    ]
    state_options = [
        c for c in top_k_cats.get("State", ["MD", "VA", "DC", "PA", "NY"])
        if c != "Missing"
    ]

    tab1, tab2 = st.tabs(
        [
            "🔍 Live End-to-End Predictor",
            "📊 Controlled Experiments & Metrics",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE END-TO-END PREDICTOR (VISION -> BRIDGE -> TABULAR ANN)
    # =========================================================================
    with tab1:
        with st.expander("⚙️ Advanced / Calibration Options", expanded=False):
            adv_col1, adv_col2, adv_col3 = st.columns([1.1, 1.1, 0.9])
            with adv_col1:
                region_mode = st.selectbox(
                    "Region Focus",
                    options=REGION_MODES,
                    index=0,
                    help="Optional coarse crop before object detection and 224×224 resizing.",
                )
            with adv_col2:
                auto_override_label = "Auto (Use Live Detection)"
                override_choice = st.selectbox(
                    "Manual Visual Class Override",
                    options=[auto_override_label] + list(pipeline.vision.class_names),
                    index=0,
                    help="Override the detected violation class for wide-angle scenes or what-if testing.",
                )
            with adv_col3:
                st.write("")
                auto_crop_enabled = st.checkbox(
                    "Auto-Crop Traffic Object",
                    value=True,
                    help="Automatically localize and tightly crop traffic signals, stop signs, or vehicles before classification.",
                )

        col_vis, col_bridge, col_tab = st.columns([1.15, 0.95, 1.25], gap="medium")

        # --- LEFT COLUMN: 1. VIOLATION DETECTION ---
        with col_vis:
            st.subheader("1. Violation Detection")
            source_mode = st.radio(
                "Input Mode",
                options=[
                    "Sample Photo",
                    "Upload Traffic Image",
                    "Upload Traffic Video (MP4 / AVI / MOV)",
                ],
                label_visibility="collapsed",
            )

            active_image: Image.Image | None = None
            active_source_name = ""
            video_timeline: List[Dict[str, Any]] | None = None

            if source_mode == "Sample Photo":
                chosen_label = st.selectbox(
                    "Select a sample traffic photo",
                    options=list(SAMPLE_DISPLAY_MAP.keys()),
                )
                sample_file = SAMPLE_IMAGES_DIR / SAMPLE_DISPLAY_MAP[chosen_label]
                if not sample_file.exists():
                    sample_file = sample_file.with_suffix(".png")
                active_image = Image.open(sample_file).convert("RGB")
                active_source_name = sample_file.name
                vision_out = pipeline.vision.predict_image(
                    active_image,
                    top_k=5,
                    region_mode=region_mode,
                    auto_crop=auto_crop_enabled,
                )
                det_caption = (
                    f"{chosen_label} · Auto-cropped region classified"
                    if vision_out.get("auto_crop_detected")
                    else chosen_label
                )
                st.image(vision_out["annotated_frame"], caption=det_caption, width=260)

            elif source_mode == "Upload Traffic Image":
                uploaded = st.file_uploader(
                    "Upload a traffic sign, signal, or vehicle photo",
                    type=["jpg", "jpeg", "png"],
                )
                st.caption(
                    "Supports 23 cropped sign, signal, and vehicle classes "
                    "(circular red-bordered speed signs; rectangular US speed signs are out-of-distribution)."
                )
                if uploaded is not None:
                    active_image = Image.open(uploaded).convert("RGB")
                    active_source_name = uploaded.name
                else:
                    fallback = SAMPLE_IMAGES_DIR / "red_light_sample.jpg"
                    if not fallback.exists():
                        fallback = SAMPLE_IMAGES_DIR / "red_light_sample.png"
                    active_image = Image.open(fallback).convert("RGB")
                    active_source_name = fallback.name
                    st.caption("Showing sample photo until you upload an image.")
                vision_out = pipeline.vision.predict_image(
                    active_image,
                    top_k=5,
                    region_mode=region_mode,
                    auto_crop=auto_crop_enabled,
                )
                det_caption = (
                    f"Auto-cropped region → {vision_out['predicted_class']} ({vision_out['confidence'] * 100:.1f}%)"
                    if vision_out.get("auto_crop_detected")
                    else active_source_name
                )
                st.image(vision_out["annotated_frame"], caption=det_caption, width=260)

            else:
                uploaded_video = st.file_uploader(
                    "Upload a traffic video clip (MP4, AVI, MOV)",
                    type=["mp4", "avi", "mov"],
                )
                st.caption(
                    "Supports 23 cropped sign, signal, and vehicle classes "
                    "(circular red-bordered speed signs; rectangular US speed signs are out-of-distribution)."
                )
                demo_video_path = SAMPLE_IMAGES_DIR / "sample_traffic_clip.mp4"

                if uploaded_video is not None:
                    video_bytes = uploaded_video.getvalue()
                    active_source_name = uploaded_video.name
                    video_suffix = Path(uploaded_video.name).suffix or ".mp4"
                    vision_out = analyze_video_bytes(
                        pipeline,
                        video_bytes,
                        suffix=video_suffix,
                        sample_fps=1.0,
                        region_mode=region_mode,
                        auto_crop=auto_crop_enabled,
                    )
                    video_timeline = vision_out["timeline"]
                    vcol1, vcol2 = st.columns(2)
                    with vcol1:
                        st.video(video_bytes)
                    with vcol2:
                        peak_cap = (
                            f"Peak @ {vision_out['best_timestamp_sec']:.1f}s · Auto-cropped"
                            if vision_out.get("auto_crop_detected")
                            else f"Peak Frame @ {vision_out['best_timestamp_sec']:.1f}s"
                        )
                        st.image(
                            vision_out["annotated_frame"],
                            caption=peak_cap,
                            use_container_width=True,
                        )
                elif demo_video_path.exists():
                    video_bytes = demo_video_path.read_bytes()
                    active_source_name = demo_video_path.name
                    st.caption("Showing sample clip until you upload an MP4 / AVI / MOV file.")
                    vision_out = analyze_video_bytes(
                        pipeline,
                        video_bytes,
                        suffix=".mp4",
                        sample_fps=1.0,
                        region_mode=region_mode,
                        auto_crop=auto_crop_enabled,
                    )
                    video_timeline = vision_out["timeline"]
                    vcol1, vcol2 = st.columns(2)
                    with vcol1:
                        st.video(video_bytes)
                    with vcol2:
                        peak_cap = (
                            f"Peak @ {vision_out['best_timestamp_sec']:.1f}s · Auto-cropped"
                            if vision_out.get("auto_crop_detected")
                            else f"Peak Frame @ {vision_out['best_timestamp_sec']:.1f}s"
                        )
                        st.image(
                            vision_out["annotated_frame"],
                            caption=peak_cap,
                            use_container_width=True,
                        )
                else:
                    fallback = SAMPLE_IMAGES_DIR / "red_light_sample.jpg"
                    if not fallback.exists():
                        fallback = SAMPLE_IMAGES_DIR / "red_light_sample.png"
                    active_image = Image.open(fallback).convert("RGB")
                    active_source_name = fallback.name
                    st.caption("Upload an MP4, AVI, or MOV traffic clip above to run frame-by-frame analysis.")
                    vision_out = pipeline.vision.predict_image(
                        active_image,
                        top_k=5,
                        region_mode=region_mode,
                        auto_crop=auto_crop_enabled,
                    )
                    st.image(vision_out["annotated_frame"], caption=active_source_name, width=260)

            detected_class = vision_out["predicted_class"]
            confidence = vision_out["confidence"]
            manual_override_used = override_choice != auto_override_label
            effective_visual_class = (
                override_choice if manual_override_used else detected_class
            )

            st.markdown(
                f"""
                <div style="margin: 0.35rem 0 0.55rem 0;">
                    <span class="visual-badge">{detected_class}</span>
                    <span style="margin-left: 0.6rem; font-weight: 700; color: #0f2942;">
                        Confidence: {confidence * 100:.2f}%
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            sign_or_signal_detected = vision_out.get("crop_source") in {
                "coco_control",
                "hsv_red_sign",
                "hough_red_sign",
            }
            if not sign_or_signal_detected and confidence < 0.65:
                st.warning(
                    "⚠️ No sign or signal was detected and ResNet-18 confidence is below 65%. "
                    "This input may be out-of-distribution: rectangular US speed signs are "
                    "unsupported. Use circular red-bordered signs, traffic signals, or vehicles."
                )

            if video_timeline:
                st.markdown("**Frame-by-Frame Detection Timeline**")
                timeline_df = pd.DataFrame(
                    [
                        {
                            "Time (s)": f"{row['timestamp_sec']:.1f}s",
                            "Detected Class": row["predicted_class"],
                            "Confidence": f"{row['confidence'] * 100:.2f}%",
                        }
                        for row in video_timeline
                    ]
                )
                st.dataframe(timeline_df, use_container_width=True, hide_index=True, height=145)

            top5_labels = [item["class_name"] for item in vision_out["top5"]]
            top5_probs = [item["probability"] for item in vision_out["top5"]]
            top5_colors = ["#1d4e78"] + ["#64748b"] * (len(top5_labels) - 1)
            fig_vis = render_horizontal_bar(
                top5_labels,
                top5_probs,
                title="Top-5 Detection Confidence",
                colors=top5_colors,
                figsize=(5.2, 2.3),
            )
            st.pyplot(fig_vis, clear_figure=True)

        # --- RIGHT COLUMN CONTROLS: 3. SEVERITY RISK ASSESSMENT ---
        with col_tab:
            st.subheader("3. Severity Risk Assessment")

            c1, c2, c3 = st.columns(3)
            with c1:
                seatbelt_worn = st.selectbox(
                    "Seatbelt Worn",
                    options=["Yes", "No"],
                    index=0,
                    help="Whether the driver was wearing a seatbelt at the time of the stop.",
                )
            with c2:
                alcohol = st.selectbox("Alcohol", options=["No", "Yes"], index=0)
            with c3:
                work_zone = st.selectbox("Work Zone", options=["No", "Yes"], index=0)

            hour = st.slider("Hour of Stop (0–23)", min_value=0, max_value=23, value=14)

            c4, c5 = st.columns(2)
            with c4:
                day_label = st.selectbox("Day of Week", options=[d[0] for d in DAY_OPTIONS], index=2)
                day_int = dict(DAY_OPTIONS)[day_label]
            with c5:
                sub_agency = st.selectbox(
                    "Police District",
                    options=subagency_options,
                    index=0,
                )

            c6, c7, c8 = st.columns(3)
            with c6:
                color = st.selectbox(
                    "Vehicle Color",
                    options=color_options,
                    index=color_options.index("BLACK") if "BLACK" in color_options else 0,
                )
            with c7:
                year = st.number_input("Vehicle Year", min_value=1950, max_value=2026, value=2018, step=1)
            with c8:
                state = st.selectbox(
                    "State",
                    options=state_options,
                    index=state_options.index("MD") if "MD" in state_options else 0,
                )

            with st.expander("Commercial / HAZMAT Flags"):
                is_heavy_default = effective_visual_class in {"truck", "bus"}
                prev_heavy = st.session_state.get("prev_is_heavy_visual")
                if "comm_veh_select" not in st.session_state or prev_heavy != is_heavy_default:
                    st.session_state["comm_veh_select"] = "Yes" if is_heavy_default else "No"
                    st.session_state["prev_is_heavy_visual"] = is_heavy_default
                comm_veh = st.selectbox(
                    "Commercial Vehicle",
                    options=["No", "Yes"],
                    key="comm_veh_select",
                )
                hazmat = st.selectbox(
                    "HAZMAT",
                    options=["No", "Yes"],
                    index=0,
                    key="hazmat_select",
                )

            # Montgomery County schema: Belts='Yes' indicates seatbelt violation (unrestrained)
            belts_violation_flag = "No" if seatbelt_worn == "Yes" else "Yes"

            user_context: Dict[str, Any] = {
                "Belts": belts_violation_flag,
                "Alcohol": alcohol,
                "Work Zone": work_zone,
                "Hour": hour,
                "DayOfWeek": day_int,
                "SubAgency": sub_agency,
                "Color": color,
                "Year": int(year),
                "State": state,
                "Commercial Vehicle": comm_veh,
                "HAZMAT": hazmat,
            }

            current_input_signature = {
                "visual_class": effective_visual_class,
                "user_context": dict(user_context),
            }

            predict_clicked = st.button(
                "⚡ Assess Accident Severity",
                type="primary",
                use_container_width=True,
            )

        # Compute fresh prediction on first load or when button is clicked;
        # otherwise keep last assessed snapshot and clearly flag stale inputs.
        needs_initial_run = "last_sev_result" not in st.session_state
        if needs_initial_run or predict_clicked:
            fresh_result = bridge_vision_to_tabular(
                predicted_class=effective_visual_class,
                user_context=user_context,
                models_dir=MODELS_DIR,
            )
            st.session_state["last_sev_result"] = fresh_result
            st.session_state["last_sev_signature"] = current_input_signature
            st.session_state["last_sev_seatbelt_worn"] = seatbelt_worn
            st.session_state["last_sev_timestamp"] = datetime.now().isoformat(
                timespec="seconds"
            )

        sev_result = st.session_state["last_sev_result"]
        inputs_dirty = st.session_state["last_sev_signature"] != current_input_signature
        live_bridge_info = {
            "visual_class": effective_visual_class,
            **_get_visual_mapping(effective_visual_class),
        }

        # --- MIDDLE COLUMN: 2. CITATION MAPPING ---
        with col_bridge:
            st.subheader("2. Citation Mapping")
            override_tag = (
                ' <span style="background:#f59e0b;color:#fff;padding:0.12rem 0.45rem;'
                'border-radius:6px;font-size:0.74rem;font-weight:700;">OVERRIDDEN</span>'
                if manual_override_used
                else ""
            )
            st.markdown(
                f"""
                <div class="bridge-card">
                    <div class="bridge-title">Automated Citation Record{override_tag}</div>
                    <p style="margin:0.35rem 0;"><strong>Detected Violation:</strong> <code>{live_bridge_info['visual_class']}</code></p>
                    <p style="margin:0.35rem 0;"><strong>Enforcement Action:</strong> <code>{live_bridge_info['Violation Type']}</code></p>
                    <p style="margin:0.35rem 0;"><strong>Vehicle Category:</strong> <code>{live_bridge_info['VehicleType']}</code></p>
                    <p style="margin:0.35rem 0;"><strong>Statute Charge:</strong> <code>{live_bridge_info['Charge']}</code></p>
                    <p style="margin:0.45rem 0 0 0;"><strong>Violation Description:</strong><br/>
                    <span style="font-size:0.89rem; color:#1e293b;">{live_bridge_info['Description']}</span></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "ℹ️ The Tabular ANN consumes **Enforcement Action** (`Violation Type`) and "
                "**Vehicle Category** (`VehicleType`) from this mapping. Statute `Charge` and "
                "`Description` text are excluded from the 159-feature schema."
            )

        # --- RIGHT COLUMN OUTPUT DISPLAY ---
        with col_tab:
            if inputs_dirty:
                st.warning(
                    "⚠️ **Inputs changed since last assessment.** Click "
                    "**⚡ Assess Accident Severity** above to refresh the severity prediction "
                    "for the current Part 1 / Part 2 / Section 3 settings."
                )

            pred_id = sev_result["predicted_class_id"]
            pred_label = sev_result["predicted_label"]
            probs = sev_result["class_probabilities"]
            style = RISK_STYLES[pred_id]
            op_risk = compute_operational_risk(probs)
            assessed_sig = st.session_state["last_sev_signature"]
            assessed_bridge = sev_result["bridge_summary"]
            assessed_ts = st.session_state["last_sev_timestamp"]
            assessed_seatbelt = st.session_state["last_sev_seatbelt_worn"]
            stale_tag = (
                ' <span style="background:#f59e0b;color:#fff;padding:0.12rem 0.5rem;'
                'border-radius:999px;font-size:0.70rem;font-weight:800;margin-left:0.35rem;">'
                'STALE — REFRESH</span>'
                if inputs_dirty
                else ""
            )

            st.markdown(
                f"""
                <div class="risk-card" style="background:{style['bg']}; border-left: 6px solid {style['border']}; color:{style['text']}; opacity:{'0.78' if inputs_dirty else '1.0'};">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.35rem;">
                        <span style="font-size:0.78rem; font-weight:700; letter-spacing:0.05em; opacity:0.9;">
                            {style['icon']} PREDICTED OUTCOME{stale_tag}
                        </span>
                        <span style="background:{op_risk['badge_bg']}; color:{op_risk['badge_text']}; padding:0.18rem 0.6rem; border-radius:999px; font-size:0.76rem; font-weight:800; letter-spacing:0.04em;">
                            {op_risk['icon']} {op_risk['tier'].upper()}
                        </span>
                    </div>
                    <div style="font-size:1.3rem; font-weight:800; margin-top:0.2rem;">
                        {pred_label} ({probs[pred_label] * 100:.2f}%)
                    </div>
                    <div style="font-size:0.83rem; margin-top:0.25rem; opacity:0.92;">
                        <strong>Combined Crash Risk:</strong> {op_risk['p_crash'] * 100:.1f}%
                        (Severe Injury/Fatal: {op_risk['p_severe'] * 100:.1f}%)
                    </div>
                    <div style="font-size:0.74rem; margin-top:0.25rem; opacity:0.78;">
                        Assessed: <code>{assessed_ts}</code> · Class: <code>{assessed_bridge['visual_class']}</code> · Model: <code>{DEFAULT_ANN_MODEL_FILENAME}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            sev_labels = list(probs.keys())
            sev_vals = list(probs.values())
            sev_colors = ["#10b981", "#f59e0b", "#ef4444", "#7f1d1d"]
            fig_sev = render_horizontal_bar(
                sev_labels,
                sev_vals,
                title="Accident Severity Risk Distribution",
                colors=sev_colors,
                figsize=(5.2, 2.1),
            )
            st.pyplot(fig_sev, clear_figure=True)

            # JSON export payload (aligned to the assessed snapshot)
            export_payload = {
                "timestamp": assessed_ts,
                "model_version": {
                    "ann_model": DEFAULT_ANN_MODEL_FILENAME,
                    "preprocessor": DEFAULT_PREPROCESSOR_FILENAME,
                },
                "input_mode": source_mode,
                "region_mode": region_mode,
                "source_name": active_source_name,
                "violation_detection": {
                    "predicted_class": detected_class,
                    "effective_class_used": assessed_bridge["visual_class"],
                    "manual_override_used": manual_override_used,
                    "confidence": round(confidence, 6),
                    "top5": vision_out["top5"],
                    **(
                        {"video_timeline": video_timeline}
                        if video_timeline is not None
                        else {}
                    ),
                },
                "citation_mapping": assessed_bridge,
                "stop_context": {**assessed_sig["user_context"], "Seatbelt Worn": assessed_seatbelt},
                "severity_assessment": {
                    "predicted_class_id": pred_id,
                    "predicted_label": pred_label,
                    "class_probabilities": probs,
                    "combined_crash_risk": round(op_risk["p_crash"], 6),
                    "severe_injury_fatal_risk": round(op_risk["p_severe"], 6),
                    "operational_risk_tier": op_risk["tier"],
                },
            }
            st.download_button(
                label="📥 Download Assessment Summary (JSON)",
                data=json.dumps(export_payload, indent=2),
                file_name=f"severity_assessment_{assessed_bridge['visual_class']}.json",
                mime="application/json",
                use_container_width=True,
                disabled=inputs_dirty,
            )

    # =========================================================================
    # TAB 2: CONTROLLED EXPERIMENTS & EVALUATION METRICS
    # =========================================================================
    with tab2:
        st.subheader("Headline Capstone Performance KPIs")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-value">93.50%</div>'
                '<div class="kpi-label">Part 1 ResNet-18 Test Accuracy<br/>(23 Classes · 6,554 Cropped Samples)</div></div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-value">0.9396</div>'
                '<div class="kpi-label">Part 1 Test Macro F1<br/>(1.0000 F1 on red_light &amp; stop_sign)</div></div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-value">90.70%</div>'
                '<div class="kpi-label">Part 2 Tabular ANN Test Accuracy<br/>(150,000 Stratified Records · 159 Features)</div></div>',
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-value">0.4033</div>'
                '<div class="kpi-label">Part 2 Test Macro F1<br/>(Weighted F1: 0.9067 · Loss: 0.3570)</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        tcol1, tcol2 = st.columns(2, gap="large")

        with tcol1:
            st.markdown("### Part 1 — Controlled Vision Experiments (ResNet-18)")
            p1_table = pd.DataFrame(
                [
                    {
                        "Experiment": "Exp 1: Feature Extraction (Frozen Backbone)",
                        "Trainable Params": "fc head only",
                        "Best Val Epoch": 10,
                        "Best Val Loss": 0.9828,
                        "Best Val Acc": "66.84%",
                        "Test Acc / Macro F1": "Not selected",
                    },
                    {
                        "Experiment": "Exp 2: Partial Fine-Tuning (layer4 + fc)",
                        "Trainable Params": "layer4 + fc",
                        "Best Val Epoch": 11,
                        "Best Val Loss": 0.1883,
                        "Best Val Acc": "94.30%",
                        "Test Acc / Macro F1": "93.50% / 0.9396",
                    },
                ]
            )
            st.dataframe(p1_table, use_container_width=True, hide_index=True)

        with tcol2:
            st.markdown("### Part 2 — Controlled Tabular ANN Experiments")
            p2_table = pd.DataFrame(
                [
                    {
                        "Model": "Model 1: Baseline ANN (Unregularized, 25 ep)",
                        "Best Val Epoch": "9 (unrestored)",
                        "Val Loss": 0.4633,
                        "Val Acc": "88.31%",
                        "Val Macro F1": 0.3916,
                        "Val Weighted F1": 0.8945,
                    },
                    {
                        "Model": "Model 2: Improved ANN (L2 + Dropout + Callbacks)",
                        "Best Val Epoch": "32 (restored)",
                        "Val Loss": 0.3558,
                        "Val Acc": "90.48%",
                        "Val Macro F1": 0.3743,
                        "Val Weighted F1": 0.9036,
                    },
                    {
                        "Model": "Model 2 on Untouched Test Set (22,500 rows)",
                        "Best Val Epoch": "Restored ep 32",
                        "Val Loss": 0.3570,
                        "Val Acc": "90.70%",
                        "Val Macro F1": 0.4033,
                        "Val Weighted F1": 0.9067,
                    },
                ]
            )
            st.dataframe(p2_table, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### Saved 300 DPI Evaluation Plots")

        st.markdown("#### Part 1: ResNet-18 Computer Vision Diagnostics")
        p1_img1, p1_img2 = st.columns(2)
        with p1_img1:
            st.image(
                str(ASSETS_DIR / "part1_learning_curves.png"),
                caption="Part 1 Learning Curves — Feature Extraction vs. Partial Fine-Tuning",
                use_container_width=True,
            )
        with p1_img2:
            st.image(
                str(ASSETS_DIR / "part1_confusion_matrix.png"),
                caption="Part 1 Untouched Test Confusion Matrix (984 Samples, 23 Classes, Macro F1 = 0.9396)",
                use_container_width=True,
            )

        st.markdown("#### Part 2: Tabular ANN Diagnostics & EDA")
        st.image(
            str(ASSETS_DIR / "eda_class_distribution.png"),
            caption="Part 2 EDA — Full Dataset (1,315,032 rows) vs. 150,000 Stratified Sample Class Imbalance",
            use_container_width=True,
        )
        p2_img1, p2_img2 = st.columns(2)
        with p2_img1:
            st.image(
                str(ASSETS_DIR / "part2_learning_curves.png"),
                caption="Part 2 Learning Curves — Baseline Overfitting vs. Regularized ANN Convergence",
                use_container_width=True,
            )
        with p2_img2:
            st.image(
                str(ASSETS_DIR / "part2_confusion_matrix.png"),
                caption="Part 2 Untouched Test Confusion Matrix — Raw Counts & Row-Normalized Recall (%)",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
