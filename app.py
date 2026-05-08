"""
=============================================================================
PLANT DISEASE CLASSIFICATION — STREAMLIT WEB APP (Part 5)
=============================================================================
Loads Custom CNN + MobileNetV2, ensembles predictions via soft voting,
and displays results with confidence breakdown and treatment tips.

Run with:
    streamlit run app.py

Install dependencies:
    pip install streamlit tensorflow pillow numpy matplotlib plotly
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
import tensorflow as tf
from tensorflow import keras
import time

# =============================================================================
# PAGE CONFIG  (must be the very first Streamlit call)
# =============================================================================

st.set_page_config(
    page_title="🌿 PlantMD — Plant Disease Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS — botanical / earthy dark-green theme
# =============================================================================

st.markdown("""
<style>
  /* ---- Google Fonts ---- */
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

  /* ---- Root palette ---- */
  :root {
    --green-dark   : #1a2e1a;
    --green-mid    : #2d5a27;
    --green-bright : #4caf50;
    --green-light  : #a5d6a7;
    --cream        : #f5f0e8;
    --amber        : #ffb300;
    --red-soft     : #ef5350;
    --card-bg      : rgba(255,255,255,0.04);
    --border       : rgba(76,175,80,0.25);
  }

  /* ---- Global ---- */
  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0e1a0e;
    color: #dce8dc;
  }

  /* ---- Hero header ---- */
  .hero {
    background: linear-gradient(135deg, #1a2e1a 0%, #2d5a27 60%, #1b4332 100%);
    border-radius: 18px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    border: 1px solid var(--border);
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: "🌿";
    position: absolute;
    right: 2rem;
    top: 1rem;
    font-size: 6rem;
    opacity: 0.12;
  }
  .hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    color: var(--green-light);
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
  }
  .hero p {
    font-size: 1.05rem;
    color: #9ac89a;
    margin: 0;
    font-weight: 300;
  }

  /* ---- Cards ---- */
  .card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
  }
  .card-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.2rem;
    color: var(--green-light);
    margin-bottom: 0.8rem;
  }

  /* ---- Result badge ---- */
  .result-badge {
    background: linear-gradient(135deg, #1b4332, #2d6a4f);
    border: 2px solid var(--green-bright);
    border-radius: 14px;
    padding: 1.6rem 2rem;
    text-align: center;
    margin: 1rem 0;
  }
  .result-badge .plant  { font-size: 0.85rem; color: #9ac89a; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 4px; }
  .result-badge .disease{ font-family: 'DM Serif Display', serif; font-size: 2rem; color: #ffffff; margin-bottom: 6px; line-height: 1.2; }
  .result-badge .conf   { font-size: 1.1rem; color: var(--green-bright); font-weight: 600; }

  /* ---- Metric tiles ---- */
  .metric-row { display: flex; gap: 1rem; margin: 1rem 0; flex-wrap: wrap; }
  .metric-tile {
    flex: 1; min-width: 100px;
    background: rgba(76,175,80,0.08);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    text-align: center;
  }
  .metric-tile .label { font-size: 0.75rem; color: #9ac89a; text-transform: uppercase; letter-spacing: 0.5px; }
  .metric-tile .value { font-size: 1.5rem; font-weight: 700; color: var(--green-bright); margin-top: 2px; }

  /* ---- Model pills ---- */
  .model-pills { display: flex; gap: 0.6rem; margin-top: 0.5rem; flex-wrap: wrap; }
  .pill {
    padding: 3px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 500;
    border: 1px solid;
  }
  .pill-cnn       { color: #80cbc4; border-color: #80cbc4; background: rgba(128,203,196,0.08); }
  .pill-mobile    { color: #ce93d8; border-color: #ce93d8; background: rgba(206,147,216,0.08); }
  .pill-ensemble  { color: var(--green-bright); border-color: var(--green-bright); background: rgba(76,175,80,0.1); }

  /* ---- Upload zone ---- */
  [data-testid="stFileUploader"] > label { font-size: 0.9rem; color: #9ac89a; }
  [data-testid="stFileUploader"] section {
    border: 2px dashed var(--border) !important;
    background: rgba(76,175,80,0.04) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
  }

  /* ---- Sidebar ---- */
  [data-testid="stSidebar"] {
    background: #111f11 !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] h2 { color: var(--green-light); }

  /* ---- Progress bar ---- */
  .stProgress > div > div { background-color: var(--green-bright) !important; }

  /* ---- Alert ---- */
  .stAlert { border-radius: 10px; }

  /* ---- Spinner ---- */
  .stSpinner > div { border-top-color: var(--green-bright) !important; }

  /* ---- Divider ---- */
  hr { border-color: var(--border); }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# CONSTANTS & DISEASE INFO DATABASE
# =============================================================================

IMG_SIZE = (224, 224)

# Concise treatment tips shown in the UI (subset — expand as needed)
DISEASE_INFO = {
    "healthy": {
        "emoji": "✅",
        "status": "Healthy",
        "tip": "No action needed. Keep up with regular watering, fertilisation, and monitoring.",
        "severity": "none",
    },
    "bacterial_spot": {
        "emoji": "🦠",
        "status": "Bacterial Spot",
        "tip": "Apply copper-based bactericides. Remove and destroy infected leaves. Avoid overhead watering.",
        "severity": "moderate",
    },
    "early_blight": {
        "emoji": "🍂",
        "status": "Early Blight",
        "tip": "Remove infected leaves immediately. Apply fungicides (chlorothalonil/mancozeb). Ensure good air circulation.",
        "severity": "moderate",
    },
    "late_blight": {
        "emoji": "☠️",
        "status": "Late Blight",
        "tip": "Apply fungicides (metalaxyl/mancozeb) immediately. Remove all infected plant material. Avoid wetting leaves.",
        "severity": "high",
    },
    "leaf_mold": {
        "emoji": "🍃",
        "status": "Leaf Mold",
        "tip": "Improve air circulation. Apply fungicides. Reduce humidity in greenhouse environments.",
        "severity": "moderate",
    },
    "powdery_mildew": {
        "emoji": "🌫️",
        "status": "Powdery Mildew",
        "tip": "Apply sulphur or potassium bicarbonate sprays. Prune for airflow. Avoid excess nitrogen fertiliser.",
        "severity": "moderate",
    },
}

SEVERITY_COLORS = {
    "none"    : "#4caf50",
    "low"     : "#8bc34a",
    "moderate": "#ffb300",
    "high"    : "#ef5350",
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_disease_info(class_name: str) -> dict:
    """Return disease metadata for a predicted class name."""
    lower = class_name.lower()
    for key, info in DISEASE_INFO.items():
        if key in lower:
            return info
    # Default fallback
    is_healthy = "healthy" in lower
    return {
        "emoji"   : "✅" if is_healthy else "⚠️",
        "status"  : "Healthy" if is_healthy else "Diseased",
        "tip"     : "Consult your local agricultural extension office for treatment guidance.",
        "severity": "none" if is_healthy else "moderate",
    }

def format_class_name(raw: str) -> tuple[str, str]:
    """
    Split 'Apple___Black_rot' → ('Apple', 'Black Rot')
    Returns (plant_name, disease_name).
    """
    parts = raw.split("___")
    plant   = parts[0].replace("_", " ").title() if len(parts) > 0 else raw
    disease = parts[1].replace("_", " ").title() if len(parts) > 1 else "Unknown"
    return plant, disease

def preprocess_image_for_cnn(img: Image.Image) -> np.ndarray:
    """
    Preprocess PIL image for the Custom CNN.
    Output: (1, 224, 224, 3) float32 in [0, 1].
    """
    img = img.resize(IMG_SIZE, Image.LANCZOS).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def preprocess_image_for_mobilenet(img: Image.Image) -> np.ndarray:
    """
    Preprocess PIL image for MobileNetV2.
    Output: (1, 224, 224, 3) float32 in [-1, 1].
    """
    img = img.resize(IMG_SIZE, Image.LANCZOS).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# =============================================================================
# MODEL LOADING  (cached — loaded once per session)
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_models(cnn_path: str, mobilenet_path: str):
    """Load and cache both Keras models from disk."""
    cnn_model       = keras.models.load_model(cnn_path)
    mobilenet_model = keras.models.load_model(mobilenet_path)
    return cnn_model, mobilenet_model

@st.cache_data(show_spinner=False)
def load_class_indices(path: str) -> dict:
    """Load class index mapping and return idx→class dict."""
    with open(path) as f:
        class_indices = json.load(f)
    return {int(v): k for k, v in class_indices.items()}


def run_ensemble(img: Image.Image, cnn_model, mobilenet_model, idx_to_class: dict):
    """
    Run soft-voting ensemble inference on a single PIL image.

    Returns
    -------
    result : dict with keys:
        - predicted_class  : str  (raw class name)
        - plant_name       : str
        - disease_name     : str
        - ensemble_conf    : float (0-1)
        - cnn_proba        : np.ndarray (num_classes,)
        - mobile_proba     : np.ndarray (num_classes,)
        - ensemble_proba   : np.ndarray (num_classes,)
        - top5             : list of (class_name, confidence) tuples
    """
    # --- Preprocess ---
    cnn_input    = preprocess_image_for_cnn(img)
    mobile_input = preprocess_image_for_mobilenet(img)

    # --- Individual model predictions ---
    cnn_proba    = cnn_model.predict(cnn_input,    verbose=0)[0]
    mobile_proba = mobilenet_model.predict(mobile_input, verbose=0)[0]

    # --- Soft vote (unweighted average) ---
    ensemble_proba = (cnn_proba + mobile_proba) / 2.0

    # --- Top prediction ---
    pred_idx       = int(np.argmax(ensemble_proba))
    predicted_class = idx_to_class[pred_idx]
    ensemble_conf  = float(ensemble_proba[pred_idx])

    # --- Top-5 ---
    top5_idx  = np.argsort(ensemble_proba)[::-1][:5]
    top5      = [(idx_to_class[i], float(ensemble_proba[i])) for i in top5_idx]

    plant, disease = format_class_name(predicted_class)

    return {
        "predicted_class" : predicted_class,
        "plant_name"      : plant,
        "disease_name"    : disease,
        "ensemble_conf"   : ensemble_conf,
        "cnn_proba"       : cnn_proba,
        "mobile_proba"    : mobile_proba,
        "ensemble_proba"  : ensemble_proba,
        "top5"            : top5,
        "pred_idx"        : pred_idx,
    }


# =============================================================================
# PLOTLY CHARTS
# =============================================================================

def make_top5_bar(top5: list) -> go.Figure:
    """Horizontal bar chart of top-5 predictions."""
    names  = [format_class_name(c)[1] for c, _ in reversed(top5)]
    confs  = [round(p * 100, 2) for _, p in reversed(top5)]
    colors = ["#4caf50" if i == len(top5) - 1 else "#2d5a27" for i in range(len(top5))]

    fig = go.Figure(go.Bar(
        x=confs, y=names, orientation='h',
        marker_color=colors, text=[f"{c:.2f}%" for c in confs],
        textposition='outside', cliponaxis=False,
    ))
    fig.update_layout(
        title="Top-5 Predictions",
        xaxis_title="Confidence (%)", yaxis_title="",
        xaxis_range=[0, 110],
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#dce8dc', family='DM Sans'),
        title_font=dict(size=14, color='#a5d6a7'),
        height=300, margin=dict(l=10, r=30, t=40, b=20),
    )
    fig.update_xaxes(showgrid=True, gridcolor='rgba(76,175,80,0.15)', ticksuffix="%")
    fig.update_yaxes(showgrid=False)
    return fig

def make_model_comparison_radar(cnn_conf: float, mobile_conf: float, ensemble_conf: float) -> go.Figure:
    """Gauge-style comparison of three model confidences."""
    categories = ["Custom CNN", "MobileNetV2", "Ensemble"]
    values     = [cnn_conf * 100, mobile_conf * 100, ensemble_conf * 100]

    fig = go.Figure(go.Bar(
        x=categories, y=values,
        marker_color=["#80cbc4", "#ce93d8", "#4caf50"],
        text=[f"{v:.2f}%" for v in values],
        textposition='outside',
        width=0.45,
    ))
    fig.update_layout(
        title="Model Confidence Comparison",
        yaxis_title="Confidence (%)", yaxis_range=[0, 115],
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#dce8dc', family='DM Sans'),
        title_font=dict(size=14, color='#a5d6a7'),
        height=280, margin=dict(l=10, r=10, t=40, b=20),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='rgba(76,175,80,0.15)', ticksuffix="%")
    return fig


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("## 🌿 PlantMD")
    st.markdown("---")

    st.markdown("#### Model Paths")
    cnn_path       = st.text_input("Custom CNN (.keras)", value="models/custom_cnn.keras")
    mobilenet_path = st.text_input("MobileNetV2 (.keras)", value="models/mobilenetv2_finetuned.keras")
    class_idx_path = st.text_input("Class Indices (.json)", value="models/class_indices.json")

    st.markdown("---")
    st.markdown("#### About")
    st.markdown("""
**PlantMD** uses a soft-voting ensemble of:
- 🟦 Custom CNN — 96% accuracy
- 🟣 MobileNetV2 — 97% accuracy

**38 disease classes** across 14 crop species.
    """)
    st.markdown("---")
    st.caption("Plant Disease Dataset · Kaggle · 87k images")


# =============================================================================
# MAIN LAYOUT
# =============================================================================

# --- Hero banner ---
st.markdown("""
<div class="hero">
  <h1>🌿 PlantMD</h1>
  <p>Upload a plant leaf image · Our ensemble AI diagnoses diseases instantly</p>
</div>
""", unsafe_allow_html=True)

# --- Load models ---
models_loaded = False
try:
    with st.spinner("🔄 Loading AI models …"):
        cnn_model, mobilenet_model = load_models(cnn_path, mobilenet_path)
        idx_to_class               = load_class_indices(class_idx_path)
    models_loaded = True

    col_status1, col_status2, col_status3 = st.columns(3)
    with col_status1:
        st.success("✅ Custom CNN ready")
    with col_status2:
        st.success("✅ MobileNetV2 ready")
    with col_status3:
        st.success(f"✅ {len(idx_to_class)} classes loaded")

except FileNotFoundError as e:
    st.error(f"❌ Model file not found: {e}")
    st.info("Update the model paths in the sidebar ↗ and ensure your .keras files exist.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.stop()

st.markdown("---")

# --- Upload ---
st.markdown("### 📤 Upload Leaf Image")
uploaded_file = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG, WebP",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

# =============================================================================
# INFERENCE & RESULTS
# =============================================================================

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    col_img, col_result = st.columns([1, 1.4], gap="large")

    # ---- Left column: uploaded image ----
    with col_img:
        st.markdown('<div class="card"><div class="card-title">📷 Uploaded Image</div>', unsafe_allow_html=True)
        st.image(img, use_container_width=True, caption=uploaded_file.name)
        st.markdown(f"""
        <div class="metric-row">
          <div class="metric-tile">
            <div class="label">Width</div>
            <div class="value">{img.width}px</div>
          </div>
          <div class="metric-tile">
            <div class="label">Height</div>
            <div class="value">{img.height}px</div>
          </div>
          <div class="metric-tile">
            <div class="label">Mode</div>
            <div class="value">{img.mode}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Right column: results ----
    with col_result:
        with st.spinner("🔬 Running ensemble inference …"):
            t0     = time.time()
            result = run_ensemble(img, cnn_model, mobilenet_model, idx_to_class)
            elapsed = time.time() - t0

        info         = get_disease_info(result["predicted_class"])
        severity_col = SEVERITY_COLORS.get(info["severity"], "#4caf50")

        # --- Result badge ---
        st.markdown(f"""
        <div class="result-badge">
          <div class="plant">{result['plant_name']} &nbsp;·&nbsp; {info['emoji']}</div>
          <div class="disease">{result['disease_name']}</div>
          <div class="conf">Ensemble confidence: {result['ensemble_conf']:.2%}</div>
        </div>
        """, unsafe_allow_html=True)

        # --- Per-model confidence metric tiles ---
        cnn_conf    = float(result['cnn_proba'][result['pred_idx']])
        mobile_conf = float(result['mobile_proba'][result['pred_idx']])

        st.markdown(f"""
        <div class="metric-row">
          <div class="metric-tile">
            <div class="label">Custom CNN</div>
            <div class="value" style="color:#80cbc4">{cnn_conf:.2%}</div>
          </div>
          <div class="metric-tile">
            <div class="label">MobileNetV2</div>
            <div class="value" style="color:#ce93d8">{mobile_conf:.2%}</div>
          </div>
          <div class="metric-tile">
            <div class="label">Inference</div>
            <div class="value">{elapsed:.2f}s</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # --- Model pills ---
        st.markdown("""
        <div class="model-pills">
          <span class="pill pill-cnn">Custom CNN</span>
          <span style="color:#9ac89a;line-height:24px">+</span>
          <span class="pill pill-mobile">MobileNetV2</span>
          <span style="color:#9ac89a;line-height:24px">=</span>
          <span class="pill pill-ensemble">Soft Vote Ensemble</span>
        </div>
        """, unsafe_allow_html=True)

        # --- Treatment tip ---
        st.markdown("---")
        severity_label = info["severity"].capitalize()
        st.markdown(f"""
        <div class="card">
          <div class="card-title">💊 Treatment Recommendation</div>
          <p style="color:#dce8dc;margin:0 0 8px 0">{info['tip']}</p>
          <span style="background:{severity_col}22;color:{severity_col};border:1px solid {severity_col};
                       border-radius:12px;padding:2px 10px;font-size:0.8rem;">
            Severity: {severity_label}
          </span>
        </div>
        """, unsafe_allow_html=True)

    # ---- Charts row ----
    st.markdown("### 📊 Detailed Analysis")
    col_chart1, col_chart2 = st.columns(2, gap="large")

    with col_chart1:
        st.plotly_chart(
            make_top5_bar(result["top5"]),
            use_container_width=True, config={"displayModeBar": False}
        )

    with col_chart2:
        st.plotly_chart(
            make_model_comparison_radar(cnn_conf, mobile_conf, result["ensemble_conf"]),
            use_container_width=True, config={"displayModeBar": False}
        )

    # ---- Raw probabilities expander ----
    with st.expander("🔢 Full probability distribution (all 38 classes)"):
        proba_data = {
            "Class"            : [idx_to_class[i] for i in range(len(idx_to_class))],
            "CNN (%)"          : (result["cnn_proba"] * 100).round(4).tolist(),
            "MobileNetV2 (%)": (result["mobile_proba"] * 100).round(4).tolist(),
            "Ensemble (%)"     : (result["ensemble_proba"] * 100).round(4).tolist(),
        }
        import pandas as pd
        df = pd.DataFrame(proba_data).sort_values("Ensemble (%)", ascending=False)
        st.dataframe(df, use_container_width=True, height=300)

else:
    # --- Empty state ---
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#9ac89a;">
      <div style="font-size:5rem;margin-bottom:1rem;">🍃</div>
      <h3 style="color:#a5d6a7;font-family:'DM Serif Display',serif;">
        Upload a leaf image to begin
      </h3>
      <p style="font-size:0.95rem;max-width:400px;margin:0 auto;">
        Supports tomato, potato, apple, corn, grape, and 10 other crops across 38 disease categories.
      </p>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#5a7a5a;font-size:0.8rem;padding:0.5rem 0;">
  PlantMD · Ensemble of Custom CNN + MobileNetV2 · 38-class Plant Disease Classifier
</div>
""", unsafe_allow_html=True)
