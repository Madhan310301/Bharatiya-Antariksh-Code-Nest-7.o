"""SatBridge — Interactive Cross-Modal Satellite Image Retrieval Demo.

A production-grade Streamlit application for the ISRO BAH 2026 Challenge 11.
Enables interactive SAR ↔ Optical cross-modal retrieval with live t-SNE
visualization, metrics dashboards, and a polished dark-space UI.

Run with::

    streamlit run ml/app.py

Author: Team SatBridge | ISRO BAH 2026 — Challenge 11
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so `ml.*` imports work when running
# via `streamlit run ml/app.py` from the project root.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ml.dataset import (
    IMAGE_SIZE,
    OPTICAL_MEAN,
    OPTICAL_STD,
    SAR_MEAN,
    SAR_STD,
    SAROpticalPairDataset,
    _load_optical_image,
    _load_sar_image,
)
from ml.model_factory import create_model

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SatBridge — Cross-Modal Satellite Retrieval | BAH 2026",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — deep-space dark theme with glassmorphism & star field
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* ── Import font ────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root variables ─────────────────────────────────────────────────── */
:root {
    --bg-primary: #0a0a1a;
    --bg-card: #12122a;
    --accent: #00d4ff;
    --accent-sar: #ff6b35;
    --accent-green: #00e676;
    --accent-yellow: #ffd740;
    --accent-red: #ff5252;
    --text-primary: #e8eaf6;
    --text-secondary: #9fa8da;
    --border-glow: rgba(0, 212, 255, 0.25);
    --glass-bg: rgba(18, 18, 42, 0.75);
    --glass-border: rgba(0, 212, 255, 0.15);
}

/* ── Star field background ──────────────────────────────────────────── */
@keyframes twinkle {
    0%, 100% { opacity: 0.3; }
    50% { opacity: 1; }
}
@keyframes drift {
    0% { transform: translateY(0px); }
    100% { transform: translateY(-2000px); }
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 200%;
    background:
        radial-gradient(1px 1px at 10% 20%, rgba(255,255,255,0.8), transparent),
        radial-gradient(1px 1px at 25% 45%, rgba(255,255,255,0.6), transparent),
        radial-gradient(1.5px 1.5px at 40% 15%, rgba(0,212,255,0.7), transparent),
        radial-gradient(1px 1px at 55% 70%, rgba(255,255,255,0.5), transparent),
        radial-gradient(1px 1px at 70% 35%, rgba(255,255,255,0.7), transparent),
        radial-gradient(1.5px 1.5px at 85% 55%, rgba(255,107,53,0.5), transparent),
        radial-gradient(1px 1px at 15% 80%, rgba(255,255,255,0.4), transparent),
        radial-gradient(1px 1px at 30% 60%, rgba(0,212,255,0.4), transparent),
        radial-gradient(1px 1px at 60% 25%, rgba(255,255,255,0.6), transparent),
        radial-gradient(1px 1px at 80% 80%, rgba(255,255,255,0.5), transparent),
        radial-gradient(1.5px 1.5px at 95% 10%, rgba(0,230,118,0.4), transparent),
        radial-gradient(1px 1px at 5% 50%, rgba(255,255,255,0.7), transparent),
        radial-gradient(1px 1px at 45% 90%, rgba(255,255,255,0.3), transparent),
        radial-gradient(1px 1px at 90% 40%, rgba(255,255,255,0.6), transparent),
        radial-gradient(1px 1px at 50% 5%, rgba(0,212,255,0.5), transparent);
    animation: drift 120s linear infinite;
    pointer-events: none;
    z-index: 0;
}

/* ── Global dark styling ────────────────────────────────────────────── */
.stApp {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}

/* Make all text elements readable on dark bg */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp span, .stApp label, .stApp div {
    color: var(--text-primary) !important;
}

/* ── Sidebar styling ────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d24 0%, #12122a 50%, #0a0a1a 100%) !important;
    border-right: 1px solid var(--glass-border) !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] label {
    color: var(--text-secondary) !important;
}

/* ── Shimmer gradient header ────────────────────────────────────────── */
@keyframes shimmer {
    0% { background-position: -200% center; }
    100% { background-position: 200% center; }
}

.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(
        90deg,
        var(--accent) 0%,
        #7c4dff 25%,
        var(--accent-sar) 50%,
        #7c4dff 75%,
        var(--accent) 100%
    );
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 4s linear infinite;
    margin-bottom: 0.2rem;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 1.15rem;
    color: var(--text-secondary) !important;
    font-weight: 400;
    margin-bottom: 2rem;
    letter-spacing: 0.02em;
}

/* ── Glassmorphism card ─────────────────────────────────────────────── */
.glass-card {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), inset 0 0 0 1px rgba(255,255,255,0.03);
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(0, 212, 255, 0.35);
    box-shadow: 0 8px 32px rgba(0, 212, 255, 0.1), inset 0 0 0 1px rgba(255,255,255,0.05);
}

/* ── Feature card (hero section) ────────────────────────────────────── */
.feature-card {
    background: var(--glass-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 1.8rem 1.5rem;
    text-align: center;
    transition: transform 0.3s ease, border-color 0.3s ease, box-shadow 0.3s ease;
    height: 100%;
}
.feature-card:hover {
    transform: translateY(-4px);
    border-color: var(--accent);
    box-shadow: 0 12px 40px rgba(0, 212, 255, 0.15);
}
.feature-icon {
    font-size: 2.5rem;
    margin-bottom: 0.8rem;
    display: block;
}
.feature-title {
    font-size: 1.1rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    color: var(--accent) !important;
    -webkit-text-fill-color: var(--accent) !important;
}
.feature-desc {
    font-size: 0.88rem;
    color: var(--text-secondary) !important;
    -webkit-text-fill-color: var(--text-secondary) !important;
    line-height: 1.5;
}

/* ── Badges ─────────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.badge-sar {
    background: rgba(255, 107, 53, 0.2);
    color: var(--accent-sar);
    border: 1px solid rgba(255, 107, 53, 0.4);
}
.badge-optical {
    background: rgba(0, 212, 255, 0.2);
    color: var(--accent);
    border: 1px solid rgba(0, 212, 255, 0.4);
}
.badge-rank {
    background: linear-gradient(135deg, rgba(0,212,255,0.3), rgba(124,77,255,0.3));
    color: #e0e0ff;
    border: 1px solid rgba(0, 212, 255, 0.5);
    font-size: 0.75rem;
    padding: 0.15rem 0.55rem;
}
.badge-score-high {
    background: rgba(0, 230, 118, 0.15);
    color: var(--accent-green);
    border: 1px solid rgba(0, 230, 118, 0.4);
}
.badge-score-mid {
    background: rgba(255, 215, 64, 0.15);
    color: var(--accent-yellow);
    border: 1px solid rgba(255, 215, 64, 0.4);
}
.badge-score-low {
    background: rgba(255, 82, 82, 0.15);
    color: var(--accent-red);
    border: 1px solid rgba(255, 82, 82, 0.4);
}

/* ── Results grid ───────────────────────────────────────────────────── */
.results-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 1rem;
}
.result-card {
    background: var(--glass-bg);
    backdrop-filter: blur(10px);
    border: 1px solid var(--glass-border);
    border-radius: 12px;
    padding: 0.8rem;
    text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.result-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(0, 212, 255, 0.12);
}
.result-card img {
    width: 100%;
    border-radius: 8px;
    margin-bottom: 0.5rem;
    aspect-ratio: 1;
    object-fit: cover;
}
.result-filename {
    font-size: 0.72rem;
    color: var(--text-secondary);
    word-break: break-all;
    margin-top: 0.3rem;
}

/* ── Stat card ──────────────────────────────────────────────────────── */
.stat-card {
    background: var(--glass-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 1.3rem 1rem;
    text-align: center;
}
.stat-value {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--accent), #7c4dff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label {
    font-size: 0.85rem;
    color: var(--text-secondary) !important;
    -webkit-text-fill-color: var(--text-secondary) !important;
    margin-top: 0.3rem;
    font-weight: 500;
}
.stat-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 6px;
    height: 6px;
    margin-top: 0.6rem;
    overflow: hidden;
}
.stat-bar-fill {
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, var(--accent), #7c4dff);
    transition: width 0.8s ease;
}

/* ── Glowing primary button ─────────────────────────────────────────── */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: linear-gradient(135deg, var(--accent), #0091ea) !important;
    color: #0a0a1a !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 1.2rem !important;
    font-size: 1rem !important;
    box-shadow: 0 4px 20px rgba(0, 212, 255, 0.35) !important;
    transition: box-shadow 0.3s ease, transform 0.15s ease !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    box-shadow: 0 6px 30px rgba(0, 212, 255, 0.55) !important;
    transform: translateY(-1px) !important;
}
section[data-testid="stSidebar"] .stButton > button:active {
    transform: translateY(1px) !important;
}

/* ── Footer ─────────────────────────────────────────────────────────── */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    color: var(--text-secondary);
    font-size: 0.82rem;
    border-top: 1px solid rgba(255,255,255,0.06);
    margin-top: 3rem;
}
.footer a {
    color: var(--accent);
    text-decoration: none;
}
.footer a:hover {
    text-decoration: underline;
}

/* ── Misc tweaks ────────────────────────────────────────────────────── */
.stSelectbox label, .stSlider label, .stFileUploader label, .stRadio label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Plotly chart background */
.js-plotly-plot .plotly .main-svg {
    background: transparent !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _get_project_root() -> Path:
    """Return the project root directory (parent of ml/)."""
    return Path(__file__).resolve().parent.parent


def _get_checkpoints_dir() -> Path:
    """Return the checkpoints directory, preferring the one containing .pt files."""
    project_root = _get_project_root()
    ckpt_dir_1 = project_root / "checkpoints"
    ckpt_dir_2 = project_root / "ml" / "checkpoints"
    
    # Prefer the directory that actually contains checkpoint files
    if ckpt_dir_1.exists() and any(ckpt_dir_1.glob("*.pt")):
        return ckpt_dir_1
    if ckpt_dir_2.exists() and any(ckpt_dir_2.glob("*.pt")):
        return ckpt_dir_2
        
    # Default to the root level checkpoints directory (matching train.py's default)
    ckpt_dir_1.mkdir(parents=True, exist_ok=True)
    return ckpt_dir_1



def _scan_checkpoint_files() -> list[str]:
    """Scan the ml/checkpoints/ directory for .pt checkpoint files.

    Returns:
        Sorted list of checkpoint filenames (basenames only).
    """
    ckpt_dir = _get_checkpoints_dir()
    pts = sorted(p.name for p in ckpt_dir.glob("*.pt"))
    return pts if pts else ["(no checkpoints found)"]


def _score_badge_class(score: float) -> str:
    """Return the CSS badge class for a given similarity score.

    Args:
        score: Cosine similarity score in [-1, 1].

    Returns:
        CSS class string for color-coded badge.
    """
    if score > 0.8:
        return "badge-score-high"
    elif score > 0.5:
        return "badge-score-mid"
    return "badge-score-low"


def _tensor_to_pil_sar(tensor: torch.Tensor) -> Image.Image:
    """Convert a SAR tensor (1, H, W) to a displayable PIL image.

    Denormalizes using SAR_MEAN/SAR_STD and maps to [0, 255] grayscale.

    Args:
        tensor: SAR image tensor of shape (1, H, W) or (H, W).

    Returns:
        PIL Image in "L" (grayscale) mode.
    """
    t = tensor.clone().detach().cpu().float()
    if t.dim() == 3:
        t = t.squeeze(0)
    # Denormalize: x * std + mean
    t = t * SAR_STD[0] + SAR_MEAN[0]
    # Normalize to [0, 1] for display
    t_min, t_max = t.min(), t.max()
    if t_max - t_min > 1e-6:
        t = (t - t_min) / (t_max - t_min)
    else:
        t = torch.zeros_like(t)
    arr = (t.numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _tensor_to_pil_optical(tensor: torch.Tensor) -> Image.Image:
    """Convert an Optical tensor (3, H, W) to a displayable PIL image.

    Denormalizes using OPTICAL_MEAN/OPTICAL_STD.

    Args:
        tensor: Optical image tensor of shape (3, H, W).

    Returns:
        PIL Image in "RGB" mode.
    """
    t = tensor.clone().detach().cpu().float()
    # Denormalize each channel
    mean = torch.tensor(OPTICAL_MEAN).view(3, 1, 1)
    std = torch.tensor(OPTICAL_STD).view(3, 1, 1)
    t = t * std + mean
    t = t.clamp(0, 1)
    arr = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Model & gallery caching
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="🛰️ Loading model weights…")
def load_model(
    backbone: str,
    checkpoint_name: str,
    device_str: str,
) -> torch.nn.Module:
    """Load and cache a DualEncoder model via model_factory.

    Args:
        backbone:        Backbone type string.
        checkpoint_name: Checkpoint filename (relative to ml/checkpoints/).
        device_str:      Device string ('cuda' or 'cpu').

    Returns:
        The loaded model in eval mode.
    """
    ckpt_path: Optional[str] = None
    if checkpoint_name and checkpoint_name != "(no checkpoints found)":
        full_path = _get_checkpoints_dir() / checkpoint_name
        if full_path.exists():
            ckpt_path = str(full_path)

    # Map UI backbone names to model_factory keys
    backbone_key = backbone
    if backbone == "vit-s":
        backbone_key = "vit"  # ViT-Small falls back to ViT in current factory

    model = create_model(
        backbone=backbone_key,
        emb_dim=256,
        checkpoint_path=ckpt_path,
        device=device_str,
    )
    model.eval()
    return model


@st.cache_resource(show_spinner="📡 Encoding gallery images…")
def encode_gallery(
    _model: torch.nn.Module,
    data_dir: str,
    device_str: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[torch.Tensor], list[torch.Tensor]]:
    """Encode all test-split images into the shared embedding space.

    Uses the test split of SAROpticalPairDataset as the retrieval gallery.

    Args:
        _model:     The DualEncoder model (underscore prefix avoids hashing).
        data_dir:   Path to the dataset root.
        device_str: Device string.

    Returns:
        Tuple of (sar_embs, opt_embs, pair_ids, sar_tensors, opt_tensors).
    """
    device = torch.device(device_str)
    dataset = SAROpticalPairDataset(data_dir, split="test")

    sar_embs_list: list[np.ndarray] = []
    opt_embs_list: list[np.ndarray] = []
    pair_ids: list[str] = []
    sar_tensors: list[torch.Tensor] = []
    opt_tensors: list[torch.Tensor] = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            sar_t = sample["sar"].unsqueeze(0).to(device)   # (1, 1, H, W)
            opt_t = sample["optical"].unsqueeze(0).to(device)  # (1, 3, H, W)

            sar_emb = _model.encode_sar(sar_t).cpu().numpy()
            opt_emb = _model.encode_optical(opt_t).cpu().numpy()

            sar_embs_list.append(sar_emb)
            opt_embs_list.append(opt_emb)
            pair_ids.append(sample["pair_id"])
            sar_tensors.append(sample["sar"])
            opt_tensors.append(sample["optical"])

    sar_embs = np.vstack(sar_embs_list).astype("float32")
    opt_embs = np.vstack(opt_embs_list).astype("float32")
    return sar_embs, opt_embs, pair_ids, sar_tensors, opt_tensors


# ---------------------------------------------------------------------------
# Retrieval engine
# ---------------------------------------------------------------------------

def run_retrieval(
    query_emb: np.ndarray,
    gallery_embs: np.ndarray,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Search the gallery for the top-K most similar embeddings using FAISS.

    Uses IndexFlatIP (inner product on L2-normalized vectors = cosine similarity).

    Args:
        query_emb:    Query embedding (1, D).
        gallery_embs: Gallery embeddings (N, D).
        top_k:        Number of results to retrieve.

    Returns:
        (scores, indices) — both shape (1, K).
    """
    import faiss

    d = gallery_embs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(gallery_embs.astype("float32"))
    scores, indices = index.search(query_emb.astype("float32"), top_k)
    return scores, indices


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 1rem 0 0.5rem;">
            <span style="font-size: 2.5rem;">🛰️</span>
            <div style="font-size: 1.5rem; font-weight: 800;
                        background: linear-gradient(135deg, #00d4ff, #7c4dff, #ff6b35);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                        background-clip: text; margin-top: 0.3rem;">
                SatBridge
            </div>
            <div style="font-size: 0.75rem; color: #9fa8da; margin-top: 0.2rem;
                        letter-spacing: 0.1em; text-transform: uppercase;">
                Cross-Modal Retrieval
            </div>
        </div>
        <hr style="border: none; border-top: 1px solid rgba(0,212,255,0.15); margin: 0.8rem 0;">
        """,
        unsafe_allow_html=True,
    )

    # File uploader for query image
    uploaded_file = st.file_uploader(
        "📂 Upload Query Image",
        type=["tif", "tiff"],
        help="Upload a GeoTIFF (.tif) satellite image — SAR or Optical.",
    )

    # Modality selection
    query_modality = st.radio(
        "🔬 Query Modality",
        options=["SAR", "Optical"],
        index=0,
        help="Select the modality of your uploaded query image.",
        horizontal=True,
    )

    # Top-K slider
    top_k = st.slider(
        "🎯 Top-K Results",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of cross-modal matches to retrieve.",
    )

    st.markdown(
        '<hr style="border: none; border-top: 1px solid rgba(0,212,255,0.1); margin: 0.5rem 0;">',
        unsafe_allow_html=True,
    )

    # Checkpoint selector
    checkpoint_files = _scan_checkpoint_files()
    selected_checkpoint = st.selectbox(
        "💾 Checkpoint",
        options=checkpoint_files,
        help="Select a trained model checkpoint from ml/checkpoints/.",
    )

    # Backbone selector
    selected_backbone = st.selectbox(
        "🧠 Backbone",
        options=["resnet50", "vit", "vit-s"],
        index=1,
        help="Encoder backbone architecture.",
    )

    st.markdown(
        '<hr style="border: none; border-top: 1px solid rgba(0,212,255,0.1); margin: 0.5rem 0;">',
        unsafe_allow_html=True,
    )

    # Run button
    run_clicked = st.button(
        "🚀 Run Retrieval",
        use_container_width=True,
        type="primary",
    )


# ---------------------------------------------------------------------------
# Main panel — Hero section (no query uploaded)
# ---------------------------------------------------------------------------

def render_hero() -> None:
    """Render the hero / landing section when no query is uploaded."""
    st.markdown(
        """
        <div style="text-align: center; padding: 2rem 0 1rem;">
            <div class="hero-title">SatBridge</div>
            <div class="hero-subtitle">
                Cross-Modal Satellite Image Retrieval &nbsp;•&nbsp; ISRO BAH 2026 — Challenge 11
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="max-width: 720px; margin: 0 auto; text-align: center;
                    color: #9fa8da; font-size: 0.95rem; line-height: 1.7; padding: 0 1rem;">
            Upload a <strong style="color:#ff6b35;">SAR</strong> image to find matching
            <strong style="color:#00d4ff;">Optical</strong> scenes — or vice versa.
            SatBridge learns a shared embedding space where paired Sentinel-1 (SAR) and
            Sentinel-2 (Optical) images are brought close together using contrastive learning.
            Retrieval is powered by FAISS cosine-similarity search over L2-normalized embeddings.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Feature cards
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <span class="feature-icon">📡</span>
                <div class="feature-title">SAR → Optical</div>
                <div class="feature-desc">
                    Query with a Sentinel-1 SAR image and retrieve the most similar
                    Sentinel-2 optical scenes from the gallery.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <span class="feature-icon">🌍</span>
                <div class="feature-title">Optical → SAR</div>
                <div class="feature-desc">
                    Query with an optical image to find corresponding SAR acquisitions —
                    useful for cloud-free scene matching.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <span class="feature-icon">🧬</span>
                <div class="feature-title">Embedding Space</div>
                <div class="feature-desc">
                    Visualize the learned cross-modal embedding space with interactive
                    t-SNE projections and retrieval analytics.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_retrieval_results(
    query_img: Image.Image,
    query_modality_str: str,
    scores: np.ndarray,
    indices: np.ndarray,
    result_imgs: list[Image.Image],
    result_names: list[str],
    target_modality_str: str,
) -> None:
    """Render the retrieval results section with query + result grid.

    Args:
        query_img:          PIL image of the query.
        query_modality_str: "SAR" or "Optical" (for the query).
        scores:             Similarity scores array (K,).
        indices:            Gallery indices array (K,).
        result_imgs:        List of K PIL images.
        result_names:       List of K filename strings.
        target_modality_str: "SAR" or "Optical" (for retrieved results).
    """
    modality_badge = "badge-sar" if query_modality_str == "SAR" else "badge-optical"
    target_badge = "badge-optical" if target_modality_str == "Optical" else "badge-sar"

    st.markdown(
        """
        <div style="margin: 1rem 0 0.5rem;">
            <span style="font-size: 1.3rem; font-weight: 700; color: #e8eaf6;">
                🔍 Retrieval Results
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Layout: Query on left, results on right
    query_col, spacer_col, results_col = st.columns([1, 0.1, 3])

    with query_col:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align: center;">
                <span class="badge {modality_badge}" style="margin-bottom: 0.6rem;">
                    {query_modality_str} Query
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(query_img, use_container_width=True, caption="Query Image")

    with results_col:
        st.markdown(
            f"""
            <div style="margin-bottom: 0.5rem;">
                <span class="badge {target_badge}">
                    {target_modality_str} Results
                </span>
                <span style="color: #9fa8da; font-size: 0.85rem; margin-left: 0.5rem;">
                    Top-{len(result_imgs)} matches by cosine similarity
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Determine number of columns (2-3 depending on K)
        n_cols = 3 if len(result_imgs) >= 3 else max(1, len(result_imgs))
        cols = st.columns(n_cols)

        for i, (img, name, score) in enumerate(
            zip(result_imgs, result_names, scores)
        ):
            col_idx = i % n_cols
            with cols[col_idx]:
                score_class = _score_badge_class(float(score))
                st.markdown(
                    f"""
                    <div class="result-card">
                        <span class="badge badge-rank">#{i + 1}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(img, use_container_width=True)
                st.markdown(
                    f"""
                    <div style="text-align: center; margin-top: -0.5rem;">
                        <span class="badge {score_class}">{score:.4f}</span>
                        <div class="result-filename">{name}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_tsne_plot(
    sar_embs: np.ndarray,
    opt_embs: np.ndarray,
    query_emb: np.ndarray,
    top_indices: np.ndarray,
    query_modality_str: str,
) -> None:
    """Render an interactive t-SNE plot with the query highlighted.

    Attempts to load precomputed embeddings from ml/checkpoints/embeddings.npz.
    If unavailable, computes t-SNE from the gallery embeddings.

    Args:
        sar_embs:           Gallery SAR embeddings (N, D).
        opt_embs:           Gallery Optical embeddings (N, D).
        query_emb:          Query embedding (1, D).
        top_indices:        Indices of top-K results in gallery.
        query_modality_str: "SAR" or "Optical".
    """
    st.markdown(
        """
        <div style="margin: 2rem 0 0.5rem;">
            <span style="font-size: 1.3rem; font-weight: 700; color: #e8eaf6;">
                🧬 Embedding Space — t-SNE Projection
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        import plotly.graph_objects as go
        from sklearn.manifold import TSNE
    except ImportError:
        st.warning("Install `plotly` and `scikit-learn` for t-SNE visualization.")
        return

    # Check for precomputed embeddings
    embeddings_path = _get_checkpoints_dir() / "embeddings.npz"
    if embeddings_path.exists():
        data = np.load(str(embeddings_path))
        if "sar_embs" in data and "opt_embs" in data:
            sar_embs = data["sar_embs"]
            opt_embs = data["opt_embs"]

    # Subsample for speed (max 500 gallery points)
    n_gallery = min(500, len(sar_embs))
    rng = np.random.RandomState(42)
    gallery_idx = rng.choice(len(sar_embs), n_gallery, replace=False)

    sar_sub = sar_embs[gallery_idx]
    opt_sub = opt_embs[gallery_idx]

    # Combine: [sar_gallery, opt_gallery, query]
    combined = np.vstack([sar_sub, opt_sub, query_emb]).astype("float32")

    perp = min(30, max(2, combined.shape[0] - 1))
    with st.spinner("Computing t-SNE projection…"):
        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=perp,
            max_iter=800,
            init="pca",
            learning_rate="auto",
        )
        coords = tsne.fit_transform(combined)

    sar_coords = coords[:n_gallery]
    opt_coords = coords[n_gallery : 2 * n_gallery]
    query_coord = coords[-1:]

    # Find which top-K indices map to our subsampled gallery
    # Map top_indices to gallery_idx positions
    gallery_idx_set = {int(v): i for i, v in enumerate(gallery_idx)}
    top_k_gallery_positions = []
    for ti in top_indices:
        if int(ti) in gallery_idx_set:
            top_k_gallery_positions.append(gallery_idx_set[int(ti)])

    # Determine which coordinate set the retrieved results are in
    if query_modality_str == "SAR":
        # Retrieved = Optical → use opt_coords
        retrieved_coords = opt_coords[top_k_gallery_positions] if top_k_gallery_positions else np.empty((0, 2))
    else:
        # Retrieved = SAR → use sar_coords
        retrieved_coords = sar_coords[top_k_gallery_positions] if top_k_gallery_positions else np.empty((0, 2))

    # Build Plotly figure
    fig = go.Figure()

    # SAR gallery points
    fig.add_trace(go.Scatter(
        x=sar_coords[:, 0], y=sar_coords[:, 1],
        mode="markers",
        marker=dict(size=4, color="#ff6b35", opacity=0.45),
        name="SAR Gallery",
        hovertemplate="SAR<extra></extra>",
    ))

    # Optical gallery points
    fig.add_trace(go.Scatter(
        x=opt_coords[:, 0], y=opt_coords[:, 1],
        mode="markers",
        marker=dict(size=4, color="#00d4ff", opacity=0.45),
        name="Optical Gallery",
        hovertemplate="Optical<extra></extra>",
    ))

    # Top-K retrieved points (larger green)
    if len(retrieved_coords) > 0:
        fig.add_trace(go.Scatter(
            x=retrieved_coords[:, 0], y=retrieved_coords[:, 1],
            mode="markers",
            marker=dict(
                size=12,
                color="#00e676",
                line=dict(width=2, color="white"),
                symbol="circle",
            ),
            name="Retrieved Top-K",
            hovertemplate="Top-K Match<extra></extra>",
        ))

    # Query point (large red star)
    fig.add_trace(go.Scatter(
        x=query_coord[:, 0], y=query_coord[:, 1],
        mode="markers",
        marker=dict(
            size=18,
            color="#ff1744",
            symbol="star",
            line=dict(width=2, color="white"),
        ),
        name="Query",
        hovertemplate="Query<extra></extra>",
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,10,26,0.6)",
        font=dict(family="Inter, system-ui, sans-serif", color="#e8eaf6"),
        legend=dict(
            bgcolor="rgba(18,18,42,0.8)",
            bordercolor="rgba(0,212,255,0.2)",
            borderwidth=1,
            font=dict(size=11),
        ),
        margin=dict(l=20, r=20, t=40, b=20),
        height=500,
        title=dict(
            text="Interactive t-SNE — Hover to explore",
            font=dict(size=14, color="#9fa8da"),
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )

    st.plotly_chart(fig, use_container_width=True)


def render_metrics_panel() -> None:
    """Render the metrics dashboard from training logs or saved metrics."""
    st.markdown(
        """
        <div style="margin: 2rem 0 0.5rem;">
            <span style="font-size: 1.3rem; font-weight: 700; color: #e8eaf6;">
                📊 Model Metrics
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ckpt_dir = _get_checkpoints_dir()
    project_root = _get_project_root()

    # Try loading metrics from various locations
    metrics_data: Optional[dict] = None
    metrics_paths = [
        ckpt_dir / "training_log.json",
        ckpt_dir / "metrics.json",
        project_root / "metrics.json",
    ]

    for mp in metrics_paths:
        if mp.exists():
            try:
                with open(mp, "r") as f:
                    metrics_data = json.load(f)
                break
            except (json.JSONDecodeError, IOError):
                continue

    if metrics_data is None:
        st.info(
            "📁 No metrics file found. Train a model or place "
            "`training_log.json` / `metrics.json` in `ml/checkpoints/`."
        )
        return

    # Extract overall metrics (handle both flat and nested formats)
    overall = metrics_data.get("overall", metrics_data)
    r1 = overall.get("recall_at_1", 0.0)
    r5 = overall.get("recall_at_5", 0.0)
    r10 = overall.get("recall_at_10", 0.0)
    mAP = overall.get("map", 0.0)
    mrr = overall.get("mrr", 0.0)

    # Stat cards row
    cols = st.columns(5, gap="small")
    metric_items = [
        ("R@1", r1),
        ("R@5", r5),
        ("R@10", r10),
        ("mAP", mAP),
        ("MRR", mrr),
    ]

    for col, (label, value) in zip(cols, metric_items):
        with col:
            pct = int(value * 100)
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-value">{value:.3f}</div>
                    <div class="stat-label">{label}</div>
                    <div class="stat-bar-bg">
                        <div class="stat-bar-fill" style="width: {pct}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Training loss curve (if training_log.json has epoch-level data)
    training_log_path = ckpt_dir / "training_log.json"
    if training_log_path.exists():
        try:
            with open(training_log_path, "r") as f:
                log_data = json.load(f)

            # Support list-of-dicts format [{"epoch": 1, "loss": ...}, ...]
            epochs_data = None
            if isinstance(log_data, list):
                epochs_data = log_data
            elif "epochs" in log_data:
                epochs_data = log_data["epochs"]
            elif "history" in log_data:
                epochs_data = log_data["history"]

            if epochs_data and len(epochs_data) > 1:
                import plotly.graph_objects as go

                epoch_nums = [
                    e.get("epoch", i + 1)
                    for i, e in enumerate(epochs_data)
                ]
                losses = [e.get("loss", e.get("train_loss", 0)) for e in epochs_data]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=epoch_nums,
                    y=losses,
                    mode="lines+markers",
                    line=dict(color="#00d4ff", width=2),
                    marker=dict(size=5, color="#00d4ff"),
                    name="Training Loss",
                    fill="tozeroy",
                    fillcolor="rgba(0,212,255,0.08)",
                ))

                # Add validation loss if available
                val_losses = [
                    e.get("val_loss")
                    for e in epochs_data
                ]
                if any(v is not None for v in val_losses):
                    val_losses_clean = [v if v is not None else float("nan") for v in val_losses]
                    fig.add_trace(go.Scatter(
                        x=epoch_nums,
                        y=val_losses_clean,
                        mode="lines+markers",
                        line=dict(color="#ff6b35", width=2, dash="dash"),
                        marker=dict(size=5, color="#ff6b35"),
                        name="Validation Loss",
                    ))

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(10,10,26,0.6)",
                    font=dict(family="Inter, system-ui, sans-serif", color="#e8eaf6"),
                    xaxis_title="Epoch",
                    yaxis_title="Loss",
                    title=dict(
                        text="Training Loss Curve",
                        font=dict(size=14, color="#9fa8da"),
                    ),
                    height=350,
                    margin=dict(l=40, r=20, t=50, b=40),
                    legend=dict(
                        bgcolor="rgba(18,18,42,0.8)",
                        bordercolor="rgba(0,212,255,0.2)",
                        borderwidth=1,
                    ),
                )

                st.plotly_chart(fig, use_container_width=True)

        except Exception:
            pass  # Silently skip if training log is malformed


def render_footer() -> None:
    """Render the app footer with credits."""
    st.markdown(
        """
        <div class="footer">
            <strong>SatBridge</strong> — Cross-Modal Satellite Image Retrieval<br>
            Built for <a href="#">ISRO BAH 2026 — Challenge 11</a><br>
            <span style="font-size: 0.75rem; margin-top: 0.3rem; display: inline-block;">
                Powered by PyTorch • FAISS • Streamlit &nbsp;|&nbsp;
                Team SatBridge © 2026
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main app logic
# ---------------------------------------------------------------------------

def main() -> None:
    """Main Streamlit app entry point."""

    # Case 1: No query uploaded — show hero
    if uploaded_file is None:
        render_hero()
        render_footer()
        return

    # Case 2: Query uploaded but retrieval not triggered
    if not run_clicked:
        render_hero()
        st.info("☝️ Upload a query image and click **Run Retrieval** to begin.")
        render_footer()
        return

    # Case 3: Run retrieval
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    # ----- Validate checkpoint selection -----
    if selected_checkpoint == "(no checkpoints found)":
        st.warning(
            "⚠️ No checkpoint files found in `ml/checkpoints/`. "
            "The model will use random (untrained) weights. "
            "Train a model first or place a `.pt` file in the checkpoints directory."
        )

    # ----- Load model -----
    try:
        model = load_model(selected_backbone, selected_checkpoint, device_str)
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        render_footer()
        return

    # ----- Load and preprocess query image -----
    try:
        # Save uploaded file to a temp location for rasterio/PIL to read
        with tempfile.NamedTemporaryFile(
            suffix=".tif", delete=False
        ) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        # Load based on modality
        if query_modality == "SAR":
            query_tensor_raw = _load_sar_image(tmp_path)
            # Apply eval transforms (resize + normalize)
            eval_transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.Normalize(mean=SAR_MEAN, std=SAR_STD),
            ])
            query_tensor = eval_transform(query_tensor_raw)
            query_pil = _tensor_to_pil_sar(query_tensor)
        else:
            query_tensor_raw = _load_optical_image(tmp_path)
            eval_transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.Normalize(mean=OPTICAL_MEAN, std=OPTICAL_STD),
            ])
            query_tensor = eval_transform(query_tensor_raw)
            query_pil = _tensor_to_pil_optical(query_tensor)

    except Exception as e:
        st.error(f"❌ Failed to load query image: {e}")
        render_footer()
        return

    # ----- Encode query -----
    device = torch.device(device_str)
    with torch.no_grad():
        query_batch = query_tensor.unsqueeze(0).to(device)
        if query_modality == "SAR":
            query_emb = model.encode_sar(query_batch).cpu().numpy()
        else:
            query_emb = model.encode_optical(query_batch).cpu().numpy()

    # ----- Load gallery or encode on-the-fly -----
    # Try to find the dataset directory
    project_root = _get_project_root()
    possible_data_dirs = [
        project_root / "data" / "SEN12",
        project_root / "data" / "sen12",
        project_root / "data",
    ]
    data_dir: Optional[Path] = None
    for dd in possible_data_dirs:
        if (dd / "s1").exists() and (dd / "s2").exists():
            data_dir = dd
            break

    gallery_available = data_dir is not None

    if gallery_available:
        try:
            sar_embs, opt_embs, pair_ids, sar_tensors, opt_tensors = encode_gallery(
                model, str(data_dir), device_str
            )
        except Exception as e:
            st.error(f"❌ Failed to encode gallery: {e}")
            gallery_available = False

    if not gallery_available:
        # Check for precomputed embeddings
        emb_path = _get_checkpoints_dir() / "embeddings.npz"
        if emb_path.exists():
            data = np.load(str(emb_path))
            sar_embs = data.get("sar_embs", np.empty((0, 256)))
            opt_embs = data.get("opt_embs", np.empty((0, 256)))
            pair_ids = [f"pair_{i}" for i in range(len(sar_embs))]
            sar_tensors = []
            opt_tensors = []
        else:
            st.error(
                "❌ No dataset found and no precomputed embeddings available.\n\n"
                "Place your SEN1-2 dataset at `data/SEN12/` (with `s1/` and `s2/` subdirectories) "
                "or provide precomputed embeddings at `ml/checkpoints/embeddings.npz`."
            )
            render_footer()
            return

    # ----- Run FAISS retrieval -----
    # Determine target gallery: SAR query → search Optical; Optical query → search SAR
    if query_modality == "SAR":
        target_embs = opt_embs
        target_modality_str = "Optical"
        target_tensors = opt_tensors
    else:
        target_embs = sar_embs
        target_modality_str = "SAR"
        target_tensors = sar_tensors

    if len(target_embs) == 0:
        st.error("❌ Gallery is empty. No embeddings to search against.")
        render_footer()
        return

    actual_k = min(top_k, len(target_embs))
    scores, indices = run_retrieval(query_emb, target_embs, actual_k)
    scores_flat = scores[0]
    indices_flat = indices[0]

    # ----- Prepare result images -----
    result_imgs: list[Image.Image] = []
    result_names: list[str] = []

    for idx in indices_flat:
        name = pair_ids[idx] if idx < len(pair_ids) else f"image_{idx}"
        result_names.append(name)

        if target_tensors and idx < len(target_tensors):
            t = target_tensors[idx]
            if target_modality_str == "Optical":
                result_imgs.append(_tensor_to_pil_optical(t))
            else:
                result_imgs.append(_tensor_to_pil_sar(t))
        else:
            # Create placeholder image
            placeholder = Image.new(
                "RGB" if target_modality_str == "Optical" else "L",
                (IMAGE_SIZE, IMAGE_SIZE),
                color=(30, 30, 60) if target_modality_str == "Optical" else 30,
            )
            result_imgs.append(placeholder)

    # ----- Render results -----
    render_retrieval_results(
        query_img=query_pil,
        query_modality_str=query_modality,
        scores=scores_flat,
        indices=indices_flat,
        result_imgs=result_imgs,
        result_names=result_names,
        target_modality_str=target_modality_str,
    )

    # ----- t-SNE visualization -----
    try:
        render_tsne_plot(
            sar_embs=sar_embs,
            opt_embs=opt_embs,
            query_emb=query_emb,
            top_indices=indices_flat,
            query_modality_str=query_modality,
        )
    except Exception as e:
        st.warning(f"⚠️ t-SNE visualization skipped: {e}")

    # ----- Metrics panel -----
    render_metrics_panel()

    # ----- Footer -----
    render_footer()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
else:
    # When imported by Streamlit (the normal case)
    main()
