"""
Shared utility helpers for the AgriDehaze Research Dashboard.
All paths use pathlib.Path with absolute resolution from this file's location.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

# ── Absolute project root ─────────────────────────────────────────────────────
# dashboard/utils/helpers.py  →  two levels up = project root
DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT  = DASHBOARD_DIR.parent

# ── Key Paths ─────────────────────────────────────────────────────────────────
DATASET_DIR         = PROJECT_ROOT / "dataset"
METADATA_CSV        = PROJECT_ROOT / "metadata.csv"
METADATA_TEXT_CSV   = PROJECT_ROOT / "metadata_text.csv"
OUTPUTS_DIR         = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR     = OUTPUTS_DIR / "checkpoints"
GRAPHS_DIR          = OUTPUTS_DIR / "graphs"
REPORTS_DIR         = OUTPUTS_DIR / "reports"
EVALUATION_DIR      = OUTPUTS_DIR / "evaluation"
TRAINING_CURVES_DIR = OUTPUTS_DIR / "training_curves"
VISUALIZATIONS_DIR  = OUTPUTS_DIR / "visualizations"
HAZY_IMAGES_DIR     = OUTPUTS_DIR / "hazy_images"
DCP_DIR             = OUTPUTS_DIR / "dcp"
CLAHE_DIR           = OUTPUTS_DIR / "clahe"
EMBEDDINGS_DIR      = PROJECT_ROOT / "embeddings"
PROJECTED_DIR       = PROJECT_ROOT / "projected_embeddings"


# ── HTML helpers ──────────────────────────────────────────────────────────────
_ACCENT_COLORS = {
    "blue":   "#58a6ff",
    "green":  "#3fb950",
    "purple": "#d2a8ff",
    "orange": "#f78166",
}


def card(content_html: str, accent: str = "blue") -> str:
    """Return styled dark card HTML string (caller must use unsafe_allow_html=True)."""
    color = _ACCENT_COLORS.get(accent, "#58a6ff")
    return (
        f"<div style='background:#161b22; border:1px solid #30363d;"
        f" border-left:3px solid {color}; border-radius:10px;"
        f" padding:18px 20px; margin-bottom:12px;'>"
        f"{content_html}"
        f"</div>"
    )


def render_card(content_html: str, accent: str = "blue") -> None:
    """Render a styled card directly via st.markdown."""
    st.markdown(card(content_html, accent), unsafe_allow_html=True)


def render_environment_verification() -> None:
    """Check and display the availability of key libraries for the dashboard."""
    import platform
    import importlib.util

    py_ver = platform.python_version()

    def is_installed(name):
        return importlib.util.find_spec(name) is not None

    torch_ok = is_installed("torch")
    cv2_ok = is_installed("cv2")
    transformers_ok = is_installed("transformers")

    def _status(ok):
        return "<span style='color:#3fb950; font-weight:600;'>✓</span>" if ok else "<span style='color:#f78166; font-weight:600;'>✗ Missing</span>"

    st.markdown(
        f"""
        <div style='background:#111827; border:1px solid #1f2937; border-radius:10px;
                    padding:10px 14px; font-size:0.76rem;'>
            <div style='display:flex; justify-content:space-between; padding:3px 0;
                        border-bottom:1px solid #1f2937; color:#9ca3af;'>
                <span>🐍 Python</span><span style='color:#d1d5db; font-weight:600;'>{py_ver}</span>
            </div>
            <div style='display:flex; justify-content:space-between; padding:3px 0;
                        border-bottom:1px solid #1f2937; color:#9ca3af;'>
                <span>🔥 PyTorch</span>{_status(torch_ok)}
            </div>
            <div style='display:flex; justify-content:space-between; padding:3px 0;
                        border-bottom:1px solid #1f2937; color:#9ca3af;'>
                <span>🤖 Transformers</span>{_status(transformers_ok)}
            </div>
            <div style='display:flex; justify-content:space-between; padding:3px 0;
                        color:#9ca3af;'>
                <span>👁️ OpenCV</span>{_status(cv2_ok)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, badges: list = None) -> None:
    """Render hero banner with title, subtitle, and optional badge chips."""
    badge_html = ""
    if badges:
        for b in badges:
            cls = b.get("color", "")
            badge_html += f"<span class='hero-badge {cls}'>{b['text']}</span> "
    st.markdown(
        f"""
        <div class='hero-banner fade-in'>
            <div class='hero-title'>{title}</div>
            <div class='hero-subtitle'>{subtitle}</div>
            <div style='margin-top:12px;'>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    """Render a section header divider."""
    st.markdown(
        f"<div class='section-header'>{title}</div>",
        unsafe_allow_html=True,
    )


def metric_chips(items: list) -> None:
    """Render inline metric chips.  items = [{'label': '...', 'value': '...'}]"""
    chips = "".join(
        f"<div class='metric-chip'><strong>{i['value']}</strong>&nbsp;{i['label']}</div>"
        for i in items
    )
    st.markdown(f"<div class='metric-row'>{chips}</div>", unsafe_allow_html=True)


def safe_image(path, caption: str = "", **kwargs) -> bool:
    """
    Display an image safely using Path-based absolute addressing.
    Returns True if image was displayed, False if missing.
    Automatically replaces deprecated use_column_width with use_container_width.
    """
    p = Path(path)
    # Remove deprecated kwarg silently
    kwargs.pop("use_column_width", None)
    kwargs.setdefault("use_container_width", True)

    if p.exists():
        st.image(str(p), caption=caption, **kwargs)
        return True
    else:
        st.warning(f"⚠️ Missing image: `{p.name}`")
        return False


def image_gallery(folder: Path, pattern: str = "*.png", n_cols: int = 3,
                  label_fn=None) -> None:
    """
    Display all images in a folder in a responsive grid.
    Falls back gracefully when folder is missing or empty.
    """
    if not folder.exists():
        st.info(f"No images available — folder not found: `{folder.name}/`")
        return
    imgs = sorted(folder.glob(pattern))
    if not imgs:
        st.info(f"No images available in `{folder.name}/`.")
        return
    cols = st.columns(n_cols)
    for i, img_path in enumerate(imgs):
        lbl = label_fn(img_path) if label_fn else img_path.stem.replace("_", " ")
        with cols[i % n_cols]:
            st.image(str(img_path), caption=lbl, width="stretch")


# ── Data Loaders ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_metadata() -> pd.DataFrame:
    if METADATA_CSV.exists():
        try:
            return pd.read_csv(METADATA_CSV)
        except Exception:
            pass
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_metadata_text() -> pd.DataFrame:
    if METADATA_TEXT_CSV.exists():
        try:
            return pd.read_csv(METADATA_TEXT_CSV)
        except Exception:
            pass
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_raw_metrics() -> pd.DataFrame:
    p = EVALUATION_DIR / "raw_metrics.csv"
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            pass
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_projected_map() -> pd.DataFrame:
    p = PROJECTED_DIR / "projected_embedding_map.csv"
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            pass
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_embedding_map() -> pd.DataFrame:
    p = EMBEDDINGS_DIR / "image_embedding_map.csv"
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            pass
    return pd.DataFrame()


# ── Image helpers ─────────────────────────────────────────────────────────────
def read_image_rgb(path) -> np.ndarray:
    """Read an image file as RGB uint8 numpy array via OpenCV."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def np_to_pil(arr: np.ndarray):
    from PIL import Image
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr)


# ── Best model checkpoint path ────────────────────────────────────────────────
def get_best_model_path() -> Path:
    p = CHECKPOINTS_DIR / "best_model.pth"
    return p if p.exists() else None


# ── Timing context manager ────────────────────────────────────────────────────
class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self.t0

    @property
    def ms(self):
        return self.elapsed * 1000

    @property
    def s(self):
        return self.elapsed


# ── Image quality metrics ─────────────────────────────────────────────────────
def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Compute PSNR / SSIM / MSE between two images (uint8 or float32)."""
    try:
        from skimage.metrics import structural_similarity as ssim
        from skimage.metrics import peak_signal_noise_ratio as psnr
    except ImportError:
        return {"PSNR": float("nan"), "SSIM": float("nan"), "MSE": float("nan")}

    def to_f(a):
        return a.astype(np.float64) / 255.0 if a.max() > 1.5 else a.astype(np.float64)

    pred_f, gt_f = to_f(pred), to_f(gt)
    mse_val  = float(np.mean((pred_f - gt_f) ** 2))
    psnr_val = float(psnr(gt_f, pred_f, data_range=1.0))
    ssim_val = float(ssim(gt_f, pred_f, data_range=1.0, channel_axis=-1))
    return {"PSNR": psnr_val, "SSIM": ssim_val, "MSE": mse_val}
