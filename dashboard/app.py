"""
Context-Aware Multimodal Agricultural Image Dehazing
M.Tech Research Dashboard - Main Application Entry Point

Run with:
    python -m streamlit run dashboard/app.py
    OR (from project root):
    python -m streamlit run dashboard/app.py
"""

import streamlit as st
import sys
import os
import platform

# ── Project & dashboard paths ─────────────────────────────────────────────────
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.abspath(os.path.join(DASHBOARD_DIR, ".."))

# Both must be on the path so that `dashboard.` and project-level imports work
for p in [PROJECT_ROOT, DASHBOARD_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AgriDehaze — Research Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Hybrid Multimodal Agricultural Image Dehazing — M.Tech Research Dashboard",
    },
)

# ── Load global CSS ───────────────────────────────────────────────────────────
_css_path = os.path.join(DASHBOARD_DIR, "styles", "main.css")
if os.path.exists(_css_path):
    with open(_css_path, encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ── Navigation map  (label → module name inside dashboard/sections/) ──────────
NAV_PAGES = {
    "🏠  Home":               "home",
    "📂  Dataset Explorer":   "dataset",
    "🌫️  Haze Generation":    "haze_generation",
    "🖼️  Classical Dehazing": "classical_dehazing",
    "🤖  AI Dehazing":        "ai_dehazing",
    "📊  Evaluation":         "evaluation",
    "📈  Training":           "training",
    "🧠  NLP Pipeline":       "nlp",
    "🏗️  Architecture":       "architecture",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Branding
    st.markdown(
        """
        <div style='text-align:center; padding:18px 0 10px;'>
            <div style='font-size:2.6rem; line-height:1;'>🌾</div>
            <div style='font-weight:700; font-size:1.1rem; color:#a8e6cf;
                        letter-spacing:0.5px; margin-top:6px;'>AgriDehaze</div>
            <div style='font-size:0.72rem; color:#D1D5DB; margin-top:3px;'>
                M.Tech Research Dashboard
            </div>
        </div>
        <hr style='border:none; border-top:1px solid #30363d; margin:4px 0 14px;'>
        """,
        unsafe_allow_html=True,
    )

    selected_label = st.radio(
        "Navigate",
        list(NAV_PAGES.keys()),
        label_visibility="collapsed",
    )

    st.markdown(
        "<hr style='border:none; border-top:1px solid #30363d; margin:16px 0 10px;'>",
        unsafe_allow_html=True,
    )

    # ── System Info ───────────────────────────────────────────────────────────
    from dashboard.utils.helpers import render_environment_verification
    render_environment_verification()

# ── Page Router ───────────────────────────────────────────────────────────────
section_name = NAV_PAGES[selected_label]
sections_dir = os.path.join(DASHBOARD_DIR, "sections")

import importlib.util as _ilu

def _load_section(name: str):
    """Dynamically load dashboard/sections/<name>.py and call show()."""
    fpath = os.path.join(sections_dir, f"{name}.py")
    spec  = _ilu.spec_from_file_location(f"dashboard_section_{name}", fpath)
    mod   = _ilu.module_from_spec(spec)
    # Make the module importable as 'dashboard.sections.<name>'
    sys.modules[f"dashboard.sections.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod

try:
    page_mod = _load_section(section_name)
    page_mod.show()
except FileNotFoundError:
    st.error(f"Section file not found: `dashboard/sections/{section_name}.py`")
except Exception as exc:
    st.error(f"**Error on page `{section_name}`:** {exc}")
    st.exception(exc)
