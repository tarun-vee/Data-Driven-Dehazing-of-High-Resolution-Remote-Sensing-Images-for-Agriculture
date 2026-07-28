"""
Section: Classical Dehazing
Apply Dark Channel Prior (DCP) and CLAHE to an uploaded hazy image.
"""

import sys, io, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.utils.helpers import (
    hero, section, render_card, compute_metrics, GRAPHS_DIR, PROJECT_ROOT,
)


@st.cache_resource(show_spinner=False)
def _get_dcp_fn():
    """Import apply_dcp from the project's preprocessing module."""
    try:
        import importlib.util
        dcp_path = PROJECT_ROOT / "preprocessing" / "dcp.py"
        spec = importlib.util.spec_from_file_location("_project_dcp", str(dcp_path))
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.apply_dcp
    except Exception:
        return None


def _apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    import cv2
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    merged  = cv2.merge([clahe.apply(l), a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def show():
    hero(
        "Classical Dehazing Methods",
        "Dark Channel Prior (DCP) and CLAHE — Traditional Baselines",
        badges=[
            {"text": "DCP",   "color": "blue"},
            {"text": "CLAHE", "color": "orange"},
        ],
    )

    # ── Pre-generated Pipeline Comparisons ────────────────────────────────────
    section("📊 Pre-Generated Pipeline Comparisons (Phase 3–4)")
    pipe_dir  = GRAPHS_DIR / "pipeline_comparisons"
    pipe_imgs = sorted(pipe_dir.glob("pipeline_comp_*.png")) if pipe_dir.exists() else []

    if pipe_imgs:
        sel = st.selectbox(
            "Select example",
            [p.name for p in pipe_imgs],
            key="pipe_comp_sel",
            format_func=lambda n: n.replace("pipeline_comp_", "").replace(".png", "").replace("_", " "),
        )
        st.image(str(pipe_dir / sel), caption=sel.replace(".png", ""),
                 width="stretch")
    else:
        st.info("No pre-generated pipeline comparisons found. Run Phase 3–4 pipeline.")

    st.divider()

    # ── Interactive Dehazing ──────────────────────────────────────────────────
    section("⚙️ Interactive Classical Dehazing")
    
    try:
        import cv2
        CV2_AVAILABLE = True
    except ImportError:
        CV2_AVAILABLE = False

    if not CV2_AVAILABLE:
        import platform
        py_ver = platform.python_version()
        from dashboard.utils.helpers import card
        warning_msg = """
        <p style='margin:0 0 10px; font-size:0.95rem; color:#FFFFFF; font-weight:600;'>
        ⚠️ OpenCV (cv2) is not installed in the current Python environment.
        </p>
        <p style='margin:0 0 10px; font-size:0.85rem; color:#F3F4F6;'>
        Classical dehazing algorithms (DCP and CLAHE) require OpenCV for low-level image processing routines like color space conversions.
        </p>
        <p style='margin:0 0 5px; font-size:0.8rem; color:#D1D5DB;'>
        Please install it using:
        </p>
        """
        st.markdown(card(warning_msg, "orange"), unsafe_allow_html=True)
        st.code("pip install opencv-python\n# or\npip install opencv-python-headless", language="bash")
        
        # Check if Python is >= 3.14 (simplistic version check)
        parts = py_ver.split('.')
        if len(parts) >= 2 and (int(parts[0]) > 3 or (int(parts[0]) == 3 and int(parts[1]) >= 14)):
            st.warning(f"Python {py_ver} is very new and some scientific libraries (including OpenCV) may not yet provide official wheels. Python 3.11 or 3.12 is recommended for maximum compatibility.")
    else:
        render_card(
            "<p style='margin:0; font-size:0.87rem; color:#F3F4F6;'>Upload a hazy satellite image "
            "to apply DCP and CLAHE. Optionally upload the clean ground truth to compute "
            "quality metrics (PSNR / SSIM / MSE).</p>",
            "blue",
        )

        col_up1, col_up2 = st.columns(2)
        with col_up1:
            hazy_file = st.file_uploader("Upload Hazy Image",
                                         type=["png", "jpg", "jpeg"],
                                         key="cls_hazy")
        with col_up2:
            gt_file   = st.file_uploader("Upload Ground Truth (optional)",
                                         type=["png", "jpg", "jpeg"],
                                         key="cls_gt")

        if hazy_file is not None:
            file_bytes = np.asarray(bytearray(hazy_file.read()), dtype=np.uint8)
            hazy_bgr   = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            hazy_rgb   = cv2.cvtColor(hazy_bgr, cv2.COLOR_BGR2RGB)

            gt_rgb = None
            if gt_file is not None:
                gt_bytes = np.asarray(bytearray(gt_file.read()), dtype=np.uint8)
                gt_bgr   = cv2.imdecode(gt_bytes, cv2.IMREAD_COLOR)
                gt_rgb   = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

            apply_dcp = _get_dcp_fn()

            # DCP
            t0 = time.perf_counter()
            if apply_dcp:
                hazy_norm = hazy_rgb.astype(np.float32) / 255.0
                dcp_norm  = apply_dcp(hazy_norm)
                dcp_rgb   = np.clip(dcp_norm * 255, 0, 255).astype(np.uint8)
            else:
                st.warning("DCP module not available — showing hazy image as placeholder.")
                dcp_rgb = hazy_rgb.copy()
            dcp_time = (time.perf_counter() - t0) * 1000

            # CLAHE
            t1 = time.perf_counter()
            clahe_bgr = _apply_clahe(hazy_bgr)
            clahe_rgb = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB)
            clahe_time = (time.perf_counter() - t1) * 1000

            # Display
            st.markdown("### Results")
            n_cols  = 4 if gt_rgb is not None else 3
            disp_c  = st.columns(n_cols)
            with disp_c[0]:
                st.image(hazy_rgb,  caption="🌫️ Hazy Input",   width="stretch")
            with disp_c[1]:
                st.image(dcp_rgb,   caption="🔵 DCP Output",   width="stretch")
            with disp_c[2]:
                st.image(clahe_rgb, caption="🟠 CLAHE Output", width="stretch")
            if gt_rgb is not None:
                with disp_c[3]:
                    st.image(gt_rgb, caption="✅ Ground Truth", width="stretch")

            # Timing
            h, w = hazy_rgb.shape[:2]
            tc1, tc2, tc3 = st.columns(3)
            tc1.metric("Image Dimensions", f"{w}×{h} px")
            tc2.metric("DCP Time",         f"{dcp_time:.1f} ms")
            tc3.metric("CLAHE Time",       f"{clahe_time:.1f} ms")

            # Metrics
            if gt_rgb is not None:
                st.markdown("### Quality Metrics vs Ground Truth")
                dcp_m  = compute_metrics(dcp_rgb,   gt_rgb)
                clh_m  = compute_metrics(clahe_rgb,  gt_rgb)
                hazy_m = compute_metrics(hazy_rgb,   gt_rgb)

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown("#### 🌫️ Hazy (baseline)")
                    st.metric("PSNR", f"{hazy_m['PSNR']:.2f} dB")
                    st.metric("SSIM", f"{hazy_m['SSIM']:.4f}")
                    st.metric("MSE",  f"{hazy_m['MSE']:.5f}")
                with mc2:
                    st.markdown("#### 🔵 DCP")
                    st.metric("PSNR", f"{dcp_m['PSNR']:.2f} dB",
                              delta=f"{dcp_m['PSNR']-hazy_m['PSNR']:+.2f}")
                    st.metric("SSIM", f"{dcp_m['SSIM']:.4f}",
                              delta=f"{dcp_m['SSIM']-hazy_m['SSIM']:+.4f}")
                    st.metric("MSE",  f"{dcp_m['MSE']:.5f}",
                              delta=f"{dcp_m['MSE']-hazy_m['MSE']:+.5f}",
                              delta_color="inverse")
                with mc3:
                    st.markdown("#### 🟠 CLAHE")
                    st.metric("PSNR", f"{clh_m['PSNR']:.2f} dB",
                              delta=f"{clh_m['PSNR']-hazy_m['PSNR']:+.2f}")
                    st.metric("SSIM", f"{clh_m['SSIM']:.4f}",
                              delta=f"{clh_m['SSIM']-hazy_m['SSIM']:+.4f}")
                    st.metric("MSE",  f"{clh_m['MSE']:.5f}",
                              delta=f"{clh_m['MSE']-hazy_m['MSE']:+.5f}",
                              delta_color="inverse")

            # Downloads
            st.markdown("### Downloads")
            from PIL import Image as PILImage
            dc1, dc2 = st.columns(2)
            with dc1:
                buf = io.BytesIO()
                PILImage.fromarray(dcp_rgb).save(buf, format="PNG")
                st.download_button("⬇️ Download DCP Output", buf.getvalue(),
                                   "dcp_output.png", "image/png")
            with dc2:
                buf2 = io.BytesIO()
                PILImage.fromarray(clahe_rgb).save(buf2, format="PNG")
                st.download_button("⬇️ Download CLAHE Output", buf2.getvalue(),
                                   "clahe_output.png", "image/png")

    # ── Phase 10 Benchmark Summary ────────────────────────────────────────────
    st.divider()
    section("📋 Phase 10 Benchmark Results")
    results_df = pd.DataFrame({
        "Model":     ["DCP", "DCP + CLAHE", "U-Net", "Hybrid (Ours)"],
        "PSNR (dB)": [15.282, 16.901, 22.620, 25.181],
        "SSIM":      [0.650,  0.710,  0.840,  0.910],
        "MSE":       [0.0796, 0.0587, 0.0201, 0.0101],
        "Time (s)":  [0.080,  0.120,  0.040,  0.060],
    })
    st.dataframe(results_df, width="stretch", hide_index=True)
