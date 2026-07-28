"""
Section: Synthetic Haze Generation
Interactive ASM haze generator with pre-generated comparison gallery.
"""

import sys, io, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import streamlit as st

from dashboard.utils.helpers import hero, section, render_card, image_gallery, GRAPHS_DIR


def _apply_haze(img_rgb: np.ndarray, A: float, t: float) -> np.ndarray:
    """Atmospheric Scattering Model: I(x) = J(x)·t + A·(1-t)"""
    J = img_rgb.astype(np.float32) / 255.0
    I = J * t + A * (1 - t)
    return np.clip(I * 255, 0, 255).astype(np.uint8)


def show():
    hero(
        "Synthetic Haze Generation",
        "Physics-based Atmospheric Scattering Model (ASM) — I(x) = J(x)·t + A·(1−t)",
        badges=[
            {"text": "ASM Model",   "color": "blue"},
            {"text": "Interactive", "color": "orange"},
        ],
    )

    # ── ASM Theory ────────────────────────────────────────────────────────────
    with st.expander("📐 ASM Theory", expanded=False):
        st.markdown(
            """
            The **Atmospheric Scattering Model** describes image degradation under haze as:

            > **I(x) = J(x) · t(x) + A · (1 − t(x))**

            | Symbol | Meaning |
            |--------|---------|
            | **I(x)** | Observed hazy image |
            | **J(x)** | Clean scene radiance (ground truth) |
            | **t(x)** | Transmission map (fraction of light reaching camera) |
            | **A**    | Global atmospheric light (brightness of the atmosphere) |

            - **High A (≈ 1.0)**: Bright, dense atmosphere — severe haze
            - **Low t (≈ 0.4)**: Thin transmission → heavy haze visible
            - **High t (≈ 0.9)**: Dense transmission → mild / light haze
            """
        )

    # ── Pre-generated Gallery ─────────────────────────────────────────────────
    section("🗂️ Pre-Generated Haze Comparisons (Phase 2)")
    haze_dir  = GRAPHS_DIR / "haze_comparisons"
    comp_imgs = sorted(haze_dir.glob("comparison_*.png")) if haze_dir.exists() else []

    if comp_imgs:
        sel = st.selectbox(
            "Select comparison pair",
            [p.name for p in comp_imgs],
            key="haze_comp_sel",
            format_func=lambda n: n.replace("comparison_", "").replace(".png", "").replace("_", " "),
        )
        st.image(str(haze_dir / sel), caption=sel.replace("comparison_", "").replace(".png", ""),
                 width="stretch")
    else:
        st.info("No pre-generated haze comparisons found. Run Phase 2 to generate them.")

    st.divider()

    # ── Interactive Generator ─────────────────────────────────────────────────
    section("⚙️ Interactive Haze Generator")
    render_card(
        "<p style='margin:0; font-size:0.87rem; color:#F3F4F6;'>Upload any clean satellite "
        "image to generate a synthetic hazy version using the ASM model. "
        "Adjust the sliders to control haze intensity.</p>",
        "blue",
    )

    col_up, col_ctrl = st.columns([1, 1])

    with col_up:
        uploaded = st.file_uploader(
            "Upload Clean Image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="haze_upload",
        )

    with col_ctrl:
        A_val = st.slider("Atmospheric Light (A)", 0.70, 1.00, 0.85, 0.01,
                          help="Higher A = brighter/denser atmosphere")
        t_val = st.slider("Transmission (t)",       0.40, 0.90, 0.65, 0.01,
                          help="Lower t = more haze")

        density = "Dense" if t_val < 0.55 else ("Moderate" if t_val < 0.75 else "Light")
        st.markdown(
            f"""
            <div style='background:#111827; border:1px solid #1f2937; border-radius:8px;
                        padding:12px 14px; font-size:0.82rem; color:#F3F4F6; margin-top:8px;'>
                <div style='margin-bottom:5px;'>🌫️ <strong>Atmospheric Light:</strong>
                    <span style='color:#58a6ff;'>{A_val:.2f}</span></div>
                <div style='margin-bottom:5px;'>🔭 <strong>Transmission:</strong>
                    <span style='color:#3fb950;'>{t_val:.2f}</span></div>
                <div>📊 <strong>Haze Density:</strong>
                    <span style='color:#f78166;'>{density}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded is not None:
        import cv2
        from PIL import Image as PILImage

        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        t0       = time.perf_counter()
        hazy_rgb = _apply_haze(img_rgb, A_val, t_val)
        elapsed  = (time.perf_counter() - t0) * 1000

        st.markdown("### Results")
        c1, c2 = st.columns(2)
        with c1:
            st.image(img_rgb,  caption="🟢 Original (Clean)", width="stretch")
        with c2:
            st.image(hazy_rgb, caption=f"🌫️ Hazy (A={A_val:.2f}, t={t_val:.2f})",
                     width="stretch")

        h, w = img_rgb.shape[:2]
        c1m, c2m, c3m, c4m = st.columns(4)
        c1m.metric("Processing Time", f"{elapsed:.1f} ms")
        c2m.metric("Image Size",      f"{w}×{h} px")
        c3m.metric("Atm. Light (A)",  f"{A_val:.2f}")
        c4m.metric("Transmission (t)",f"{t_val:.2f}")

        # Download
        buf = io.BytesIO()
        PILImage.fromarray(hazy_rgb).save(buf, format="PNG")
        st.download_button(
            "⬇️ Download Hazy Image",
            data=buf.getvalue(),
            file_name=f"hazy_A{A_val:.2f}_t{t_val:.2f}.png",
            mime="image/png",
        )

    else:
        # Show random sample thumbnails
        section("📷 Phase 2 Random Sample Thumbnails")
        image_gallery(
            haze_dir,
            pattern="random_sample_*.png",
            n_cols=4,
            label_fn=lambda p: p.stem.replace("random_sample_", "").replace("_", " "),
        )
