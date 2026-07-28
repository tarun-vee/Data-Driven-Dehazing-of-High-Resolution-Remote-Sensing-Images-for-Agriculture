"""
Section: About
Project summary, technologies, contributions, future scope, acknowledgements.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import streamlit as st

from dashboard.utils.helpers import hero, section, render_card, metric_chips


def show():
    hero(
        "About This Project",
        "Context-Aware Hybrid Multimodal Agricultural Image Dehazing",
        badges=[
            {"text": "M.Tech Dissertation", "color": "purple"},
            {"text": "AI + CV + NLP",        "color": "blue"},
            {"text": "2025–2026",            "color": "green"},
        ],
    )

    # ── Project Summary ───────────────────────────────────────────────────────
    section("📖 Project Summary")
    render_card(
        """
        <p style='line-height:1.75; font-size:0.88rem; color:#F3F4F6; margin:0 0 10px;'>
        This M.Tech dissertation presents the first application of <strong style='color:#58a6ff;'>
        hybrid multimodal deep learning</strong> for agricultural satellite image dehazing.
        The framework uniquely bridges two traditionally separate research domains —
        <em>Computer Vision</em> and <em>Natural Language Processing</em> — by injecting
        DistilBERT-derived semantic descriptions of agricultural land types directly into
        the latent space of a U-Net image restoration network.
        </p>
        <p style='line-height:1.75; font-size:0.88rem; color:#F3F4F6; margin:0;'>
        The system was trained and evaluated on 7,500 synthetic hazy images derived from
        the EuroSAT satellite dataset across three agricultural classes: <strong>Annual Crop</strong>,
        <strong>Pasture</strong>, and <strong>Permanent Crop</strong>. The Hybrid Model
        achieved <strong style='color:#3fb950;'>PSNR = 25.18 dB</strong> and
        <strong style='color:#58a6ff;'>SSIM = 0.910</strong> — a statistically significant
        improvement confirmed via paired t-tests with p-values near 10⁻²¹⁷.
        </p>
        """,
        "blue",
    )

    # ── Technologies ──────────────────────────────────────────────────────────
    section("🛠️ Technologies Used")
    tech_cols = st.columns(3)
    tech_groups = [
        ("🤖 Deep Learning", [
            ("PyTorch 2.x", "Primary deep learning framework"),
            ("HuggingFace Transformers", "DistilBERT implementation"),
            ("CUDA/CPU", "Hardware acceleration"),
        ], "blue"),
        ("👁️ Computer Vision", [
            ("OpenCV 4.x", "Image processing & DCP implementation"),
            ("scikit-image", "PSNR / SSIM metrics"),
            ("NumPy", "Numerical array operations"),
        ], "green"),
        ("📊 Data & Visualization", [
            ("Pandas", "Metadata management"),
            ("Matplotlib", "Research-quality plots"),
            ("Plotly", "Interactive dashboard charts"),
            ("Streamlit", "Web dashboard framework"),
        ], "purple"),
    ]
    for col, (title, items, color) in zip(tech_cols, tech_groups):
        with col:
            items_html = "".join(
                f"<div style='padding:6px 0; border-bottom:1px solid #1f2937;'>"
                f"<strong style='font-size:0.85rem; color:#FFFFFF;'>{name}</strong>"
                f"<div style='font-size:0.75rem; color:#D1D5DB; margin-top:2px;'>{desc}</div></div>"
                for name, desc in items
            )
            render_card(f"<h4 style='margin:0 0 10px; font-size:1rem;'>{title}</h4>{items_html}", color)

    # ── Research Contributions ────────────────────────────────────────────────
    section("🌟 Research Contributions")
    contributions = [
        ("1", "Hybrid Multimodal Architecture",
         "First integration of DistilBERT semantic embeddings into the U-Net bottleneck "
         "via a learnable Projection Network for satellite image dehazing.",
         "blue"),
        ("2", "Agricultural Semantic Metadata Pipeline",
         "Novel pipeline generating rich NLP descriptions (crop type, NDVI, cultivation "
         "pattern, vegetation density) for EuroSAT agricultural imagery.",
         "green"),
        ("3", "Cross-Modal Projection Network",
         "Efficient 768→128-D projection head that aligns NLP latent space with CNN "
         "visual feature space without catastrophic forgetting.",
         "purple"),
        ("4", "Statistical Validation Framework",
         "Rigorous paired t-test evaluation confirming statistically significant "
         "improvements across all three metrics (p < 10⁻²⁰⁰).",
         "orange"),
    ]
    c1, c2 = st.columns(2)
    for i, (num, title, desc, color) in enumerate(contributions):
        with (c1 if i % 2 == 0 else c2):
            num_color = {"blue": "#58a6ff", "green": "#3fb950", "purple": "#d2a8ff", "orange": "#f78166"}[color]
            render_card(
                f"<div style='display:flex; align-items:flex-start; gap:12px;'>"
                f"  <div style='font-size:1.6rem; font-weight:700; color:{num_color}; line-height:1;'>{num}</div>"
                f"  <div>"
                f"    <h4 style='margin:0 0 4px; font-size:0.95rem; color:#FFFFFF;'>{title}</h4>"
                f"    <p style='margin:0; font-size:0.82rem; color:#D1D5DB;'>{desc}</p>"
                f"  </div>"
                f"</div>",
                color,
            )

    # ── Future Scope ──────────────────────────────────────────────────────────
    section("🚀 Future Scope")
    future_items = [
        ("🌍 Real-World Imagery",  "Extend to Landsat-9 and Sentinel-2 real hazy images for operational agricultural monitoring."),
        ("🤖 Vision Transformers", "Replace U-Net with ViT-based architectures (Swin Transformer) for global context modelling."),
        ("🔗 CLIP/BLIP Alignment", "Leverage zero-shot vision-language models for few-shot cross-domain dehazing generalization."),
        ("📱 Edge Deployment",     "Quantize and prune the model for deployment on embedded satellite ground stations (Raspberry Pi / NVIDIA Jetson)."),
        ("🛰️ Multi-Spectral Bands", "Incorporate NIR and SWIR spectral bands for improved NDVI-guided structural reconstruction."),
        ("🌐 Web API Service",     "Wrap the inference pipeline in a REST API for integration with agricultural decision-support systems."),
    ]
    c1, c2 = st.columns(2)
    for i, (title, desc) in enumerate(future_items):
        with (c1 if i % 2 == 0 else c2):
            render_card(
                f"<h4 style='margin:0 0 4px; font-size:0.9rem; color:#a8d8ff;'>{title}</h4>"
                f"<p style='margin:0; font-size:0.82rem; color:#D1D5DB;'>{desc}</p>",
                "blue",
            )

    # ── Results Summary ───────────────────────────────────────────────────────
    section("🏆 Final Results Summary")
    results_df = pd.DataFrame({
        "Method":      ["DCP", "DCP + CLAHE", "U-Net", "Hybrid Model (Ours)"],
        "PSNR (dB)":   [15.28, 16.90, 22.62, 25.18],
        "SSIM":        [0.650, 0.710, 0.840, 0.910],
        "MSE":         [0.0796, 0.0587, 0.0201, 0.0101],
        "vs DCP PSNR": ["+0.00", "+1.62", "+7.34", "+9.90"],
    })
    st.dataframe(results_df, width="stretch", hide_index=True)

    # ── Acknowledgements ──────────────────────────────────────────────────────
    section("🙏 Acknowledgements")
    render_card(
        """
        <p style='font-size:0.85rem; color:#F3F4F6; line-height:1.7; margin:0 0 10px;'>
        This research was conducted as part of the M.Tech programme in Computer Network Engineering
        (specialisation: Artificial Intelligence & Machine Learning).<br>
        The author acknowledges the following open-source projects and datasets:
        </p>
        <ul style='font-size:0.82rem; color:#D1D5DB; line-height:1.7; margin:0; padding-left:20px;'>
            <li><strong style='color:#F3F4F6;'>EuroSAT</strong> — Helber et al., 2019 (Sentinel-2 satellite imagery dataset)</li>
            <li><strong style='color:#F3F4F6;'>DistilBERT</strong> — Sanh et al., 2019 (HuggingFace Transformers)</li>
            <li><strong style='color:#F3F4F6;'>U-Net</strong> — Ronneberger et al., 2015 (medical image segmentation architecture)</li>
            <li><strong style='color:#F3F4F6;'>PyTorch</strong> — Facebook AI Research (deep learning framework)</li>
            <li><strong style='color:#F3F4F6;'>scikit-image</strong> — Image quality metrics library</li>
            <li><strong style='color:#F3F4F6;'>Streamlit</strong> — Dashboard framework</li>
        </ul>
        """,
        "green",
    )

    # ── Citation ──────────────────────────────────────────────────────────────
    section("📖 Citation")
    st.code(
        """@mastersthesis{agridehaze2026,
  title  = {Context-Aware Multimodal Agricultural Image Dehazing via U-Net and DistilBERT Fusion},
  author = {[Author Name]},
  year   = {2026},
  school = {School of Engineering & Technology},
  type   = {M.Tech Dissertation},
  note   = {Computer Vision + NLP + Deep Learning + Multimodal Learning}
}""",
        language="bibtex",
    )

    st.markdown(
        """<div style='text-align:center; color:#D1D5DB; font-size:0.75rem; margin-top:40px;
                      padding-top:20px; border-top:1px solid #30363d;'>
           🌾 AgriDehaze Research Dashboard &nbsp;|&nbsp; MIT License &nbsp;|&nbsp; M.Tech 2025–2026
           </div>""",
        unsafe_allow_html=True,
    )
