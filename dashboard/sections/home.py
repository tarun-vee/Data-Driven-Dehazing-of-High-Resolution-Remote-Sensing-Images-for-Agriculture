"""
Section: Home
M.Tech Research Dashboard — Hybrid Multimodal Agricultural Image Dehazing
"""

import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from dashboard.utils.helpers import hero, section, metric_chips, render_card


def show():
    hero(
        title="Hybrid Multimodal Agricultural Image Dehazing",
        subtitle="Context-Aware Satellite Image Restoration via CV + NLP + Deep Learning",
        badges=[
            {"text": "Computer Vision", "color": "blue"},
            {"text": "Natural Language Processing", "color": "green"},
            {"text": "Multimodal Learning", "color": "purple"},
            {"text": "Remote Sensing", "color": "orange"},
        ],
    )

    # ── Project Info + Peak Results ───────────────────────────────────────────
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### 🎓 Project Information")
        with st.container():
            info = {
                "University":     "School of Engineering & Technology",
                "Programme":      "M.Tech — Computer Network Engineering",
                "Specialisation": "Artificial Intelligence & Machine Learning",
                "Research Area":  "Agricultural Remote Sensing / Image Restoration",
                "Year":           "2025 – 2026",
                "Status":         "✅ All 11 Phases Complete",
            }
            for k, v in info.items():
                c1_, c2_ = st.columns([1, 2])
                c1_.markdown(f"<span style='color:#D1D5DB; font-size:0.85rem;'>{k}</span>",
                             unsafe_allow_html=True)
                c2_.markdown(f"<span style='color:#FFFFFF; font-size:0.85rem; font-weight:600;'>{v}</span>",
                             unsafe_allow_html=True)

    with col2:
        st.markdown("### 🏆 Peak Results")
        st.metric("PSNR", "25.18 dB", "+9.90 dB vs DCP")
        st.metric("SSIM", "0.910",    "+0.260 vs DCP")
        st.metric("MSE",  "0.0101",   "-0.069 vs DCP", delta_color="inverse")

    # ── Abstract ─────────────────────────────────────────────────────────────
    section("📖 Abstract")
    render_card(
        """
        <p style='line-height:1.75; font-size:0.88rem; color:#F3F4F6; margin:0;'>
        This project proposes a novel <strong style='color:#58a6ff;'>Hybrid Multimodal Dehazing
        Network</strong> designed specifically for agricultural remote sensing applications.
        By intersecting <strong style='color:#3fb950;'>Computer Vision (U-Net)</strong> with
        <strong style='color:#d2a8ff;'>Natural Language Processing (DistilBERT)</strong>, the
        network uses <em>semantic textual metadata</em> as a structural prior to guide the optical
        reconstruction of hazy satellite imagery obtained from the <strong>EuroSAT</strong> dataset.
        <br><br>
        The framework drastically outperforms standard dehazing algorithms including
        <em>Dark Channel Prior (DCP)</em>, <em>CLAHE</em>, and <em>pure U-Net architectures</em>,
        achieving a peak PSNR of <strong style='color:#3fb950;'>25.18 dB</strong> and SSIM of
        <strong style='color:#58a6ff;'>0.910</strong> — representing a <strong>+9.9 dB</strong>
        absolute improvement over DCP.
        </p>
        """,
        "blue",
    )

    # ── Statistics Grid ───────────────────────────────────────────────────────
    section("📊 Project Statistics")
    stats = [
        ("7,500",    "Training Images"),
        ("3",        "Agricultural Classes"),
        ("11",       "Completed Phases"),
        ("35.67M",   "Trainable Parameters"),
        ("768-D",    "DistilBERT Embedding"),
        ("128-D",    "Projected Embedding"),
        ("1,024-ch", "U-Net Bottleneck"),
        ("128×128",  "Image Resolution"),
    ]
    cols = st.columns(4)
    for i, (val, lbl) in enumerate(stats):
        with cols[i % 4]:
            st.markdown(
                f"""<div class='stat-card pulse'>
                    <div class='stat-number'>{val}</div>
                    <div class='stat-label'>{lbl}</div>
                </div>
                <div style='height:10px'></div>""",
                unsafe_allow_html=True,
            )

    # ── Research Workflow ─────────────────────────────────────────────────────
    section("🔄 Research Workflow")
    steps = [
        ("🌍", "EuroSAT Dataset"),
        ("🏷️", "Metadata Generation"),
        ("🌫️", "Synthetic Haze"),
        ("🧠", "DistilBERT NLP"),
        ("📐", "Projection Network"),
        ("🏗️", "Hybrid U-Net"),
        ("⚡", "End-to-End Training"),
        ("📊", "Evaluation & Analysis"),
    ]
    cols_wf = st.columns(len(steps))
    for i, (icon, label) in enumerate(steps):
        with cols_wf[i]:
            st.markdown(
                f"""<div style='background:#1a2a4a; border:1px solid #1e3a5f; border-radius:8px;
                    padding:8px 6px; text-align:center; font-size:0.75rem; color:#a8d8ff;'>
                    <div style='font-size:1.2rem;'>{icon}</div>
                    <div style='margin-top:4px; font-weight:600;'>{label}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── Research Objectives ───────────────────────────────────────────────────
    section("🎯 Research Objectives")
    objectives = [
        ("Generate Synthetic Haze",
         "Simulate atmospheric degradation using the physics-based ASM model on EuroSAT agricultural imagery.",
         "blue"),
        ("Classical Baseline Methods",
         "Implement and evaluate DCP and CLAHE as non-learning dehazing benchmarks.",
         "orange"),
        ("NLP Semantic Metadata",
         "Generate rich agricultural text descriptions and encode via frozen DistilBERT (768-D).",
         "purple"),
        ("Projection Network",
         "Design a learnable bridge to compress 768-D language embeddings to 128-D visual-compatible features.",
         "blue"),
        ("Hybrid Architecture",
         "Fuse visual U-Net bottleneck (1024-ch) with semantic projected embeddings (128-ch) at the latent space.",
         "green"),
        ("End-to-End Training",
         "Jointly optimise using L1 + SSIM combined loss while keeping DistilBERT frozen.",
         "green"),
        ("Rigorous Evaluation",
         "Measure PSNR/SSIM/MSE across all methods with paired t-test statistical validation.",
         "orange"),
        ("Research Contributions",
         "Establish a new benchmark for context-aware multimodal image restoration in precision agriculture.",
         "purple"),
    ]
    c1, c2 = st.columns(2)
    for i, (title, desc, color) in enumerate(objectives):
        with (c1 if i % 2 == 0 else c2):
            render_card(f"<h4 style='margin:0 0 6px; font-size:0.9rem;'>{title}</h4>"
                        f"<p style='margin:0; font-size:0.82rem; color:#D1D5DB;'>{desc}</p>",
                        color)

    # ── Key Research Contributions ────────────────────────────────────────────
    section("🌟 Key Research Contributions")
    contribs = [
        ("🔬 Multimodal Fusion",
         "First application of DistilBERT + U-Net channel-wise bottleneck fusion for agricultural satellite image dehazing.",
         "purple"),
        ("📐 Dimensionality Bridge",
         "Novel Projection Network (768→128-D) that aligns NLP latent space with CNN feature space without catastrophic forgetting.",
         "blue"),
        ("🌾 Domain-Specific Dataset",
         "Custom semantic metadata pipeline generating crop-type, NDVI, cultivation pattern, and vegetation type annotations for EuroSAT.",
         "green"),
        ("📈 Statistical Validation",
         "All improvements confirmed via paired t-tests (p < 1e-200) — rigorous academic statistical significance.",
         "orange"),
    ]
    c1, c2, c3, c4 = st.columns(4)
    for col, (icon_title, desc, color) in zip([c1, c2, c3, c4], contribs):
        with col:
            render_card(
                f"<h4 style='font-size:0.88rem; margin:0 0 6px;'>{icon_title}</h4>"
                f"<p style='margin:0; font-size:0.8rem; color:#D1D5DB;'>{desc}</p>",
                color,
            )

    # ── Technology Stack ──────────────────────────────────────────────────────
    section("🛠️ Technology Stack")
    metric_chips([
        {"label": "Python",                  "value": "3.x"},
        {"label": "PyTorch",                 "value": "2.x"},
        {"label": "HuggingFace Transformers","value": "DistilBERT"},
        {"label": "OpenCV",                  "value": "4.x"},
        {"label": "Scikit-learn",            "value": "PCA / Stats"},
        {"label": "Matplotlib / Plotly",     "value": "Viz"},
        {"label": "EuroSAT",                 "value": "Dataset"},
        {"label": "Streamlit",               "value": "Dashboard"},
    ])
