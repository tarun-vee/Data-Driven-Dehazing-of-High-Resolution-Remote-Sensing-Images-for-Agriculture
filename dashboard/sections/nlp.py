"""
Section: NLP Pipeline Dashboard
DistilBERT, Projection Network, PCA visualizations, embedding statistics.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.utils.helpers import (
    hero, section, render_card,
    load_metadata_text, load_embedding_map,
    GRAPHS_DIR, EMBEDDINGS_DIR, PROJECTED_DIR,
)


def _plot_pca(npy_path: Path, title: str):
    """Interactive Plotly PCA scatter from a .npy embedding file."""
    try:
        import plotly.graph_objects as go
        from sklearn.decomposition import PCA

        embs = np.load(str(npy_path))
        n    = min(2000, len(embs))
        pca  = PCA(n_components=2)
        red  = pca.fit_transform(embs[:n])

        # Try class labels
        map_df = load_embedding_map()
        labels = map_df["class_label"].values[:n] if not map_df.empty and "class_label" in map_df else None

        fig = go.Figure()
        if labels is not None:
            for cls, color in [("AnnualCrop","#58a6ff"),("Pasture","#3fb950"),("PermanentCrop","#d2a8ff")]:
                mask = labels == cls
                if mask.any():
                    fig.add_trace(go.Scatter(
                        x=red[mask,0], y=red[mask,1],
                        mode="markers", name=cls,
                        marker=dict(color=color, size=4, opacity=0.65),
                    ))
        else:
            fig.add_trace(go.Scatter(
                x=red[:,0], y=red[:,1], mode="markers",
                marker=dict(color="#58a6ff", size=4, opacity=0.55),
            ))
        fig.update_layout(
            title=title,
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font=dict(color="#D1D5DB"),
            xaxis=dict(title=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", gridcolor="#30363d"),
            yaxis=dict(title=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", gridcolor="#30363d"),
            legend=dict(bgcolor="#161b22"),
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.warning(f"Could not generate interactive PCA: {e}")


def show():
    hero(
        "NLP Pipeline Dashboard",
        "DistilBERT → Projection Network → 128-D Semantic Embedding",
        badges=[
            {"text": "DistilBERT (frozen)", "color": "purple"},
            {"text": "768-D → 128-D",       "color": "blue"},
            {"text": "PCA Visualization",   "color": "green"},
        ],
    )

    # ── Pipeline Architecture ─────────────────────────────────────────────────
    section("🧠 NLP Pipeline Architecture")
    steps = [
        ("📝", "Semantic Text",      "Agricultural metadata"),
        ("🔤", "DistilBERT",         "Frozen, 66.4M params"),
        ("📐", "CLS Token",          "768-D embedding"),
        ("⚙️", "Projection Network", "768→512→256→128"),
        ("🎯", "128-D Feature",      "Ready for fusion"),
    ]
    cols = st.columns(len(steps))
    for col, (icon, label, sub) in zip(cols, steps):
        with col:
            st.markdown(
                f"""<div style='background:#1a2a4a; border:1px solid #1e3a5f; border-radius:8px;
                    padding:10px 6px; text-align:center;'>
                    <div style='font-size:1.4rem;'>{icon}</div>
                    <div style='font-size:0.8rem; font-weight:600; color:#a8d8ff; margin-top:4px;'>{label}</div>
                    <div style='font-size:0.7rem; color:#D1D5DB; margin-top:2px;'>{sub}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── Embedding Statistics ──────────────────────────────────────────────────
    section("📊 Embedding Statistics")
    dist_npy = EMBEDDINGS_DIR / "distilbert_embeddings.npy"
    proj_npy = PROJECTED_DIR  / "projected_embeddings.npy"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🔤 DistilBERT Embeddings")
        distilbert_info = {
            "Model":        "distilbert-base-uncased",
            "Architecture": "6-layer Transformer",
            "Parameters":   "66,362,880 (frozen)",
            "Output Dim":   "768-D CLS token vector",
            "Status":       "✅ Pre-computed & saved",
        }
        for k, v in distilbert_info.items():
            ka, va = st.columns([1, 2])
            ka.markdown(f"<span style='color:#D1D5DB; font-size:0.82rem;'>{k}</span>",
                        unsafe_allow_html=True)
            va.markdown(f"<span style='color:#FFFFFF; font-size:0.82rem;'>{v}</span>",
                        unsafe_allow_html=True)

        if dist_npy.exists():
            embs = np.load(str(dist_npy))
            st.success(f"✅ Shape: **{embs.shape}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean",  f"{np.mean(embs):.4f}")
            m2.metric("Std",   f"{np.std(embs):.4f}")
            m3.metric("Size",  f"{embs.nbytes/1e6:.1f} MB")
        else:
            st.warning("distilbert_embeddings.npy not found.")

    with col2:
        st.markdown("#### ⚙️ Projection Network")
        proj_info = {
            "Input":        "768-D DistilBERT embedding",
            "Layer 1":      "Linear(768→512) + ReLU + Dropout(0.3)",
            "Layer 2":      "Linear(512→256) + ReLU + Dropout(0.3)",
            "Output Layer": "Linear(256→128) + ReLU",
            "Parameters":   "527,360 (trainable)",
        }
        for k, v in proj_info.items():
            ka, va = st.columns([1, 2])
            ka.markdown(f"<span style='color:#D1D5DB; font-size:0.82rem;'>{k}</span>",
                        unsafe_allow_html=True)
            va.markdown(f"<span style='color:#FFFFFF; font-size:0.82rem;'>{v}</span>",
                        unsafe_allow_html=True)

        if proj_npy.exists():
            proj = np.load(str(proj_npy))
            st.success(f"✅ Shape: **{proj.shape}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean", f"{np.mean(proj):.4f}")
            m2.metric("Std",  f"{np.std(proj):.4f}")
            m3.metric("Dims", "128-D")
        else:
            st.warning("projected_embeddings.npy not found.")

    # ── PCA Visualizations ────────────────────────────────────────────────────
    section("📐 Embedding Space (PCA)")
    tab1, tab2 = st.tabs(["DistilBERT PCA", "Projected Embedding PCA"])

    with tab1:
        bert_pca_img = GRAPHS_DIR / "bert_embedding_distribution.png"
        if bert_pca_img.exists():
            st.image(str(bert_pca_img),
                     caption="PCA of DistilBERT 768-D Embeddings",
                     width="stretch")
        elif dist_npy.exists():
            _plot_pca(dist_npy, "PCA of DistilBERT 768-D Embeddings")
        else:
            st.info("DistilBERT PCA not available.")

    with tab2:
        proj_pca_img = GRAPHS_DIR / "projection_embedding_distribution.png"
        if proj_pca_img.exists():
            st.image(str(proj_pca_img),
                     caption="PCA of Projected 128-D Embeddings",
                     width="stretch")
        elif proj_npy.exists():
            _plot_pca(proj_npy, "PCA of Projected 128-D Embeddings")
        else:
            st.info("Projected embedding PCA not available.")

    # ── Metadata Text Examples ────────────────────────────────────────────────
    section("📝 Semantic Metadata Examples")
    meta_text = load_metadata_text()

    if not meta_text.empty:
        cls_pick = st.selectbox(
            "Class", ["AnnualCrop", "Pasture", "PermanentCrop"],
            key="nlp_cls_pick",
        )
        df_cls = (meta_text[meta_text["class_label"] == cls_pick]
                  if "class_label" in meta_text.columns else meta_text).head(3)

        for _, row in df_cls.iterrows():
            # Find the main text column
            text_col = next(
                (c for c in ["semantic_description","text","description","metadata_text"]
                 if c in row.index and pd.notna(row[c])),
                None,
            )
            img_name = row.get("image_name", "Unknown")
            text_val = str(row[text_col]) if text_col else str(dict(row))
            render_card(
                f"<h4 style='color:#a8d8ff; margin:0 0 6px; font-size:0.88rem;'>🖼️ {img_name}</h4>"
                f"<p style='margin:0; font-size:0.82rem; color:#F3F4F6; line-height:1.65;'>"
                f"{text_val[:600]}{'…' if len(text_val)>600 else ''}</p>",
                "blue",
            )
    else:
        st.info("metadata_text.csv not found. Run Phase 5 to generate semantic metadata.")

    # ── How NLP Helps Dehazing ────────────────────────────────────────────────
    section("🔗 How NLP Supports Image Dehazing")
    with st.expander("📖 Mechanism Explained", expanded=True):
        st.markdown(
            """
            1. **Text → DistilBERT**: Agricultural metadata (crop type, NDVI, cultivation pattern)
               is encoded into a 768-D semantic vector by the frozen DistilBERT transformer.

            2. **768-D → 128-D Projection**: The Projection Network compresses this to a compact
               128-D representation compatible with U-Net visual feature dimensions.

            3. **Feature Expansion**: The 128-D vector is expanded to an **8×8×128** spatial tensor
               matching the U-Net bottleneck's spatial resolution.

            4. **Channel-wise Concatenation**: Fused as `[1024 visual + 128 semantic] = 1152-channel`
               tensor at the bottleneck — the decoder now has explicit knowledge of crop type.

            5. **Result**: **+2.56 dB PSNR** improvement over U-Net alone, with statistically
               significant p-values near **1e-217**.
            """
        )
