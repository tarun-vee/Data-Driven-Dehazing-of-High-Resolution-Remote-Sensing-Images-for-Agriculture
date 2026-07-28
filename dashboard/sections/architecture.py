"""
Section: Model Architecture
Full architecture diagrams, tensor shapes, and component breakdowns.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import streamlit as st

from dashboard.utils.helpers import (
    hero, section, render_card, GRAPHS_DIR,
)


def show():
    hero(
        "Model Architecture",
        "Hybrid Multimodal U-Net — Full Architecture & Component Diagrams",
        badges=[
            {"text": "U-Net Encoder-Decoder",  "color": "blue"},
            {"text": "NLP Bottleneck Fusion",   "color": "purple"},
            {"text": "1152-ch Fusion Tensor",   "color": "orange"},
        ],
    )

    # ── Auto-discover architecture images ─────────────────────────────────────
    section("🗂️ Architecture Diagrams")
    arch_imgs = []
    for pattern in ["unet*.png", "arch*.png", "model*.png", "feature_map*.png",
                    "network*.png", "architecture*.png"]:
        arch_imgs.extend(GRAPHS_DIR.glob(pattern))
    arch_imgs = sorted(set(arch_imgs))

    if arch_imgs:
        for img_path in arch_imgs:
            st.image(str(img_path),
                     caption=img_path.stem.replace("_", " ").title(),
                     width="stretch")
    else:
        st.info("No architecture diagram images found in `outputs/graphs/`. "
                "Run the architecture visualisation script to generate them.")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏗️ Full Architecture",
        "📐 U-Net Encoder",
        "🧠 NLP Branch",
        "🔗 Fusion Layer",
        "⚡ Tensor Shapes",
    ])

    # ── Tab 1: Full Architecture ──────────────────────────────────────────────
    with tab1:
        st.markdown("### Forward Pass — Full Architecture")
        layers = {
            "Layer":        ["Input", "Enc1 (DoubleConv)", "Pool1", "Enc2", "Pool2",
                             "Enc3", "Pool3", "Enc4", "Pool4", "Bottleneck",
                             "NLP: Proj Net", "NLP: Expand", "Fusion (Cat)",
                             "Dec4", "Dec3", "Dec2", "Dec1", "Output"],
            "Shape":        ["[B,3,128,128]","[B,64,128,128]","[B,64,64,64]",
                             "[B,128,64,64]","[B,128,32,32]","[B,256,32,32]",
                             "[B,256,16,16]","[B,512,16,16]","[B,512,8,8]","[B,1024,8,8]",
                             "[B,128]","[B,128,8,8]","[B,1152,8,8]",
                             "[B,512,16,16]","[B,256,32,32]","[B,128,64,64]",
                             "[B,64,128,128]","[B,3,128,128]"],
            "Channels":     ["3","64","64","128","128","256","256","512",
                             "512","1024","128","128","1152","512","256","128","64","3"],
            "Operation":    ["Input RGB","3→64 DoubleConv","MaxPool2d(2)",
                             "64→128 DoubleConv","MaxPool2d(2)","128→256 DoubleConv",
                             "MaxPool2d(2)","256→512 DoubleConv","MaxPool2d(2)",
                             "512→1024 DoubleConv","768→512→256→128 MLP","Linear(128→8×8×128)",
                             "torch.cat([visual,NLP], dim=1)",
                             "UpConv+Skip","UpConv+Skip","UpConv+Skip","UpConv+Skip",
                             "Conv(64→3)+Sigmoid"],
        }
        st.dataframe(pd.DataFrame(layers), width="stretch", hide_index=True)

    # ── Tab 2: U-Net Encoder ──────────────────────────────────────────────────
    with tab2:
        st.markdown("### DoubleConv Block")
        st.code(
            """Input  [B, C_in,  H, W]
  ↓  Conv2d(C_in → C_out, kernel=3, padding=1)
  ↓  BatchNorm2d(C_out)
  ↓  ReLU(inplace=True)
  ↓  Conv2d(C_out → C_out, kernel=3, padding=1)
  ↓  BatchNorm2d(C_out)
  ↓  ReLU(inplace=True)
Output [B, C_out, H, W]

MaxPool2d(kernel=2, stride=2)  →  halves H and W""",
            language="text",
        )
        render_card(
            "<p style='margin:0; font-size:0.85rem; color:#F3F4F6;'>Two consecutive 3×3 "
            "convolutions with BatchNorm + ReLU prevents the 'checkerboard artefact' common "
            "in single-conv architectures. BatchNorm stabilises training across the wide "
            "range of haze densities in the dataset.</p>",
            "blue",
        )

    # ── Tab 3: NLP Branch ─────────────────────────────────────────────────────
    with tab3:
        st.markdown("### NLP Branch — Text → 8×8×128 Spatial Tensor")
        st.code(
            """Text: "AnnualCrop satellite image, NDVI 0.65, wheat field…"
  ↓  DistilBERT tokenizer  (max_length=512)
  ↓  DistilBERT (6-layer Transformer, FROZEN)
  ↓  CLS token — [B, 768]

Projection Network (trainable):
  ↓  Linear(768 → 512)  + ReLU  + Dropout(0.3)
  ↓  Linear(512 → 256)  + ReLU  + Dropout(0.3)
  ↓  Linear(256 → 128)  + ReLU
  →  Projected Embedding  [B, 128]

Feature Expansion (trainable):
  ↓  Linear(128 → 256)  + ReLU
  ↓  Linear(256 → 512)  + ReLU
  ↓  Linear(512 → 8×8×128)
  ↓  Reshape → [B, 128, 8, 8]
  →  Spatial Semantic Tensor""",
            language="text",
        )

    # ── Tab 4: Fusion Layer ───────────────────────────────────────────────────
    with tab4:
        st.markdown("### Multimodal Fusion — Channel-wise Concatenation")
        st.code(
            """CNN Bottleneck:    [B, 1024,  8, 8]   ← Deep visual features
NLP Spatial:       [B,  128,  8, 8]   ← Projected semantic features
                    ─────────────────
torch.cat(dim=1):  [B, 1152,  8, 8]   ← Unified multimodal tensor
                    ↓
UpConv4(1152 → 512)  → continues through decoder""",
            language="text",
        )
        render_card(
            "<h4 style='color:#f78166; margin:0 0 6px;'>Why Concatenation, not Addition?</h4>"
            "<p style='margin:0; font-size:0.85rem; color:#F3F4F6;'>Concatenation preserves "
            "100% of both modalities independently. Element-wise addition can destructively "
            "interfere where semantic values inadvertently suppress visual geometry — "
            "particularly damaging for fine edge structures at field boundaries.</p>",
            "orange",
        )

    # ── Tab 5: Feature Map Shapes ─────────────────────────────────────────────
    with tab5:
        fmap_img = GRAPHS_DIR / "feature_map_shapes.png"
        if fmap_img.exists():
            st.image(str(fmap_img), caption="Feature Map Shape Analysis",
                     width="stretch")
        else:
            st.info("feature_map_shapes.png not found in outputs/graphs/")

        st.markdown("### Memory & Parameter Summary")
        mem_df = pd.DataFrame({
            "Component":             ["Input", "Encoder (×4)", "Bottleneck",
                                      "NLP Projection", "NLP Expansion", "Fusion",
                                      "Decoder (×4)", "Output"],
            "Peak Tensor Size":      ["3 MB", "~40 MB", "~8 MB",
                                      "<1 MB", "<1 MB", "~9 MB", "~40 MB", "3 MB"],
            "Trainable Parameters":  ["0", "11.7M", "2.4M",
                                      "0.5M", "0.3M", "0", "18.8M", "0.003M"],
        })
        st.dataframe(mem_df, width="stretch", hide_index=True)
