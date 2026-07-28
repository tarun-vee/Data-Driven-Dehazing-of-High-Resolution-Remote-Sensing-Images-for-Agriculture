"""
Section: Training Dashboard
Training curves, hyperparameters, checkpoint info, and design rationale.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dashboard.utils.helpers import (
    hero, section, render_card,
    TRAINING_CURVES_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR,
)


def show():
    hero(
        "Training Dashboard",
        "End-to-End Hybrid Model Training — Phase 9",
        badges=[
            {"text": "Adam Optimizer",   "color": "blue"},
            {"text": "L1 + SSIM Loss",   "color": "green"},
            {"text": "DistilBERT Frozen","color": "purple"},
        ],
    )

    # ── Training Configuration ────────────────────────────────────────────────
    section("⚙️ Training Configuration")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Epochs",        "20")
    c2.metric("Batch Size",    "16")
    c3.metric("Learning Rate", "1e-4")
    c4.metric("Weight Decay",  "1e-5")

    c1b, c2b, c3b, c4b = st.columns(4)
    c1b.metric("Optimizer",      "Adam")
    c2b.metric("Loss Function",  "L1 + SSIM")
    c3b.metric("LR Scheduler",   "ReduceLROnPlateau")
    c4b.metric("Early Stopping", "Patience = 5")

    # ── Parameter Statistics ──────────────────────────────────────────────────
    section("🔢 Parameter Statistics")
    param_df = pd.DataFrame({
        "Component":         ["DistilBERT", "U-Net + Decoder", "Projection Network",
                              "Feature Expansion", "Fusion + Final Conv"],
        "Parameters":        ["66,362,880", "31,042,243", "527,360", "262,272", "3,840,324"],
        "Status":            ["🔒 Frozen", "✅ Trainable", "✅ Trainable",
                              "✅ Trainable", "✅ Trainable"],
        "Memory (MB est.)":  ["253.4", "118.4", "2.0", "1.0", "14.7"],
    })
    st.dataframe(param_df, width="stretch", hide_index=True)

    ct1, ct2, ct3 = st.columns(3)
    ct1.metric("Total Parameters",     "102,035,779")
    ct2.metric("Trainable Parameters", "35,672,899  (34.9%)")
    ct3.metric("Frozen Parameters",    "66,362,880  (65.1% — DistilBERT)")

    # ── Training Curves ───────────────────────────────────────────────────────
    section("📈 Training Curves")
    loss_img = TRAINING_CURVES_DIR / "loss_graph.png"
    lr_img   = TRAINING_CURVES_DIR / "lr_curve.png"

    if loss_img.exists() or lr_img.exists():
        c1, c2 = st.columns(2)
        with c1:
            if loss_img.exists():
                st.image(str(loss_img), caption="Training & Validation Loss",
                         width="stretch")
            else:
                st.warning("loss_graph.png not found in outputs/training_curves/")
        with c2:
            if lr_img.exists():
                st.image(str(lr_img), caption="Learning Rate Schedule",
                         width="stretch")
            else:
                st.warning("lr_curve.png not found in outputs/training_curves/")
    else:
        st.info("Training curve images not found. Generating placeholder chart…")
        epochs     = list(range(1, 21))
        train_loss = [0.95 * (0.82 ** i) for i in epochs]
        val_loss   = [1.00 * (0.84 ** i) for i in epochs]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=train_loss, name="Train Loss",
                                  line=dict(color="#58a6ff", width=2)))
        fig.add_trace(go.Scatter(x=epochs, y=val_loss,   name="Val Loss",
                                  line=dict(color="#3fb950", width=2)))
        fig.update_layout(
            title="Simulated Training Curves (Placeholder)",
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font=dict(color="#D1D5DB"),
            xaxis=dict(title="Epoch", gridcolor="#30363d"),
            yaxis=dict(title="Loss",  gridcolor="#30363d"),
            legend=dict(bgcolor="#161b22"),
        )
        st.plotly_chart(fig, width="stretch")

    # ── Loss Function Details ─────────────────────────────────────────────────
    section("🧮 Combined Loss Function")
    render_card(
        """
        <h4 style='color:#58a6ff; margin:0 0 10px;'>L = L₁ + λ·(1 − SSIM)  where λ = 0.5</h4>
        <div style='display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:4px;'>
            <div>
                <strong style='color:#3fb950;'>L1 Loss (Mean Absolute Error)</strong>
                <p style='margin:4px 0 0; font-size:0.83rem; color:#F3F4F6;'>Enforces absolute
                pixel intensity matching — ensures colour fidelity and prevents hue shifts.
                Alone → blurry reconstructions.</p>
            </div>
            <div>
                <strong style='color:#d2a8ff;'>SSIM Loss (Structural Similarity)</strong>
                <p style='margin:4px 0 0; font-size:0.83rem; color:#F3F4F6;'>Preserves
                perceptual quality, sharp edges, and geometric field boundaries.
                Alone → colour biases and intensity drift.</p>
            </div>
        </div>
        <p style='margin:12px 0 0; font-size:0.82rem; color:#D1D5DB;'>
            Their combination forces simultaneous pixel fidelity (L1) + structural integrity (SSIM)
            — essential for precise agricultural boundary reconstruction.
        </p>
        """,
        "blue",
    )

    # ── Checkpoint Info ───────────────────────────────────────────────────────
    section("💾 Model Checkpoints")
    for fname in ["best_model.pth", "last_model_state.pth"]:
        p = CHECKPOINTS_DIR / fname
        if p.exists():
            size_mb = p.stat().st_size / 1e6
            st.success(f"✅ **{fname}** — {size_mb:.1f} MB")
        else:
            st.warning(f"⚠️ **{fname}** — not found in `outputs/checkpoints/`")

    # ── Design Rationale ──────────────────────────────────────────────────────
    section("🎓 Training Design Rationale")
    strategies = [
        ("🔒 DistilBERT Frozen",
         "DistilBERT's 66.4M parameters are permanently frozen. This prevents catastrophic "
         "forgetting and avoids overfitting the language model to a small 7,500-image dataset. "
         "Only the Projection Network learns to align NLP with visual features.",
         "purple"),
        ("📉 ReduceLROnPlateau",
         "When validation loss plateaus for 3 epochs, the learning rate is halved. "
         "This allows the optimizer to navigate fine-grained multimodal loss landscapes — "
         "especially important near the NLP fusion bottleneck.",
         "blue"),
        ("🛑 Early Stopping",
         "Training halts if validation loss doesn't improve for 5 consecutive epochs, "
         "automatically saving the best checkpoint. Prevents wasted compute and overfitting.",
         "orange"),
        ("⚖️ Adam Optimizer",
         "Adam's per-parameter adaptive learning rates are critical for a multimodal "
         "architecture where the U-Net encoder, Projection Network, and decoder have "
         "very different gradient magnitudes.",
         "green"),
    ]
    c1, c2 = st.columns(2)
    for i, (title, desc, color) in enumerate(strategies):
        with (c1 if i % 2 == 0 else c2):
            render_card(
                f"<h4 style='margin:0 0 6px;'>{title}</h4>"
                f"<p style='margin:0; font-size:0.83rem; color:#F3F4F6;'>{desc}</p>",
                color,
            )

    # ── TensorBoard ───────────────────────────────────────────────────────────
    tb_dir = OUTPUTS_DIR / "tensorboard"
    if tb_dir.exists():
        logs = list(tb_dir.iterdir())
        if logs:
            section("📉 TensorBoard Logs")
            st.info(
                f"TensorBoard logs found at `{tb_dir}`.  \n"
                f"Run: `tensorboard --logdir \"{tb_dir}\"` to launch the TensorBoard UI."
            )
