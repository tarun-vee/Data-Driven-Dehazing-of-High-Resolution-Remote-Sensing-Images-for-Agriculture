"""
Section: Evaluation Dashboard
Interactive metrics: PSNR/SSIM/MSE, class-wise, ablation, statistical analysis.
"""

import sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dashboard.utils.helpers import (
    hero, section, render_card, load_raw_metrics,
    GRAPHS_DIR, OUTPUTS_DIR,
)

MODELS = ["DCP", "DCP+CLAHE", "U-Net", "Hybrid"]
COLORS = ["#f78166", "#e3b341", "#58a6ff", "#3fb950"]

BENCH = {
    "Model":    MODELS,
    "PSNR":     [15.282, 16.901, 22.620, 25.181],
    "SSIM":     [0.650,  0.710,  0.840,  0.910],
    "MSE":      [0.0796, 0.0587, 0.0201, 0.0101],
    "Time (s)": [0.080,  0.120,  0.040,  0.060],
}

CLASS_BENCH = {
    "AnnualCrop":    {"Model":["DCP","U-Net","Hybrid"],"PSNR":[15.343,22.745,25.292],"SSIM":[0.645,0.840,0.909],"MSE":[0.0801,0.0201,0.0101]},
    "Pasture":       {"Model":["DCP","U-Net","Hybrid"],"PSNR":[15.222,22.595,25.282],"SSIM":[0.657,0.839,0.909],"MSE":[0.0788,0.0199,0.0100]},
    "PermanentCrop": {"Model":["DCP","U-Net","Hybrid"],"PSNR":[15.281,22.518,24.969],"SSIM":[0.650,0.842,0.911],"MSE":[0.0800,0.0204,0.0101]},
}


def _bar(title, x, y, ylabel, colors):
    fig = go.Figure(go.Bar(
        x=x, y=y, marker_color=colors,
        text=[f"{v:.3f}" for v in y], textposition="outside",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color="#FFFFFF", size=13)),
        paper_bgcolor="#161b22", plot_bgcolor="#161b22",
        font=dict(color="#D1D5DB"),
        yaxis=dict(title=ylabel, gridcolor="#30363d"),
        xaxis=dict(gridcolor="#30363d"),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def show():
    hero(
        "Evaluation Dashboard",
        "Comprehensive Comparison: DCP | CLAHE | U-Net | Hybrid Model",
        badges=[
            {"text": "PSNR",               "color": "blue"},
            {"text": "SSIM",               "color": "green"},
            {"text": "MSE",                "color": "purple"},
            {"text": "Statistical Tests",  "color": "orange"},
        ],
    )

    # ── Summary metrics ───────────────────────────────────────────────────────
    section("🏆 Key Results — Hybrid Model")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hybrid PSNR",    "25.18 dB",   "+9.90 vs DCP")
    c2.metric("Hybrid SSIM",    "0.910",       "+0.260 vs DCP")
    c3.metric("Hybrid MSE",     "0.0101",      "-0.069 vs DCP", delta_color="inverse")
    c4.metric("Inference Speed","~60 ms/img",  "16 FPS")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overall Charts",
        "🌾 Class-wise Analysis",
        "🔬 Ablation Study",
        "📉 Statistical Analysis",
        "📋 Raw Metrics",
    ])

    # ── Tab 1: Overall ────────────────────────────────────────────────────────
    with tab1:
        psnr_img = GRAPHS_DIR / "overall_psnr.png"
        ssim_img = GRAPHS_DIR / "overall_ssim.png"
        mse_img  = GRAPHS_DIR / "overall_mse.png"
        rt_img   = GRAPHS_DIR / "inference_time.png"

        if psnr_img.exists():
            c1, c2 = st.columns(2)
            with c1:
                st.image(str(psnr_img), caption="Overall PSNR Comparison", width="stretch")
                st.image(str(mse_img),  caption="Overall MSE Comparison",  width="stretch")
            with c2:
                st.image(str(ssim_img), caption="Overall SSIM Comparison", width="stretch")
                if rt_img.exists():
                    st.image(str(rt_img), caption="Inference Time",         width="stretch")
        else:
            # Dynamic Plotly charts
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    _bar("PSNR (dB) — Higher is better", MODELS, BENCH["PSNR"], "PSNR (dB)", COLORS),
                    width="stretch",
                )
                st.plotly_chart(
                    _bar("MSE — Lower is better", MODELS, BENCH["MSE"], "MSE", COLORS),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    _bar("SSIM — Higher is better", MODELS, BENCH["SSIM"], "SSIM", COLORS),
                    width="stretch",
                )
                st.plotly_chart(
                    _bar("Inference Time (s)", MODELS, BENCH["Time (s)"], "Seconds", COLORS),
                    width="stretch",
                )

        st.markdown("### 📋 Overall Benchmark Table")
        st.dataframe(pd.DataFrame(BENCH), width="stretch", hide_index=True)

    # ── Tab 2: Class-wise ─────────────────────────────────────────────────────
    with tab2:
        psnr_cls = GRAPHS_DIR / "per_class_psnr.png"
        ssim_cls = GRAPHS_DIR / "per_class_ssim.png"
        mse_cls  = GRAPHS_DIR / "per_class_mse.png"

        if psnr_cls.exists():
            c1, c2, c3 = st.columns(3)
            with c1: st.image(str(psnr_cls), caption="Per-class PSNR", width="stretch")
            with c2: st.image(str(ssim_cls), caption="Per-class SSIM", width="stretch")
            with c3: st.image(str(mse_cls),  caption="Per-class MSE",  width="stretch")

        cls_sel = st.selectbox("Select Class", list(CLASS_BENCH.keys()), key="eval_cls")
        data    = CLASS_BENCH[cls_sel]
        st.markdown(f"#### {cls_sel} Detailed Results")
        st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)

        fig = go.Figure()
        for metric, color in [("PSNR", "#58a6ff"), ("SSIM", "#3fb950")]:
            fig.add_trace(go.Bar(
                name=metric, x=data["Model"], y=data[metric],
                marker_color=color,
                text=[f"{v:.3f}" for v in data[metric]], textposition="outside",
            ))
        fig.update_layout(
            barmode="group", paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font=dict(color="#D1D5DB"), yaxis=dict(gridcolor="#30363d"),
            legend=dict(bgcolor="#161b22"), margin=dict(l=20,r=20,t=30,b=20),
        )
        st.plotly_chart(fig, width="stretch")

    # ── Tab 3: Ablation ───────────────────────────────────────────────────────
    with tab3:
        section("🔬 Ablation — Contribution of Semantic Metadata")
        abl_df = pd.DataFrame({
            "Configuration":    ["U-Net (No NLP)", "U-Net + Random Emb", "U-Net + Proj Emb (Ours)"],
            "PSNR (dB)":        [22.620, 23.012, 25.181],
            "SSIM":             [0.840,  0.862,  0.910],
            "MSE":              [0.0201, 0.0178, 0.0101],
            "NLP Contribution": ["None", "Partial", "Full"],
        })
        st.dataframe(abl_df, width="stretch", hide_index=True)

        fig2 = go.Figure()
        for metric, color in [("PSNR (dB)", "#58a6ff"), ("SSIM", "#3fb950")]:
            vals = abl_df[metric].tolist()
            fig2.add_trace(go.Bar(
                name=metric, x=abl_df["Configuration"].tolist(), y=vals,
                marker_color=color, text=[f"{v:.3f}" for v in vals], textposition="outside",
            ))
        fig2.update_layout(
            barmode="group", title="Ablation: Impact of Semantic Embedding",
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font=dict(color="#D1D5DB"), yaxis=dict(gridcolor="#30363d"),
            legend=dict(bgcolor="#161b22"),
        )
        st.plotly_chart(fig2, width="stretch")

        render_card(
            "<h4 style='color:#3fb950; margin:0 0 6px;'>Key Insight</h4>"
            "<p style='margin:0; font-size:0.85rem; color:#F3F4F6;'>Random embeddings yield only "
            "+0.39 dB, whereas the fully trained 128-D projected embedding (our contribution) "
            "yields <strong>+2.56 dB</strong> over U-Net alone — confirming that "
            "<em>semantic alignment</em>, not channel count, drives the improvement.</p>",
            "green",
        )

    # ── Tab 4: Statistical ────────────────────────────────────────────────────
    with tab4:
        stats_path = OUTPUTS_DIR / "statistical_analysis" / "stats_report.md"
        if stats_path.exists():
            st.markdown(stats_path.read_text(encoding="utf-8"))
        
        st.markdown("### Paired t-test Results (U-Net vs Hybrid)")
        ttest_df = pd.DataFrame({
            "Metric":     ["PSNR", "SSIM", "MSE"],
            "t-statistic":[-89.3356, -78.7371, 85.7640],
            "p-value":    ["1.097e-217", "5.901e-202", "1.380e-212"],
            "Significant (p < 0.05)": ["✅ Yes", "✅ Yes", "✅ Yes"],
        })
        st.dataframe(ttest_df, width="stretch", hide_index=True)

        render_card(
            "<h4 style='color:#58a6ff; margin:0 0 6px;'>Statistical Significance</h4>"
            "<p style='margin:0; font-size:0.85rem; color:#F3F4F6;'>All p-values are far below "
            "0.001, conclusively rejecting the null hypothesis and confirming that the semantic "
            "embedding provides genuine, measurable empirical improvements — not statistical noise.</p>",
            "blue",
        )

        st.markdown("### PSNR Distribution Statistics")
        dist_df = pd.DataFrame({
            "Model":   ["DCP", "DCP+CLAHE", "U-Net", "Hybrid"],
            "Mean":    [15.282, 16.901, 22.620, 25.181],
            "Median":  [15.420, 17.040, 22.561, 25.080],
            "Std Dev": [1.378,  1.400,  1.215,  1.318],
            "Min":     [11.246, 13.216, 19.425, 21.623],
            "Max":     [18.840, 20.825, 25.645, 28.743],
        })
        st.dataframe(dist_df, width="stretch", hide_index=True)

    # ── Tab 5: Raw Metrics ────────────────────────────────────────────────────
    with tab5:
        raw = load_raw_metrics()
        if not raw.empty:
            st.success(f"✅ Loaded **{len(raw):,}** records from evaluation CSV.")
            model_cols = raw["model"].unique().tolist() if "model" in raw.columns else []
            model_filter = st.multiselect("Filter by Model", model_cols,
                                          default=model_cols, key="eval_raw_filter")
            n_rows = st.number_input("Rows to show", 10, 1000, 100, key="eval_n_rows")

            disp = raw.copy()
            if model_filter and "model" in disp.columns:
                disp = disp[disp["model"].isin(model_filter)]
            st.dataframe(disp.head(int(n_rows)), width="stretch", hide_index=True)

            buf = io.BytesIO()
            raw.to_csv(buf, index=False)
            st.download_button("⬇️ Download Full Metrics CSV",
                               buf.getvalue(), "raw_metrics.csv", "text/csv")
        else:
            st.warning("`outputs/evaluation/raw_metrics.csv` not found.")
            st.info("Run `evaluation_pipeline.py` to generate evaluation results.")
