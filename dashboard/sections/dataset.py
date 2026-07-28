"""
Section: Dataset Explorer
Browse EuroSAT images, metadata, class distribution, and semantic descriptions.
"""

import sys, os, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import pandas as pd

from dashboard.utils.helpers import (
    hero, section, render_card, safe_image, image_gallery,
    load_metadata, load_metadata_text,
    DATASET_DIR, GRAPHS_DIR,
)

CLASS_COLORS = {
    "AnnualCrop":    "#58a6ff",
    "Pasture":       "#3fb950",
    "PermanentCrop": "#d2a8ff",
}


def show():
    hero(
        "Dataset Explorer",
        "EuroSAT Agricultural Subset — 7,500 Satellite Images, 3 Classes",
        badges=[
            {"text": "AnnualCrop",    "color": "blue"},
            {"text": "Pasture",       "color": "green"},
            {"text": "PermanentCrop", "color": "purple"},
        ],
    )

    metadata = load_metadata()

    # ── Overview Metrics ──────────────────────────────────────────────────────
    section("📋 Dataset Overview")
    if not metadata.empty:
        total   = len(metadata)
        n_train = int(metadata["split"].eq("train").sum()) if "split" in metadata.columns else "—"
        n_test  = int(metadata["split"].eq("test").sum())  if "split" in metadata.columns else "—"
        n_val   = int(metadata["split"].eq("val").sum())   if "split" in metadata.columns else "—"
    else:
        total, n_train, n_test, n_val = 7500, 5250, 1125, 1125

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Images", total)
    c2.metric("Train Split",  n_train)
    c3.metric("Test Split",   n_test)
    c4.metric("Val Split",    n_val)
    c5.metric("Classes",      3)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Distribution",
        "🖼️ Browse Images",
        "🔍 Search & Filter",
        "📝 Metadata Viewer",
    ])

    # ── Tab 1: Distribution ───────────────────────────────────────────────────
    with tab1:
        c_img = GRAPHS_DIR / "class_distribution.png"
        if c_img.exists():
            st.image(str(c_img), caption="Class Distribution", width="stretch")
        else:
            st.info("Class distribution chart not found. Run the dataset pipeline to generate it.")

        if not metadata.empty and "class_label" in metadata.columns:
            st.markdown("#### Per-Class Breakdown")
            for cls, grp in metadata.groupby("class_label"):
                color = CLASS_COLORS.get(cls, "#58a6ff")
                pct   = len(grp) / len(metadata) * 100
                st.markdown(
                    f"<div style='margin:8px 0;'>"
                    f"  <div style='display:flex; justify-content:space-between;"
                    f"              font-size:0.82rem; color:#F3F4F6; margin-bottom:3px;'>"
                    f"    <span style='color:{color}; font-weight:600;'>{cls}</span>"
                    f"    <span>{len(grp):,} images ({pct:.1f}%)</span>"
                    f"  </div>"
                    f"  <div style='background:#0d1117; border-radius:4px; height:8px; overflow:hidden;'>"
                    f"    <div style='background:{color}; width:{pct}%; height:100%; border-radius:4px;'></div>"
                    f"  </div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── Tab 2: Browse Images ──────────────────────────────────────────────────
    with tab2:
        st.markdown("#### Random Sample Gallery")
        filter_cls = st.selectbox(
            "Filter by Class", ["All", "AnnualCrop", "Pasture", "PermanentCrop"],
            key="ds_gallery_cls",
        )
        n_show = st.slider("Number of images", 4, 24, 12, step=4, key="ds_n_show")

        if st.button("🔀 Refresh Sample", key="ds_refresh"):
            st.rerun()

        # Gather image paths from dataset directory
        all_paths = []
        if DATASET_DIR.exists():
            for cls_dir in ["AnnualCrop", "Pasture", "PermanentCrop"]:
                if filter_cls not in ("All", cls_dir):
                    continue
                cls_path = DATASET_DIR / cls_dir
                if cls_path.exists():
                    all_paths.extend((cls_dir, f) for ext in ("*.jpg", "*.png", "*.tif")
                                     for f in cls_path.glob(ext))

        if all_paths:
            sample    = random.sample(all_paths, min(n_show, len(all_paths)))
            grid_cols = st.columns(4)
            for i, (cls, img_path) in enumerate(sample):
                with grid_cols[i % 4]:
                    st.image(str(img_path), caption=f"{cls}\n{img_path.name}",
                             width="stretch")
        else:
            # Fall back to haze comparison thumbnails
            haze_dir = GRAPHS_DIR / "haze_comparisons"
            thumbs   = sorted(haze_dir.glob("random_sample_*.png")) if haze_dir.exists() else []
            if thumbs:
                grid_cols = st.columns(4)
                for i, p in enumerate(thumbs[:n_show]):
                    parts = p.stem.replace("random_sample_", "").rsplit("_", 1)
                    cls   = parts[0] if parts else "Sample"
                    with grid_cols[i % 4]:
                        st.image(str(p), caption=cls, width="stretch")
            else:
                st.warning("Dataset images not found. Ensure the `dataset/` folder exists at project root.")

    # ── Tab 3: Search & Filter ────────────────────────────────────────────────
    with tab3:
        if not metadata.empty:
            search_q    = st.text_input("🔍 Search by image name",
                                        placeholder="e.g., AnnualCrop_00001",
                                        key="ds_search")
            cls_filter  = st.multiselect(
                "Filter Classes",
                ["AnnualCrop", "Pasture", "PermanentCrop"],
                default=["AnnualCrop", "Pasture", "PermanentCrop"],
                key="ds_cls_filter",
            )
            split_filter = st.selectbox("Split", ["All", "train", "test", "val"],
                                        key="ds_split_filter")

            filtered = metadata.copy()
            if cls_filter and "class_label" in filtered.columns:
                filtered = filtered[filtered["class_label"].isin(cls_filter)]
            if split_filter != "All" and "split" in filtered.columns:
                filtered = filtered[filtered["split"] == split_filter]
            if search_q and "image_name" in filtered.columns:
                filtered = filtered[
                    filtered["image_name"].str.contains(search_q, case=False, na=False)
                ]

            st.info(f"**{len(filtered):,}** images match your filters.")
            st.dataframe(filtered.head(200), width="stretch", hide_index=True)
        else:
            st.warning("metadata.csv not found at project root.")
            st.info("Run the dataset pipeline to generate `metadata.csv`.")

    # ── Tab 4: Semantic Metadata ──────────────────────────────────────────────
    with tab4:
        st.markdown("#### Semantic Metadata (`metadata_text.csv`)")
        meta_text = load_metadata_text()

        if not meta_text.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Records", len(meta_text))
            c2.metric("Columns",       len(meta_text.columns))
            c3.metric("Memory",        f"{meta_text.memory_usage(deep=True).sum()/1e6:.1f} MB")

            with st.expander("📋 Available Columns"):
                st.code(", ".join(meta_text.columns.tolist()), language="text")

            st.markdown("#### Sample Records")
            n_sample = st.slider("Records to display", 5, 100, 20, key="meta_slider")
            cls_pick = st.selectbox(
                "Class", ["All", "AnnualCrop", "Pasture", "PermanentCrop"],
                key="meta_cls_pick",
            )
            df_show = meta_text.copy()
            if cls_pick != "All" and "class_label" in df_show.columns:
                df_show = df_show[df_show["class_label"] == cls_pick]
            st.dataframe(df_show.head(n_sample), width="stretch", hide_index=True)

            # Full record viewer
            st.markdown("#### Full Record Viewer")
            if "image_name" in meta_text.columns:
                search_img = st.text_input("Enter image name", key="record_search")
                if search_img:
                    row = meta_text[
                        meta_text["image_name"].str.contains(search_img, case=False, na=False)
                    ]
                    if not row.empty:
                        r = row.iloc[0]
                        with st.expander(f"📄 Record: {r.get('image_name', 'Unknown')}",
                                         expanded=True):
                            for col_name in meta_text.columns:
                                val = r[col_name]
                                if pd.notna(val) and str(val).strip():
                                    st.markdown(f"**{col_name}:** {val}")
                    else:
                        st.info("No matching record found.")
        else:
            st.warning("metadata_text.csv not found at project root.")
            st.info("Run Phase 5 to generate semantic metadata.")
