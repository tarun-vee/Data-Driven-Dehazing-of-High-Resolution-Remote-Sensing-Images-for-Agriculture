"""
Section: Reports & Documentation
Auto-discover and render all reports, markdown files, and text docs.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from dashboard.utils.helpers import hero, section, REPORTS_DIR, OUTPUTS_DIR, PROJECT_ROOT


def _read_text(p: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return p.read_text(encoding=enc)
        except Exception:
            continue
    return "⚠️ Could not read file."


def show():
    hero(
        "Reports & Documentation",
        "Phase Reports • Dissertation Chapters • Technical Documentation",
        badges=[
            {"text": "Markdown Viewer",      "color": "blue"},
            {"text": "Download Support",     "color": "green"},
            {"text": "Auto-Discovery",       "color": "purple"},
        ],
    )

    # ── Auto-discover all report files ────────────────────────────────────────
    search_dirs = [
        ("Phase Reports",           REPORTS_DIR),
        ("Statistical Analysis",    OUTPUTS_DIR / "statistical_analysis"),
        ("Project Root (*.md)",     PROJECT_ROOT),
    ]

    report_groups = {}
    for group_name, search_dir in search_dirs:
        if not search_dir.exists():
            continue
        files = []
        for ext in ["*.md", "*.txt"]:
            depth_1  = list(search_dir.glob(ext))
            files.extend(depth_1)
        files = sorted(set(files))
        if files:
            report_groups[group_name] = files

    if not report_groups:
        st.warning("No report files found.")
        st.info(
            "Reports should be in `outputs/reports/`, `outputs/statistical_analysis/`, "
            "or the project root directory."
        )
        return

    # ── Quick Summary ─────────────────────────────────────────────────────────
    section("📋 Overview")
    total_files = sum(len(v) for v in report_groups.values())
    total_kb    = sum(p.stat().st_size for files in report_groups.values() for p in files) / 1024
    c1, c2, c3 = st.columns(3)
    c1.metric("Reports Found",   total_files)
    c2.metric("Total Size",      f"{total_kb:.1f} KB")
    c3.metric("Formats",         "Markdown / TXT")

    # ── Global search ─────────────────────────────────────────────────────────
    search_q = st.text_input("🔍 Search reports by filename",
                              placeholder="e.g., evaluation, conclusion",
                              key="rpt_search")

    # ── Report Groups ─────────────────────────────────────────────────────────
    for group_name, files in report_groups.items():
        section(f"📁 {group_name}")

        filtered = [f for f in files
                    if not search_q or search_q.lower() in f.name.lower()]

        if not filtered:
            st.info(f"No files match '{search_q}' in this group.")
            continue

        for fpath in filtered:
            size_str = f"{fpath.stat().st_size / 1024:.1f} KB"
            fname    = fpath.name
            display  = fname.replace("_", " ").replace(".md", "").replace(".txt", "").title()

            col_name, col_view, col_dl = st.columns([5, 1, 1])

            with col_name:
                ext_badge = "📄" if fname.endswith(".md") else "📃"
                st.markdown(
                    f"{ext_badge} &nbsp;**{display}** "
                    f"<span style='color:#D1D5DB; font-size:0.76rem;'>({fname} · {size_str})</span>",
                    unsafe_allow_html=True,
                )

            with col_view:
                view_key = f"view_{fname}"
                if st.button("👁️", key=f"btn_{view_key}", help="Toggle view"):
                    st.session_state[view_key] = not st.session_state.get(view_key, False)

            with col_dl:
                content  = fpath.read_bytes()
                mime     = "text/plain" if fname.endswith(".txt") else "text/markdown"
                st.download_button("⬇️", data=content, file_name=fname,
                                   mime=mime, key=f"dl_{fname}",
                                   help="Download")

            # Inline viewer
            if st.session_state.get(f"view_{fname}", False):
                with st.expander(f"📄 {display}", expanded=True):
                    text = _read_text(fpath)
                    if fname.endswith(".md"):
                        st.markdown(text)
                    else:
                        st.text(text)

        st.markdown("")

    # ── Download All as ZIP ───────────────────────────────────────────────────
    section("📦 Download All Reports")
    if st.button("🗜️ Package all reports as ZIP"):
        import io, zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for files in report_groups.values():
                for fpath in files:
                    try:
                        zf.writestr(fpath.name, _read_text(fpath))
                    except Exception:
                        pass
        st.download_button(
            "⬇️ Download agridehaze_reports.zip",
            buf.getvalue(),
            "agridehaze_reports.zip",
            "application/zip",
        )
