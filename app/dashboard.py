"""PhishGuard AI — Enterprise Light-Theme Cybersecurity SaaS Application."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import sklearn
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from icons import brand_logo_svg  # noqa: E402
from theme import apply_enterprise_theme  # noqa: E402
from ui_components import (  # noqa: E402
    active_model_label,
    load_artifacts,
    render_analytics_page,
    render_dashboard_page,
    render_disclaimer,
    render_email_analysis_page,
    render_model_health_card,
    render_model_info_page,
    render_settings_page,
)

NAV_ITEMS: list[tuple[str, str, str]] = [
    ("Dashboard", "Dashboard", "dashboard"),
    ("Email Analysis", "Email Analysis", "mail-search"),
    ("Analytics", "Analytics", "analytics"),
    ("Model Information", "Model Information", "cpu"),
    ("Settings", "Settings", "settings"),
]


def get_artifact_cache_signature(repo_root: Path) -> tuple:
    """Refresh cached resources automatically if dependency versions or model/data files change."""
    tracked = [
        repo_root / "models" / "logreg.pkl",
        repo_root / "models" / "svm.pkl",
        repo_root / "reports" / "metrics.json",
        repo_root / "reports" / "pilot_dataset_summary.json",
        repo_root / "data" / "processed" / "master.csv",
    ]
    file_stats = []
    for p in tracked:
        if p.is_file():
            st_res = p.stat()
            file_stats.append((p.name, True, st_res.st_size, st_res.st_mtime_ns))
        else:
            file_stats.append((p.name, False, 0, 0))
    return (
        str(repo_root.resolve()),
        sklearn.__version__,
        np.__version__,
        sys.version_info[:2],
        tuple(file_stats),
    )


@st.cache_resource
def get_cached_artifacts(cache_signature: tuple):
    return load_artifacts(Path(cache_signature[0]))


def _init_state() -> None:
    defaults = {
        "pg_nav": "Dashboard",
        "pg_model_key": "logreg",
        "pg_threshold": 0.50,
        "saved_subject": "",
        "saved_sender": "",
        "saved_body": "",
        "saved_sample_choice": "-- Custom Email Input --",
        "pg_submitted": False,
        "pg_input_error": "",
        "pg_settings_saved": "",
        "pg_analytics_focus": "All Analytics",
        "pg_analysis_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    st.set_page_config(
        page_title="PhishGuard AI — Security Intelligence Platform",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    apply_enterprise_theme(active_nav=st.session_state["pg_nav"], nav_items=NAV_ITEMS)

    artifacts = get_cached_artifacts(get_artifact_cache_signature(REPO_ROOT))
    models = artifacts["models"]
    metrics = artifacts["metrics"]
    master_df = artifacts["master_df"]
    dataset_summary = artifacts["dataset_summary"]
    model_cfg = artifacts["model_cfg"]
    diagnostics = artifacts["diagnostics"]

    if models:
        if st.session_state["pg_model_key"] not in models:
            st.session_state["pg_model_key"] = next(iter(models.keys()))
        model_key: str | None = st.session_state["pg_model_key"]
        active_model = models[model_key]
    else:
        model_key = None
        active_model = None

    threshold = float(st.session_state["pg_threshold"])
    active_label = active_model_label(active_model)
    status_badge_color = "#15803D" if active_model is not None else "#D97706"

    # Clean White Left Sidebar (always intact even if models are unavailable)
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:10px; padding:4px 4px 16px 4px;
                        border-bottom:1px solid #E2E8F0; margin-bottom:14px;">
                {brand_logo_svg(36)}
                <div>
                    <div style="font-size:16px; font-weight:700; color:#172B4D; line-height:1.2;">PhishGuard AI</div>
                    <div style="font-size:11.5px; color:#64748B;">Security Intelligence Platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for nav_key, nav_label, _icon in NAV_ITEMS:
            is_active = st.session_state["pg_nav"] == nav_key
            if st.button(
                nav_label,
                key=f"nav_btn_{nav_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["pg_nav"] = nav_key
                st.rerun()

        st.markdown(
            f"""
            <div style="margin-top:24px; padding:13px 14px; background:#F5F7FB; border:1px solid #E2E8F0;
                        border-radius:10px; font-size:12px; color:#334155; line-height:1.65;">
                <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;
                            color:#64748B; margin-bottom:6px;">Application Status</div>
                <div><strong>Active Model:</strong> <span style="color:{status_badge_color}; font-weight:600;">{html.escape(active_label)}</span></div>
                <div><strong>Models Ready:</strong> {len(models)} / {len(diagnostics.get("model_statuses", [])) or 2}</div>
                <div><strong>Threshold:</strong> {threshold:.2f}</div>
                <div><strong>Research Phase:</strong> Phase I Pilot</div>
                <div><strong>Version:</strong> v1.2.2</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Display informative setup / error diagnostics without replacing the page
    missing_pkgs = diagnostics.get("missing_packages", [])
    if missing_pkgs:
        st.error(
            "Missing required Python packages: "
            + ", ".join(missing_pkgs)
            + ". Run `pip install --upgrade -r requirements.txt`."
        )

    current_page = st.session_state["pg_nav"]
    if current_page != "Dashboard":
        render_model_health_card(diagnostics=diagnostics, models=models, always_show_card=False)

    if current_page == "Dashboard":
        render_dashboard_page(
            model_key=model_key,
            model_info=active_model,
            models=models,
            metrics=metrics,
            master_df=master_df,
            dataset_summary=dataset_summary,
            diagnostics=diagnostics,
            threshold=threshold,
        )
    elif current_page == "Email Analysis":
        render_email_analysis_page(
            model_key=model_key,
            model_info=active_model,
            threshold=threshold,
        )
    elif current_page == "Analytics":
        render_analytics_page(
            repo_root=REPO_ROOT,
            models=models,
            model_info=active_model,
            metrics=metrics,
            master_df=master_df,
            dataset_summary=dataset_summary,
        )
    elif current_page == "Model Information":
        render_model_info_page(
            models=models,
            model_info=active_model,
            metrics=metrics,
            model_cfg=model_cfg,
            diagnostics=diagnostics,
        )
    elif current_page == "Settings":
        render_settings_page(
            models=models,
            model_info=active_model,
            model_cfg=model_cfg,
            diagnostics=diagnostics,
        )

    render_disclaimer()


if __name__ == "__main__":
    main()
