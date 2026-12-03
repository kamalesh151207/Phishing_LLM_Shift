"""PhishGuard AI — Enterprise Light-Theme Cybersecurity Application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from theme import apply_enterprise_theme  # noqa: E402
from ui_components import (  # noqa: E402
    load_artifacts,
    render_analytics_page,
    render_dashboard_page,
    render_disclaimer,
    render_email_analysis_page,
    render_model_info_page,
    render_settings_page,
    shield_svg,
)

NAV_ITEMS = [
    ("Dashboard", "Dashboard"),
    ("Email Analysis", "Email Analysis"),
    ("Analytics", "Analytics"),
    ("Model Information", "Model Information"),
    ("Settings", "Settings"),
]


@st.cache_resource
def get_cached_artifacts():
    return load_artifacts(REPO_ROOT)


def _init_state() -> None:
    defaults = {
        "pg_nav": "Dashboard",
        "pg_model_key": "logreg",
        "pg_threshold": 0.50,
        "pg_subject": "",
        "pg_sender": "",
        "pg_body": "",
        "pg_sample_choice": "-- Custom Email Input --",
        "pg_submitted": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    st.set_page_config(
        page_title="PhishGuard AI — Email Security Analysis",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_enterprise_theme()
    _init_state()

    artifacts = get_cached_artifacts()
    models = artifacts["models"]
    metrics = artifacts["metrics"]
    master_df = artifacts["master_df"]

    if not models:
        st.error(
            "No trained pilot model artifacts found in `models/`. "
            "Run `python scripts/05b_train_real.py` to generate `models/logreg.pkl` and `models/svm.pkl`."
        )
        render_disclaimer()
        st.stop()

    if st.session_state["pg_model_key"] not in models:
        st.session_state["pg_model_key"] = next(iter(models.keys()))

    model_key = st.session_state["pg_model_key"]
    active_model = models[model_key]
    threshold = float(st.session_state["pg_threshold"])

    # Clean White Left Sidebar
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:10px; padding:4px 4px 14px 4px;
                        border-bottom:1px solid #E2E8F0; margin-bottom:12px;">
                {shield_svg(26)}
                <div>
                    <div style="font-size:16px; font-weight:700; color:#172B4D; line-height:1.2;">PhishGuard AI</div>
                    <div style="font-size:11.5px; color:#64748B;">Email Security Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for nav_key, nav_label in NAV_ITEMS:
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
            <div style="margin-top:20px; padding:12px; background:#F5F7FB; border:1px solid #E2E8F0;
                        border-radius:8px; font-size:12px; color:#475569; line-height:1.5;">
                <div style="font-weight:600; color:#172B4D; margin-bottom:4px;">Active Session</div>
                Model: {active_model['name']}<br/>
                Threshold: <strong>{threshold:.2f}</strong><br/>
                Phase I Pilot &bull; Academic
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Route selected page
    current_page = st.session_state["pg_nav"]
    if current_page == "Dashboard":
        render_dashboard_page(
            model_key=model_key,
            model_label=active_model["name"],
            metrics=metrics,
            master_df=master_df,
            threshold=threshold,
        )
    elif current_page == "Email Analysis":
        render_email_analysis_page(
            model_key=model_key,
            model_label=active_model["name"],
            pipeline=active_model["pipeline"],
            threshold=threshold,
        )
    elif current_page == "Analytics":
        render_analytics_page(
            repo_root=REPO_ROOT,
            models=models,
            metrics=metrics,
            master_df=master_df,
        )
    elif current_page == "Model Information":
        render_model_info_page(models=models, metrics=metrics)
    elif current_page == "Settings":
        render_settings_page(models=models)

    render_disclaimer()


if __name__ == "__main__":
    main()
