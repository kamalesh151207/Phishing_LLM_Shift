"""PhishGuard AI — Enterprise Light-Theme Cybersecurity SaaS Application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from icons import brand_logo_svg  # noqa: E402
from theme import apply_enterprise_theme  # noqa: E402
from ui_components import (  # noqa: E402
    load_artifacts,
    render_analytics_page,
    render_dashboard_page,
    render_disclaimer,
    render_email_analysis_page,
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


@st.cache_resource
def get_cached_artifacts():
    return load_artifacts(REPO_ROOT)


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

    artifacts = get_cached_artifacts()
    models = artifacts["models"]
    metrics = artifacts["metrics"]
    master_df = artifacts["master_df"]
    model_cfg = artifacts["model_cfg"]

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
            <div style="display:flex; align-items:center; gap:10px; padding:4px 4px 16px 4px;
                        border-bottom:1px solid #E5EAF1; margin-bottom:14px;">
                {brand_logo_svg(36)}
                <div>
                    <div style="font-size:16px; font-weight:700; color:#14243B; line-height:1.2;">PhishGuard AI</div>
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
            <div style="margin-top:24px; padding:13px 14px; background:#F5F7FB; border:1px solid #E5EAF1;
                        border-radius:10px; font-size:12px; color:#334155; line-height:1.65;">
                <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;
                            color:#64748B; margin-bottom:6px;">Application Status</div>
                <div><strong>Active Model:</strong> {active_model['short_name']}</div>
                <div><strong>Threshold:</strong> {threshold:.2f}</div>
                <div><strong>Research Phase:</strong> Phase I Pilot</div>
                <div><strong>Version:</strong> v1.2.0</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Route selected page
    current_page = st.session_state["pg_nav"]
    if current_page == "Dashboard":
        render_dashboard_page(
            model_key=model_key,
            model_info=active_model,
            metrics=metrics,
            master_df=master_df,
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
            metrics=metrics,
            master_df=master_df,
        )
    elif current_page == "Model Information":
        render_model_info_page(models=models, metrics=metrics, model_cfg=model_cfg)
    elif current_page == "Settings":
        render_settings_page(models=models, model_cfg=model_cfg)

    render_disclaimer()


if __name__ == "__main__":
    main()
