"""Centralized enterprise SaaS light-theme design system for PhishGuard AI."""

from __future__ import annotations

import streamlit as st

PALETTE = {
    "bg_app": "#F5F7FB",
    "bg_card": "#FFFFFF",
    "brand_blue": "#2563EB",
    "brand_blue_hover": "#1D4ED8",
    "navy_heading": "#172B4D",
    "text_body": "#334155",
    "text_muted": "#64748B",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "highlight_blue": "#EFF6FF",
    "highlight_border": "#BFDBFE",
    "danger": "#DC2626",
    "danger_bg": "#FEF2F2",
    "danger_border": "#FECACA",
    "success": "#15803D",
    "success_bg": "#F0FDF4",
    "success_border": "#BBF7D0",
    "warning": "#D97706",
    "warning_bg": "#FFFBEB",
    "warning_border": "#FDE68A",
}


def apply_enterprise_theme() -> None:
    """Inject modular light-theme CSS overriding all Streamlit dark/monochrome defaults."""
    p = PALETTE
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --pg-bg-app: {p['bg_app']};
            --pg-bg-card: {p['bg_card']};
            --pg-blue: {p['brand_blue']};
            --pg-navy: {p['navy_heading']};
            --pg-body: {p['text_body']};
            --pg-muted: {p['text_muted']};
            --pg-border: {p['border']};
        }}

        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            background-color: {p['bg_app']} !important;
            color: {p['text_body']} !important;
        }}

        /* Slim top Streamlit chrome header */
        header[data-testid="stHeader"] {{
            background-color: {p['bg_card']} !important;
            border-bottom: 1px solid {p['border']} !important;
            height: 3.1rem !important;
        }}

        /* Main container width & spacing */
        .block-container {{
            max-width: 1140px !important;
            padding-top: 1.35rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }}

        /* Left clean white sidebar */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {{
            background-color: {p['bg_card']} !important;
            border-right: 1px solid {p['border']} !important;
            color: {p['text_body']} !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 1.1rem !important;
        }}

        /* Typography hierarchy */
        h1 {{
            font-size: 27px !important;
            font-weight: 700 !important;
            color: {p['navy_heading']} !important;
            letter-spacing: -0.015em !important;
        }}
        h2 {{
            font-size: 20px !important;
            font-weight: 600 !important;
            color: {p['navy_heading']} !important;
            margin-top: 0.5rem !important;
        }}
        h3 {{
            font-size: 16px !important;
            font-weight: 600 !important;
            color: {p['navy_heading']} !important;
        }}
        p, li, label, span {{
            color: {p['text_body']};
            font-size: 14.5px;
        }}

        /* Form inputs: light white surface, crisp border, rounded corners */
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div,
        [data-baseweb="select"] > div,
        .stTextInput input,
        .stTextArea textarea {{
            background-color: {p['bg_card']} !important;
            color: {p['navy_heading']} !important;
            border-color: {p['border_strong']} !important;
            border-radius: 6px !important;
            font-size: 14.5px !important;
        }}
        .stTextInput input:focus,
        .stTextArea textarea:focus {{
            border-color: {p['brand_blue']} !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
        }}
        .stTextInput label p,
        .stTextArea label p,
        .stSelectbox label p,
        .stSlider label p {{
            font-size: 13px !important;
            font-weight: 600 !important;
            color: {p['navy_heading']} !important;
        }}

        /* Buttons: refined SaaS heights, crisp states */
        .stButton > button {{
            height: 38px !important;
            border-radius: 6px !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            padding: 0 16px !important;
            transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {p['brand_blue']} !important;
            border: 1px solid {p['brand_blue']} !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {p['brand_blue_hover']} !important;
            border-color: {p['brand_blue_hover']} !important;
        }}
        .stButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="secondary"] {{
            background-color: {p['bg_card']} !important;
            border: 1px solid {p['border_strong']} !important;
            color: {p['navy_heading']} !important;
        }}
        .stButton > button[kind="secondary"]:hover {{
            background-color: {p['bg_app']} !important;
            border-color: #94A3B8 !important;
        }}
        .stButton > button:focus-visible {{
            outline: none !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.25) !important;
        }}

        /* Sidebar navigation button styling */
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            width: 100% !important;
            height: 38px !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
            font-size: 14px !important;
            margin-bottom: 2px !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: {p['text_body']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: {p['bg_app']} !important;
            color: {p['navy_heading']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: {p['highlight_blue']} !important;
            border: 1px solid {p['highlight_border']} !important;
            border-left: 3px solid {p['brand_blue']} !important;
            color: {p['brand_blue']} !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{
            color: {p['brand_blue']} !important;
        }}

        /* Reusable card classes */
        .pg-topbar {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 16px 22px;
            margin-bottom: 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }}
        .pg-topbar-left {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .pg-topbar-title {{
            font-size: 26px;
            font-weight: 700;
            color: {p['navy_heading']};
            line-height: 1.2;
            margin: 0;
        }}
        .pg-topbar-sub {{
            font-size: 13.5px;
            color: {p['text_muted']};
            margin: 3px 0 0 0;
        }}
        .pg-proto-tag {{
            background: {p['highlight_blue']};
            color: {p['brand_blue']};
            border: 1px solid {p['highlight_border']};
            border-radius: 6px;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }}

        .pg-card {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .pg-card-title {{
            font-size: 16px;
            font-weight: 600;
            color: {p['navy_heading']};
            margin: 0 0 6px 0;
        }}
        .pg-card-desc {{
            font-size: 13.5px;
            color: {p['text_muted']};
            margin: 0 0 12px 0;
        }}

        .pg-metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 14px;
            margin-bottom: 18px;
        }}
        .pg-metric-card {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 15px 17px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .pg-metric-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 6px;
        }}
        .pg-metric-label {{
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p['text_muted']};
        }}
        .pg-metric-val {{
            font-size: 20px;
            font-weight: 700;
            color: {p['navy_heading']};
            line-height: 1.25;
        }}
        .pg-metric-sub {{
            font-size: 12.5px;
            color: {p['text_muted']};
            margin-top: 4px;
        }}

        /* Result & Subtype Cards */
        .pg-result-card {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 18px 20px;
            margin: 14px 0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .pg-status-phish {{ border-left: 5px solid {p['danger']}; }}
        .pg-status-legit {{ border-left: 5px solid {p['success']}; }}
        .pg-status-warn  {{ border-left: 5px solid {p['warning']}; }}

        .pg-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
            font-weight: 700;
            padding: 4px 11px;
            border-radius: 6px;
            margin-bottom: 8px;
        }}
        .pg-pill-phish {{ background: {p['danger_bg']}; color: {p['danger']}; border: 1px solid {p['danger_border']}; }}
        .pg-pill-legit {{ background: {p['success_bg']}; color: {p['success']}; border: 1px solid {p['success_border']}; }}
        .pg-pill-warn  {{ background: {p['warning_bg']}; color: {p['warning']}; border: 1px solid {p['warning_border']}; }}

        .pg-subtype-item {{
            background: {p['bg_app']};
            border: 1px solid {p['border']};
            border-left: 4px solid {p['brand_blue']};
            border-radius: 8px;
            padding: 12px 15px;
            margin-bottom: 10px;
        }}

        .pg-notice {{
            background: {p['highlight_blue']};
            border: 1px solid {p['highlight_border']};
            border-radius: 8px;
            padding: 11px 14px;
            font-size: 13.5px;
            color: {p['navy_heading']};
            margin: 10px 0 14px 0;
        }}

        .pg-disclaimer {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 8px;
            padding: 12px 16px;
            margin-top: 24px;
            font-size: 13px;
            color: {p['text_muted']};
            line-height: 1.5;
        }}

        /* Streamlit native metric widget polish */
        [data-testid="stMetric"] {{
            background: {p['bg_app']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 8px !important;
            padding: 10px 14px !important;
        }}
        [data-testid="stMetricLabel"] p {{
            font-size: 12.5px !important;
            color: {p['text_muted']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 20px !important;
            color: {p['navy_heading']} !important;
            font-weight: 700 !important;
        }}

        /* Responsive adjustments */
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            .pg-topbar-title {{ font-size: 22px; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
