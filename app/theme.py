"""Centralized white/light SaaS design system loader for PhishGuard AI."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from icons import lucide_data_uri

PALETTE = {
    "bg_app": "#F5F7FB",
    "bg_card": "#FFFFFF",
    "bg_sidebar": "#FFFFFF",
    "brand_blue": "#2563EB",
    "brand_hover": "#1D4ED8",
    "navy": "#14243B",
    "body": "#334155",
    "muted": "#64748B",
    "border": "#E5EAF1",
    "blue_soft": "#EFF6FF",
    "success": "#16A34A",
    "warning": "#D97706",
    "danger": "#DC2626",
    "cyan": "#0891B2",
}

CSS_PATH = Path(__file__).resolve().parent / "styles.css"


def apply_enterprise_theme(active_nav: str, nav_items: list[tuple[str, str, str]]) -> None:
    """Load external styles.css and inject active/inactive Lucide icons into sidebar nav buttons."""
    base_css = CSS_PATH.read_text(encoding="utf-8")

    # Dynamically inject crisp Lucide SVG icons onto sidebar navigation buttons
    icon_rules: list[str] = []
    for idx, (nav_key, _label, icon_name) in enumerate(nav_items, start=1):
        is_active = nav_key == active_nav
        col = PALETTE["brand_blue"] if is_active else PALETTE["muted"]
        uri = lucide_data_uri(icon_name, color=col, size=16)
        icon_rules.append(
            f'section[data-testid="stSidebar"] .stButton:nth-of-type({idx}) button p::before {{\n'
            f'  content: "";\n'
            f'  display: inline-block;\n'
            f'  width: 16px;\n'
            f'  height: 16px;\n'
            f'  background-image: {uri};\n'
            f'  background-size: contain;\n'
            f'  background-repeat: no-repeat;\n'
            f'  flex-shrink: 0;\n'
            f'}}'
        )

    st.markdown(f"<style>\n{base_css}\n{''.join(icon_rules)}\n</style>", unsafe_allow_html=True)
