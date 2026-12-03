"""Crisp Lucide-style SVG icons and data-URI helpers for PhishGuard AI."""

from __future__ import annotations

import urllib.parse

_SVG_PATHS: dict[str, str] = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "shield-check": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "shield-alert": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="M12 8v4"/><path d="M12 16h.01"/>'
    ),
    "dashboard": (
        '<rect width="7" height="9" x="3" y="3" rx="1"/>'
        '<rect width="7" height="5" x="14" y="3" rx="1"/>'
        '<rect width="7" height="9" x="14" y="12" rx="1"/>'
        '<rect width="7" height="5" x="3" y="16" rx="1"/>'
    ),
    "mail-search": (
        '<path d="M22 12.5V6a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v12c0 1.1.9 2 2 2h7.5"/>'
        '<path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/>'
        '<circle cx="18" cy="18" r="3"/><path d="m21.5 21.5-1.4-1.4"/>'
    ),
    "analytics": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "cpu": (
        '<rect width="16" height="16" x="4" y="4" rx="2"/>'
        '<rect width="6" height="6" x="9" y="9" rx="1"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
        '<path d="M3 12a9 3 0 0 0 18 0"/>'
    ),
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "check-circle": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "alert-triangle": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
    ),
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
}


def lucide_svg(name: str, color: str = "#2563EB", size: int = 18, fill: str = "none") -> str:
    """Return an inline Lucide-style SVG icon."""
    inner = _SVG_PATHS.get(name, _SVG_PATHS["shield"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="{fill}" '
        f'stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" style="flex-shrink:0;">{inner}</svg>'
    )


def lucide_data_uri(name: str, color: str = "#64748B", size: int = 16) -> str:
    """Return a CSS url(...) data URI for embedding Lucide icons in sidebar nav buttons."""
    svg = lucide_svg(name, color=color, size=size)
    encoded = urllib.parse.quote(svg, safe="")
    return f'url("data:image/svg+xml;utf8,{encoded}")'


def brand_logo_svg(size: int = 34) -> str:
    """Return the PhishGuard AI corporate shield emblem."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 36 36" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect x="1" y="1" width="34" height="34" rx="9" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.2"/>'
        '<path d="M18 7L9.5 10.7V16.8C9.5 22.3 13.1 27.3 18 29C22.9 27.3 26.5 22.3 26.5 16.8V10.7L18 7Z" '
        'fill="#FFFFFF" stroke="#2563EB" stroke-width="1.9" stroke-linejoin="round"/>'
        '<path d="M14.2 18L16.8 20.6L22.2 15.2" stroke="#2563EB" stroke-width="2.1" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
