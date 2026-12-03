"""Unified entrypoint aligning streamlit_app.py with PhishGuard AI (dashboard.py)."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from dashboard import main  # noqa: E402

if __name__ == "__main__":
    main()
