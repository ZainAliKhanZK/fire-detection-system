"""Convenience launcher: ``python -m src.main`` starts the Streamlit dashboard.

Equivalent to running:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app_path = project_root / "dashboard" / "app.py"
    if not app_path.exists():
        raise SystemExit(f"Dashboard not found: {app_path}")
    command = [sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
