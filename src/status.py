"""System status levels and their dashboard presentation metadata.

The decision rules that choose one of these levels live in
:mod:`src.reasoning` (with the rule catalogue in :mod:`src.knowledge_base`).
"""

from __future__ import annotations

from enum import Enum


class SystemStatus(str, Enum):
    NORMAL = "Normal"
    WARNING = "Warning"
    DANGER = "Danger"
    CRITICAL = "Critical"


STATUS_RANK: dict[SystemStatus, int] = {
    SystemStatus.NORMAL: 0,
    SystemStatus.WARNING: 1,
    SystemStatus.DANGER: 2,
    SystemStatus.CRITICAL: 3,
}

STATUS_DESCRIPTIONS = {
    SystemStatus.NORMAL: "No alert required.",
    SystemStatus.WARNING: "Smoke detected or unattended stove flame - check the area.",
    SystemStatus.DANGER: "Fire detected - act immediately.",
    SystemStatus.CRITICAL: "Danger conditions together with smoke - emergency!",
}

# Hex colours used by the dashboard.
STATUS_COLORS = {
    SystemStatus.NORMAL: "#16a34a",
    SystemStatus.WARNING: "#d97706",
    SystemStatus.DANGER: "#ea580c",
    SystemStatus.CRITICAL: "#dc2626",
}

STATUS_ICONS = {
    SystemStatus.NORMAL: "🟢",
    SystemStatus.WARNING: "🟡",
    SystemStatus.DANGER: "🟠",
    SystemStatus.CRITICAL: "🔴",
}
