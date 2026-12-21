"""Tests for the status level metadata (rule decisions live in test_reasoning)."""

from src.status import (
    STATUS_COLORS,
    STATUS_DESCRIPTIONS,
    STATUS_ICONS,
    STATUS_RANK,
    SystemStatus,
)


def test_status_levels_are_ordered_normal_to_critical():
    assert [s.value for s in SystemStatus] == ["Normal", "Warning", "Danger", "Critical"]
    assert STATUS_RANK[SystemStatus.NORMAL] < STATUS_RANK[SystemStatus.WARNING]
    assert STATUS_RANK[SystemStatus.WARNING] < STATUS_RANK[SystemStatus.DANGER]
    assert STATUS_RANK[SystemStatus.DANGER] < STATUS_RANK[SystemStatus.CRITICAL]


def test_every_status_has_presentation_metadata():
    for status in SystemStatus:
        assert status in STATUS_COLORS
        assert status in STATUS_ICONS
        assert status in STATUS_DESCRIPTIONS
        assert STATUS_DESCRIPTIONS[status]
