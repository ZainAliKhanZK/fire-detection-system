"""Stove-zone (expected flame) rectangle used by the camera reasoning rules.

Coordinates are stored as fractions of the frame (0.0 - 1.0), so the same
configuration works for a 640x480 webcam and a 1080p phone stream. The zone is
saved in a small JSON file (by default ``data/stove_zone.json``) so it is
drawn/configured once for a fixed camera.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ZoneError(ValueError):
    """Raised when a stove zone is missing required fields or is invalid."""


@dataclass(frozen=True)
class StoveZone:
    """Normalised rectangle ``(x1, y1, x2, y2)`` where a flame is expected."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ZoneError(f"Stove zone coordinate '{name}' must be between 0 and 1.")
        if self.x1 >= self.x2:
            raise ZoneError("Stove zone x1 must be smaller than x2.")
        if self.y1 >= self.y2:
            raise ZoneError("Stove zone y1 must be smaller than y2.")

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _frame_size(frame_shape: tuple[int, ...] | list[int]) -> tuple[int, int]:
        if frame_shape is None or len(frame_shape) < 2:
            raise ZoneError("frame_shape must contain at least (height, width).")
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if width <= 0 or height <= 0:
            raise ZoneError("frame dimensions must be positive.")
        return width, height

    def pixel_rect(self, frame_shape: tuple[int, ...] | list[int]) -> tuple[int, int, int, int]:
        """Return the zone rectangle in pixels as ``(x1, y1, x2, y2)``."""
        width, height = self._frame_size(frame_shape)
        x1 = int(round(self.x1 * width))
        y1 = int(round(self.y1 * height))
        x2 = int(round(self.x2 * width))
        y2 = int(round(self.y2 * height))
        return x1, y1, x2, y2

    def contains_point(self, x: float, y: float, frame_shape: tuple[int, ...]) -> bool:
        """True when pixel point ``(x, y)`` is inside the zone (boundaries included)."""
        px1, py1, px2, py2 = self.pixel_rect(frame_shape)
        return px1 <= float(x) <= px2 and py1 <= float(y) <= py2

    def contains_box_center(self, box: tuple[int, int, int, int], frame_shape: tuple[int, ...]) -> bool:
        """True when the centre of a pixel box lies inside the stove zone."""
        x1, y1, x2, y2 = box
        return self.contains_point((x1 + x2) / 2.0, (y1 + y2) / 2.0, frame_shape)

    def near_box(
        self,
        box: tuple[int, int, int, int],
        frame_shape: tuple[int, ...],
        margin_px: float = 0.0,
    ) -> bool:
        """True when a box overlaps the zone or is within ``margin_px`` of it."""
        zx1, zy1, zx2, zy2 = self.pixel_rect(frame_shape)
        margin = max(0.0, float(margin_px))
        zx1 -= margin
        zy1 -= margin
        zx2 += margin
        zy2 += margin
        bx1, by1, bx2, by2 = box
        return not (bx2 < zx1 or bx1 > zx2 or by2 < zy1 or by1 > zy2)

    def clamped(self) -> "StoveZone":
        """Return a copy clipped to the frame bounds (0..1)."""
        return StoveZone(
            x1=min(max(self.x1, 0.0), 1.0),
            y1=min(max(self.y1, 0.0), 1.0),
            x2=min(max(self.x2, 0.0), 1.0),
            y2=min(max(self.y2, 0.0), 1.0),
        )

    # ------------------------------------------------------------------- storage
    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StoveZone":
        try:
            return cls(
                x1=float(data["x1"]),
                y1=float(data["y1"]),
                x2=float(data["x2"]),
                y2=float(data["y2"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ZoneError(f"Invalid stove zone data: {exc}") from exc


def load_zone(path: Path | str) -> StoveZone | None:
    """Load the saved stove zone, or return ``None`` if it has not been set."""
    zone_path = Path(path)
    if not zone_path.exists():
        return None
    try:
        data = json.loads(zone_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ZoneError(f"Could not read stove zone file {zone_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ZoneError(f"Stove zone file {zone_path} must contain a JSON object.")
    return StoveZone.from_dict(data)


def save_zone(path: Path | str, zone: StoveZone) -> Path:
    """Save a stove zone as JSON and return its path."""
    zone_path = Path(path)
    zone_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zone_path.with_suffix(zone_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(zone.to_dict(), indent=2), encoding="utf-8")
    tmp_path.replace(zone_path)
    return zone_path


def clear_zone(path: Path | str) -> None:
    """Remove a saved stove zone if it exists."""
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
