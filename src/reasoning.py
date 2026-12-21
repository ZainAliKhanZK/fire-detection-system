"""Camera-side reasoning engine: facts, voting, context checks and alert levels.

This module turns raw model detections into the report's facts and applies the
camera-only rules from :mod:`src.knowledge_base`. It deliberately does not talk
to the camera, database, dashboard or Telegram, so every rule can be tested
with plain ``Detection`` objects and a controlled clock.

Per sampled frame it:

1. records the frame's fire/smoke/person detections, stove-zone hits and the
   largest fire box (area + aspect ratio);
2. computes three-valued facts over the last ``vote_window`` sampled frames
   (Supported / Negated / Unknown):
   - ``VotedFireBox`` and ``Smoke`` need ``vote_min_hits`` hits;
   - ``Flickering`` compares fire-box area/shape variation between samples;
   - ``Growing`` compares the latest fire-box area with the earliest in window;
   - ``PersonNear`` uses COCO person boxes overlapping or near the stove zone;
   - ``NoPersonLong`` tracks how long no person has been near the stove;
3. accepts fire facts through E1 (persistent + flickering) and evaluates the
   classification, flag and alert-level rules; highest level wins (H1).

Sensor facts are always Unknown here (no physical sensors).
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence

from src.detection import Detection
from src.knowledge_base import (
    ALERT_RULES,
    CAMERA_EVALUATED,
    CAMERA_NOT_EVALUATED,
    EVENT_RULES,
    FIRE_ANY,
    FLAG_RULES,
    FLICKERING,
    GROWING,
    LEVEL_DANGER,
    NO_FIRE,
    NO_PERSON_LONG,
    NO_SMOKE,
    OUTSIDE,
    PERSON_NEAR,
    SENSOR_FACTS,
    SMOKE,
    STOVE,
    Rule,
    fire,
    voted_fire,
)
from src.status import (
    STATUS_COLORS,
    STATUS_ICONS,
    STATUS_RANK,
    SystemStatus,
)
from src.zone import StoveZone


class FactState(str, Enum):
    SUPPORTED = "Supported"
    NEGATED = "Negated"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class RuleConfig:
    """Thresholds from the report (Appendix A / configuration values)."""

    vote_window: int = 5
    vote_min_hits: int = 3
    grow_ratio: float = 1.3
    flicker_min: float = 0.05
    person_margin_px: float = 60.0
    no_person_seconds: float = 180.0

    def __post_init__(self) -> None:
        if int(self.vote_window) < 1:
            raise ValueError("vote_window must be at least 1")
        if not 1 <= int(self.vote_min_hits) <= int(self.vote_window):
            raise ValueError("vote_min_hits must be between 1 and vote_window")
        if float(self.grow_ratio) <= 1.0:
            raise ValueError("grow_ratio must be greater than 1.0")
        if float(self.flicker_min) < 0.0:
            raise ValueError("flicker_min cannot be negative")
        if float(self.person_margin_px) < 0.0:
            raise ValueError("person_margin_px cannot be negative")
        if float(self.no_person_seconds) < 0.0:
            raise ValueError("no_person_seconds cannot be negative")

    @property
    def evaluation_min_samples(self) -> int:
        # The report marks VotedFireBox/Smoke as Unknown with fewer than 3
        # sampled frames received so far.
        return max(3, int(self.vote_min_hits))


@dataclass(frozen=True)
class ReasoningResult:
    """The current decision window's status, explanation and facts."""

    level: SystemStatus
    alert_level: SystemStatus | None
    event_types: tuple[str, ...]
    flags: tuple[str, ...]
    reasons: tuple[str, ...]
    rules_fired: tuple[str, ...]
    level_rules: tuple[str, ...]
    fire_detected: bool
    smoke_detected: bool
    fire_confidence: float
    smoke_confidence: float
    max_confidence: float
    zones: tuple[str, ...]
    zone_label: str
    primary_zone: str
    detection_type: str
    facts: dict[str, str] = field(default_factory=dict)
    facts_supported: tuple[str, ...] = ()

    @property
    def description(self) -> str:
        if self.level is SystemStatus.NORMAL:
            return self.reasons[0] if self.reasons else "No alert required."
        return {
            SystemStatus.WARNING: "Warning condition - check the area.",
            SystemStatus.DANGER: "Fire danger - act immediately.",
            SystemStatus.CRITICAL: "Critical - danger conditions with smoke!",
        }.get(self.level, "No alert required.")

    @property
    def color(self) -> str:
        return STATUS_COLORS[self.level]

    @property
    def icon(self) -> str:
        return STATUS_ICONS[self.level]


@dataclass(frozen=True)
class _Sample:
    fire_boxes: tuple[Detection, ...]
    smoke_boxes: tuple[Detection, ...]
    zone_fire_boxes: tuple[tuple[str, Detection], ...]
    zone_hits: frozenset[str]
    primary_area: float | None
    primary_aspect: float | None
    smoke_present: bool
    person_near: bool


def _rule_matches(rule: Rule, supported: set[str], negated: set[str]) -> bool:
    return all(fact in supported for fact in rule.all) and all(
        fact in negated for fact in rule.none
    )


def _unique(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


class ReasoningEngine:
    """Stateful per-camera rule engine (one instance per detection stream)."""

    def __init__(
        self,
        config: RuleConfig | None = None,
        zone: StoveZone | None = None,
    ) -> None:
        self.config = config or RuleConfig()
        self.zone = zone
        self._samples: deque[_Sample] = deque(maxlen=self.config.vote_window)
        self._sample_count = 0
        self._monitoring_since: float | None = None
        self._last_person_near: float | None = None

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Forget the window and presence timer (camera disconnected/restarted)."""
        self._samples.clear()
        self._sample_count = 0
        self._monitoring_since = None
        self._last_person_near = None

    def reset_presence_tracking(self) -> None:
        """Restart the no-person timer, e.g. after a camera reconnect."""
        self._monitoring_since = None
        self._last_person_near = None

    # --------------------------------------------------------------------- facts
    def _zone_for_box(
        self, box: tuple[int, int, int, int], frame_shape: tuple[int, ...]
    ) -> str:
        if self.zone is not None and self.zone.contains_box_center(box, frame_shape):
            return STOVE
        return OUTSIDE

    def _person_is_near(
        self, person_boxes: Sequence[Detection], frame_shape: tuple[int, ...]
    ) -> bool:
        if self.zone is None:
            return False
        return any(
            self.zone.near_box(
                detection.box,
                frame_shape,
                margin_px=self.config.person_margin_px,
            )
            for detection in person_boxes
        )

    @staticmethod
    def _primary_fire(
        fire_boxes: Sequence[Detection], width: int, height: int
    ) -> tuple[float | None, float | None]:
        if not fire_boxes:
            return None, None
        frame_area = float(max(width * height, 1))
        best = max(
            fire_boxes,
            key=lambda det: max(0, det.box[2] - det.box[0]) * max(0, det.box[3] - det.box[1]),
        )
        box_width = max(0, best.box[2] - best.box[0])
        box_height = max(0, best.box[3] - best.box[1])
        area = box_width * box_height
        aspect = box_width / max(box_height, 1)
        return area / frame_area, float(aspect)

    def _observe(
        self,
        fire_boxes: Sequence[Detection],
        smoke_boxes: Sequence[Detection],
        person_boxes: Sequence[Detection] | None,
        frame_shape: tuple[int, ...],
    ) -> _Sample:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        zone_fire_boxes = tuple(
            (self._zone_for_box(detection.box, frame_shape), detection)
            for detection in fire_boxes
        )
        zone_hits = frozenset(zone for zone, _ in zone_fire_boxes)
        primary_area, primary_aspect = self._primary_fire(fire_boxes, width, height)
        person_near = (
            self._person_is_near(person_boxes, frame_shape)
            if person_boxes is not None
            else False
        )
        sample = _Sample(
            fire_boxes=tuple(fire_boxes),
            smoke_boxes=tuple(smoke_boxes),
            zone_fire_boxes=zone_fire_boxes,
            zone_hits=zone_hits,
            primary_area=primary_area,
            primary_aspect=primary_aspect,
            smoke_present=bool(smoke_boxes),
            person_near=person_near,
        )
        self._samples.append(sample)
        self._sample_count += 1
        return sample

    # -------------------------------------------------------------------- update
    def update(
        self,
        fire_detections: Iterable[Detection],
        smoke_detections: Iterable[Detection],
        person_detections: Iterable[Detection] | None,
        frame_shape: tuple[int, ...],
        now: float | None = None,
    ) -> ReasoningResult:
        """Process one sampled frame and evaluate the camera-side rules."""
        if frame_shape is None or len(frame_shape) < 2:
            raise ValueError("frame_shape must be (height, width) or a frame shape tuple")
        moment = time.monotonic() if now is None else float(now)
        fire_boxes = [d for d in fire_detections if d.class_name == "fire"]
        smoke_boxes = [d for d in smoke_detections if d.class_name == "smoke"]
        person_boxes = (
            None
            if person_detections is None
            else [d for d in person_detections if d.class_name == "person"]
        )

        self._observe(fire_boxes, smoke_boxes, person_boxes, frame_shape)
        return self._reason(person_boxes is not None, frame_shape, moment)

    # ---------------------------------------------------------------- evaluation
    def _reason(
        self,
        person_tracking_available: bool,
        frame_shape: tuple[int, ...],
        now: float,
    ) -> ReasoningResult:
        config = self.config
        window = list(self._samples)
        evaluated = self._sample_count >= config.evaluation_min_samples

        states: dict[str, FactState] = {token: FactState.UNKNOWN for token in SENSOR_FACTS}
        supported: set[str] = set()
        negated: set[str] = set()

        def set_state(token: str, state: FactState) -> None:
            states[token] = state
            if state is FactState.SUPPORTED:
                supported.add(token)
                negated.discard(token)
            elif state is FactState.NEGATED:
                negated.add(token)
                supported.discard(token)
            else:
                supported.discard(token)
                negated.discard(token)

        # --- A.1 vote counts over the sampled window -------------------------
        zone_fire_hits: Counter[str] = Counter()
        smoke_hits = 0
        for sample in window:
            for zone in sample.zone_hits:
                zone_fire_hits[zone] += 1
            if sample.smoke_present:
                smoke_hits += 1

        zone_candidates = [OUTSIDE] + ([STOVE] if self.zone is not None else [])
        for zone in (STOVE, OUTSIDE):
            token = voted_fire(zone)
            if zone == STOVE and self.zone is None:
                set_state(token, FactState.UNKNOWN)
            elif not evaluated:
                set_state(token, FactState.UNKNOWN)
            elif zone_fire_hits[zone] >= config.vote_min_hits:
                set_state(token, FactState.SUPPORTED)
            else:
                set_state(token, FactState.NEGATED)

        # --- Smoke fact ------------------------------------------------------
        if not evaluated:
            set_state(SMOKE, FactState.UNKNOWN)
        elif smoke_hits >= config.vote_min_hits:
            set_state(SMOKE, FactState.SUPPORTED)
        else:
            set_state(SMOKE, FactState.NEGATED)

        # --- Flickering and Growing over fire boxes --------------------------
        fire_samples = [sample for sample in window if sample.primary_area is not None]
        if not evaluated or len(fire_samples) < 3:
            set_state(FLICKERING, FactState.UNKNOWN)
            set_state(GROWING, FactState.UNKNOWN)
        else:
            variations: list[float] = []
            for earlier, later in zip(fire_samples, fire_samples[1:]):
                area_earlier = max(float(earlier.primary_area or 0.0), 1e-9)
                area_later = max(float(later.primary_area or 0.0), 1e-9)
                aspect_earlier = max(float(earlier.primary_aspect or 0.0), 1e-9)
                aspect_later = max(float(later.primary_aspect or 0.0), 1e-9)
                area_change = abs(area_later - area_earlier) / max(area_earlier, area_later)
                aspect_change = abs(aspect_later - aspect_earlier) / max(
                    aspect_earlier, aspect_later
                )
                variations.append(max(area_change, aspect_change))
            if max(variations, default=0.0) > config.flicker_min:
                set_state(FLICKERING, FactState.SUPPORTED)
            else:
                set_state(FLICKERING, FactState.NEGATED)

            first_area = float(fire_samples[0].primary_area or 0.0)
            last_area = float(fire_samples[-1].primary_area or 0.0)
            grows = first_area > 0.0 and last_area > config.grow_ratio * first_area
            set_state(GROWING, FactState.SUPPORTED if grows else FactState.NEGATED)

        # --- E1 / E2: camera fire facts --------------------------------------
        # E1: VotedFireBox(z) AND Flickering -> Fire(z).
        # E2 (still box + sensor agreement) cannot fire because sensor facts are
        # Unknown. A persistent still box is therefore rejected as a lookalike.
        accepted_zones: list[str] = []
        e1_fired = False
        for zone in zone_candidates:
            token = fire(zone)
            voted_state = states[voted_fire(zone)]
            if not evaluated or voted_state is FactState.UNKNOWN:
                set_state(token, FactState.UNKNOWN)
                continue
            if voted_state is FactState.SUPPORTED:
                if states[FLICKERING] is FactState.SUPPORTED:
                    set_state(token, FactState.SUPPORTED)
                    accepted_zones.append(zone)
                    e1_fired = True
                elif states[FLICKERING] is FactState.NEGATED:
                    set_state(token, FactState.NEGATED)
                else:
                    set_state(token, FactState.UNKNOWN)
            else:
                set_state(token, FactState.NEGATED)
        if self.zone is None:
            set_state(fire(STOVE), FactState.UNKNOWN)

        # --- Camera evaluated / no-event helpers -----------------------------
        set_state(CAMERA_EVALUATED, FactState.SUPPORTED if evaluated else FactState.NEGATED)
        set_state(
            CAMERA_NOT_EVALUATED,
            FactState.NEGATED if evaluated else FactState.SUPPORTED,
        )
        if not evaluated:
            set_state(NO_FIRE, FactState.UNKNOWN)
            set_state(FIRE_ANY, FactState.UNKNOWN)
            set_state(NO_SMOKE, FactState.UNKNOWN)
        else:
            no_fire_state = FactState.NEGATED if accepted_zones else FactState.SUPPORTED
            set_state(NO_FIRE, no_fire_state)
            set_state(
                FIRE_ANY,
                FactState.SUPPORTED if accepted_zones else FactState.NEGATED,
            )
            smoke_state = states[SMOKE]
            if smoke_state is FactState.SUPPORTED:
                set_state(NO_SMOKE, FactState.NEGATED)
            elif smoke_state is FactState.NEGATED:
                set_state(NO_SMOKE, FactState.SUPPORTED)
            else:
                set_state(NO_SMOKE, FactState.UNKNOWN)

        # --- PersonNear and NoPersonLong -------------------------------------
        person_tracking_ok = self.zone is not None and person_tracking_available
        if not person_tracking_ok:
            set_state(PERSON_NEAR, FactState.UNKNOWN)
            set_state(NO_PERSON_LONG, FactState.UNKNOWN)
        else:
            if self._monitoring_since is None:
                self._monitoring_since = now
            latest = window[-1]
            if latest.person_near:
                set_state(PERSON_NEAR, FactState.SUPPORTED)
                self._last_person_near = now
            else:
                set_state(PERSON_NEAR, FactState.NEGATED)
            anchor = (
                self._last_person_near
                if self._last_person_near is not None
                else self._monitoring_since
            )
            if anchor is not None and (now - anchor) >= config.no_person_seconds:
                set_state(NO_PERSON_LONG, FactState.SUPPORTED)
            else:
                set_state(NO_PERSON_LONG, FactState.NEGATED)

        # --- Knowledge-base evaluation ---------------------------------------
        matched_events = [
            rule for rule in EVENT_RULES if _rule_matches(rule, supported, negated)
        ]
        matched_flags = [
            rule for rule in FLAG_RULES if _rule_matches(rule, supported, negated)
        ]

        # First evaluate N/W/D rules, then derive Level(Danger) for K1, then
        # evaluate the full alert-rule list (K1 reads level:danger).
        preliminary = [
            rule
            for rule in ALERT_RULES
            if rule.group != "critical" and _rule_matches(rule, supported, negated)
        ]
        danger_fired = any(rule.level is SystemStatus.DANGER for rule in preliminary)
        if danger_fired:
            set_state(LEVEL_DANGER, FactState.SUPPORTED)
        elif evaluated:
            set_state(LEVEL_DANGER, FactState.NEGATED)
        else:
            set_state(LEVEL_DANGER, FactState.UNKNOWN)

        matched_alert = [
            rule for rule in ALERT_RULES if _rule_matches(rule, supported, negated)
        ]
        matched_levels = [rule for rule in matched_alert if rule.level is not None]

        if matched_levels:
            highest = max(
                (rule.level for rule in matched_levels if rule.level is not None),
                key=lambda level: STATUS_RANK[level],
            )
            winning = [rule for rule in matched_levels if rule.level is highest]
            alert_level: SystemStatus | None = highest
            level = highest
        else:
            winning = []
            alert_level = None
            level = SystemStatus.NORMAL

        # --- Explanations and fired-rule trace -------------------------------
        flag_reasons = [rule.reason for rule in matched_flags]
        if winning:
            core_reasons = [rule.reason for rule in winning]
            if level is SystemStatus.CRITICAL:
                core_reasons.extend(
                    rule.reason for rule in matched_levels if rule.level is SystemStatus.DANGER
                )
            reasons = _unique(core_reasons + flag_reasons)
        elif flag_reasons:
            reasons = _unique(flag_reasons + ["No alert rule fired."])
        elif accepted_zones:
            # A fire fact exists but none of the N/W/D/K rules could fire. In
            # this camera-only build that happens when the stove zone is set
            # but person tracking is unavailable, so N1/N2/W1 cannot decide
            # whether the stove is attended.
            reasons = (
                "Flame accepted, but the attendance rules are inactive "
                "(person tracking is not available).",
            )
        elif any(event == "NotEstablished" for event in matched_events):
            reasons = (
                "Waiting for enough sampled frames before a decision (C7).",
            )
        else:
            reasons = (
                "No fire or smoke accepted after the voting and flicker checks (C6).",
            )

        fired_ids: list[str] = []
        if STOVE in accepted_zones:
            fired_ids.append("O1")
        if OUTSIDE in accepted_zones:
            fired_ids.append("O2")
        if e1_fired:
            fired_ids.append("E1")
        fired_ids.extend(rule.id for rule in matched_events)
        fired_ids.extend(rule.id for rule in matched_flags)
        fired_ids.extend(rule.id for rule in matched_alert)
        rules_fired = _unique(fired_ids)
        level_rules = _unique(rule.id for rule in winning)

        event_types = _unique(rule.conclusion for rule in matched_events)
        flags = _unique(rule.conclusion for rule in matched_flags)

        # --- Confidence of accepted facts ------------------------------------
        accepted_set = set(accepted_zones)
        fire_confidence = 0.0
        if accepted_set:
            for sample in reversed(window):
                confidences = [
                    detection.confidence
                    for zone, detection in sample.zone_fire_boxes
                    if zone in accepted_set
                ]
                if confidences:
                    fire_confidence = max(confidences)
                    break

        smoke_detected = states[SMOKE] is FactState.SUPPORTED
        smoke_confidence = 0.0
        if smoke_detected:
            for sample in reversed(window):
                if sample.smoke_boxes:
                    smoke_confidence = max(d.confidence for d in sample.smoke_boxes)
                    break

        zones = tuple(
            zone for zone in (STOVE, OUTSIDE) if zone in accepted_set
        )
        if zones == (STOVE, OUTSIDE):
            zone_label = "stove zone and outside stove zone"
        elif zones == (STOVE,):
            zone_label = "stove zone"
        elif zones == (OUTSIDE,):
            zone_label = "outside stove zone"
        elif smoke_detected:
            zone_label = "camera view (smoke)"
        else:
            zone_label = "camera view"

        if OUTSIDE in accepted_set:
            primary_zone = "outside"
        elif STOVE in accepted_set:
            primary_zone = "stove"
        elif smoke_detected:
            primary_zone = "smoke"
        else:
            primary_zone = "view"

        if zones and smoke_detected:
            detection_type = "fire+smoke"
        elif zones:
            detection_type = "fire"
        elif smoke_detected:
            detection_type = "smoke"
        else:
            detection_type = ""

        facts = {token: state.value for token, state in states.items()}
        facts_supported = tuple(
            token for token, state in states.items() if state is FactState.SUPPORTED
        )

        return ReasoningResult(
            level=level,
            alert_level=alert_level,
            event_types=tuple(event_types),
            flags=tuple(flags),
            reasons=tuple(reasons),
            rules_fired=tuple(rules_fired),
            level_rules=tuple(level_rules),
            fire_detected=bool(zones),
            smoke_detected=smoke_detected,
            fire_confidence=float(fire_confidence),
            smoke_confidence=float(smoke_confidence),
            max_confidence=float(max(fire_confidence, smoke_confidence)),
            zones=zones,
            zone_label=zone_label,
            primary_zone=primary_zone,
            detection_type=detection_type,
            facts=facts,
            facts_supported=facts_supported,
        )
