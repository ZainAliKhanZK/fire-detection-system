"""Tests for the camera-side knowledge base and reasoning engine (Appendix A)."""

import pytest

from src.detection import Detection
from src.knowledge_base import (
    SENSOR_FACTS,
    fire,
    voted_fire,
)
from src.knowledge_base import OUTSIDE, STOVE
from src.reasoning import ReasoningEngine, RuleConfig
from src.status import SystemStatus
from src.zone import StoveZone

WIDTH, HEIGHT = 640, 480
FRAME_SHAPE = (HEIGHT, WIDTH, 3)
ZONE = StoveZone(0.25, 0.25, 0.75, 0.75)  # pixels x 160-480, y 120-360
INSIDE = (320, 240)
OUTSIDE_POINT = (60, 60)

NEAR_PERSON = Detection("person", 0.9, (100, 200, 230, 340))  # overlaps zone
MARGIN_PERSON = Detection("person", 0.9, (80, 180, 110, 300))  # 50 px left of zone
FAR_PERSON = Detection("person", 0.9, (10, 10, 60, 80))  # > 60 px from zone


def _fire(center, half=32, conf=0.9) -> Detection:
    x, y = center
    return Detection("fire", conf, (x - half, y - half, x + half, y + half))


def _smoke(conf=0.7) -> Detection:
    return Detection("smoke", conf, (10, 10, 40, 40))


def _alternating_fire(center, index: int, conf=0.9) -> Detection:
    # Alternating box area makes the box flicker without overall growth.
    return _fire(center, half=28 if index % 2 == 0 else 38, conf=conf)


def _feed(
    engine: ReasoningEngine,
    count: int,
    *,
    center=OUTSIDE_POINT,
    persons=(),
    smoke=False,
    start: float = 0.0,
) -> object:
    """Feed *count* flickering sampled frames and return the last result."""
    result = None
    for index in range(count):
        fires = [_alternating_fire(center, index)]
        smokes = [_smoke()] if smoke else []
        person_list = None if persons is None else list(persons)
        result = engine.update(
            fires, smokes, person_list, FRAME_SHAPE, now=start + index
        )
    return result


# ------------------------------------------------------------------ voting / E1
def test_first_two_samples_are_not_evaluated_c7():
    engine = ReasoningEngine(zone=ZONE)
    fires = [_alternating_fire(OUTSIDE_POINT, 0)]
    for index in range(2):
        result = engine.update(
            [_alternating_fire(OUTSIDE_POINT, index)], [], [], FRAME_SHAPE, now=index
        )

    assert result.level is SystemStatus.NORMAL
    assert result.alert_level is None
    assert result.event_types == ("NotEstablished",)
    assert "C7" in result.rules_fired
    assert result.facts[voted_fire(OUTSIDE)] == "Unknown"
    assert result.fire_detected is False


def test_three_of_five_vote_accepts_flickering_fire():
    engine = ReasoningEngine(zone=ZONE)
    samples = [
        [_fire(OUTSIDE_POINT, 28)],
        [_fire(OUTSIDE_POINT, 38)],
        [],
        [_fire(OUTSIDE_POINT, 28)],
        [],
    ]
    result = None
    for index, fires in enumerate(samples):
        result = engine.update(fires, [], [], FRAME_SHAPE, now=index)

    assert result.facts[voted_fire(OUTSIDE)] == "Supported"
    assert result.fire_detected is True
    assert "O2" in result.rules_fired
    assert "E1" in result.rules_fired
    assert "C2" in result.rules_fired
    assert "D1" in result.rules_fired
    assert result.alert_level is SystemStatus.DANGER
    assert result.level is SystemStatus.DANGER


def test_two_of_five_vote_is_not_enough():
    engine = ReasoningEngine(zone=ZONE)
    samples = [
        [_fire(OUTSIDE_POINT, 28)],
        [_fire(OUTSIDE_POINT, 38)],
        [],
        [],
        [],
    ]
    result = None
    for index, fires in enumerate(samples):
        result = engine.update(fires, [], [], FRAME_SHAPE, now=index)

    assert result.facts[voted_fire(OUTSIDE)] == "Negated"
    assert result.fire_detected is False
    assert result.alert_level is None
    assert "E1" not in result.rules_fired
    assert "C6" in result.rules_fired
    assert result.event_types == ("NoEvent",)


def test_still_box_is_rejected_as_possible_lookalike_r5():
    engine = ReasoningEngine(zone=ZONE)
    result = None
    for index in range(5):
        result = engine.update(
            [_fire(OUTSIDE_POINT, 35)], [], [], FRAME_SHAPE, now=index
        )

    assert result.facts[voted_fire(OUTSIDE)] == "Supported"
    assert result.facts["flickering"] == "Negated"
    assert result.facts[fire(OUTSIDE)] == "Negated"
    assert result.fire_detected is False
    assert result.level is SystemStatus.NORMAL
    assert result.alert_level is None
    assert "R5" in result.rules_fired
    assert "E1" not in result.rules_fired
    assert "C6" in result.rules_fired
    assert "PossibleLookalike(outside)" in result.flags
    assert any("lookalike" in reason.lower() for reason in result.reasons)


# ------------------------------------------------------------- stove + person
def test_attended_stove_flame_is_normal_n1():
    engine = ReasoningEngine(zone=ZONE)
    result = _feed(engine, 5, center=INSIDE, persons=[NEAR_PERSON])

    assert result.level is SystemStatus.NORMAL
    assert result.alert_level is SystemStatus.NORMAL
    assert result.fire_detected is True
    assert result.fire_confidence == pytest.approx(0.9)
    assert result.zones == (STOVE,)
    assert result.event_types == ("StoveFlame",)
    for rule_id in ("O1", "E1", "C1", "N1"):
        assert rule_id in result.rules_fired
    for other in ("N2", "W1", "W2", "D1", "D2", "K1", "R6", "R7"):
        assert other not in result.rules_fired
    assert result.facts["person_near"] == "Supported"
    assert result.facts["no_person_long"] == "Negated"
    assert result.facts["growing"] == "Negated"


def test_person_only_within_margin_counts_as_near_and_margin_is_configurable():
    default_engine = ReasoningEngine(zone=ZONE)
    near_result = _feed(
        default_engine, 3, center=INSIDE, persons=[MARGIN_PERSON]
    )
    assert near_result.facts["person_near"] == "Supported"
    assert "N1" in near_result.rules_fired

    strict_engine = ReasoningEngine(
        config=RuleConfig(person_margin_px=20.0), zone=ZONE
    )
    not_near_result = _feed(
        strict_engine, 3, center=INSIDE, persons=[MARGIN_PERSON]
    )
    assert not_near_result.facts["person_near"] == "Negated"
    assert "N2" in not_near_result.rules_fired
    assert "N1" not in not_near_result.rules_fired


def test_far_person_is_not_near():
    engine = ReasoningEngine(zone=ZONE)
    result = _feed(engine, 3, center=INSIDE, persons=[FAR_PERSON])
    assert result.facts["person_near"] == "Negated"


def test_person_leaves_then_unattended_warning_w1_and_r6_then_returns_n1():
    engine = ReasoningEngine(
        config=RuleConfig(no_person_seconds=10.0), zone=ZONE
    )

    def step(index: int, now: float, persons):
        result = engine.update(
            [_alternating_fire(INSIDE, index)],
            [],
            list(persons),
            FRAME_SHAPE,
            now=now,
        )
        return result

    # Person near for 3 samples: attended -> N1 Normal.
    for index in range(3):
        result = step(index, float(index), [NEAR_PERSON])
    assert result.alert_level is SystemStatus.NORMAL
    assert "N1" in result.rules_fired

    # Person has just left (at t=2), less than 10 s ago: N2 Normal.
    for index, now in ((3, 3.0), (4, 4.0), (5, 5.0)):
        result = step(index, now, [])
    assert result.alert_level is SystemStatus.NORMAL
    assert "N2" in result.rules_fired
    assert "N1" not in result.rules_fired
    assert "W1" not in result.rules_fired
    assert result.facts["no_person_long"] == "Negated"
    assert "R6" not in result.rules_fired

    # 10 s after the last near detection: unattended -> W1 Warning + R6.
    result = step(6, 12.0, [])
    assert result.alert_level is SystemStatus.WARNING
    assert result.level is SystemStatus.WARNING
    assert "W1" in result.rules_fired
    assert "R6" in result.rules_fired
    assert "UnattendedStoveFlame" in result.flags
    assert "N2" not in result.rules_fired
    assert result.facts["no_person_long"] == "Supported"
    assert result.facts["growing"] == "Negated"

    # Person comes back: NoPersonLong becomes Negated, N1 replaces W1.
    result = step(7, 13.0, [NEAR_PERSON])
    assert result.alert_level is SystemStatus.NORMAL
    assert "N1" in result.rules_fired
    assert "W1" not in result.rules_fired
    assert "R6" not in result.rules_fired
    assert result.facts["no_person_long"] == "Negated"


def test_growing_stove_flame_is_danger_d2_and_r7():
    engine = ReasoningEngine(zone=ZONE)
    halves = [20, 28, 36, 44, 52]
    result = None
    for index, half in enumerate(halves):
        result = engine.update(
            [_fire(INSIDE, half)], [], [NEAR_PERSON], FRAME_SHAPE, now=index
        )

    assert result.facts["growing"] == "Supported"
    assert result.facts["flickering"] == "Supported"
    assert result.level is SystemStatus.DANGER
    assert result.alert_level is SystemStatus.DANGER
    assert "D2" in result.rules_fired
    assert "R7" in result.rules_fired
    assert "SpreadingFire" in result.flags
    assert "N1" not in result.rules_fired
    assert "W1" not in result.rules_fired
    assert any("growing" in reason.lower() for reason in result.reasons)


def test_growing_fire_outside_stove_is_danger_d1():
    engine = ReasoningEngine(zone=ZONE)
    halves = [20, 28, 36, 44, 52]
    result = None
    for index, half in enumerate(halves):
        result = engine.update(
            [_fire(OUTSIDE_POINT, half)], [], [], FRAME_SHAPE, now=index
        )

    assert result.level is SystemStatus.DANGER
    assert result.alert_level is SystemStatus.DANGER
    assert "D1" in result.rules_fired
    assert "D2" not in result.rules_fired
    assert "R7" in result.rules_fired


# ------------------------------------------------------------------ smoke / K1
def test_smoke_only_is_warning_w2():
    engine = ReasoningEngine(zone=ZONE)
    result = None
    for index in range(3):
        result = engine.update([], [_smoke(0.66)], [], FRAME_SHAPE, now=index)

    assert result.smoke_detected is True
    assert result.fire_detected is False
    assert result.smoke_confidence == pytest.approx(0.66)
    assert result.level is SystemStatus.WARNING
    assert result.alert_level is SystemStatus.WARNING
    assert "C3" in result.rules_fired
    assert "W2" in result.rules_fired
    assert "C6" not in result.rules_fired


def test_attended_stove_flame_plus_smoke_reports_highest_warning():
    engine = ReasoningEngine(zone=ZONE)
    result = _feed(
        engine, 5, center=INSIDE, persons=[NEAR_PERSON], smoke=True
    )

    assert result.alert_level is SystemStatus.WARNING
    assert result.level is SystemStatus.WARNING
    assert result.detection_type == "fire+smoke"
    assert "N1" in result.rules_fired
    assert "W2" in result.rules_fired
    assert "K1" not in result.rules_fired  # no Danger level fired
    assert result.level_rules == ("W2",)


def test_outside_fire_with_smoke_is_critical_k1():
    engine = ReasoningEngine(zone=ZONE)
    result = _feed(engine, 5, center=OUTSIDE_POINT, smoke=True)

    assert result.level is SystemStatus.CRITICAL
    assert result.alert_level is SystemStatus.CRITICAL
    assert result.fire_detected is True
    assert result.smoke_detected is True
    assert result.facts["level:danger"] == "Supported"
    for rule_id in ("O2", "E1", "C2", "C3", "D1", "W2", "K1"):
        assert rule_id in result.rules_fired
    assert "K1" in result.level_rules
    assert result.detection_type == "fire+smoke"
    assert any("K1" in reason for reason in result.reasons)


def test_growing_stove_flame_with_smoke_is_critical_k1():
    engine = ReasoningEngine(zone=ZONE)
    result = None
    for index, half in enumerate([20, 28, 36, 44, 52]):
        result = engine.update(
            [_fire(INSIDE, half)],
            [_smoke()],
            [NEAR_PERSON],
            FRAME_SHAPE,
            now=index,
        )

    assert result.alert_level is SystemStatus.CRITICAL
    assert "D2" in result.rules_fired
    assert "K1" in result.rules_fired
    assert "N1" not in result.rules_fired


# ----------------------------------------------------- zones, absence, sensors
def test_zone_absent_treats_all_fire_as_outside():
    engine = ReasoningEngine(zone=None)
    result = _feed(engine, 5, center=INSIDE)

    assert result.zones == (OUTSIDE,)
    assert result.facts[voted_fire(OUTSIDE)] == "Supported"
    assert result.facts[fire(STOVE)] == "Unknown"
    assert "O2" in result.rules_fired
    assert "O1" not in result.rules_fired
    assert result.alert_level is SystemStatus.DANGER


def test_no_person_detector_marks_attendance_facts_unknown():
    engine = ReasoningEngine(zone=ZONE)
    result = _feed(engine, 5, center=INSIDE, persons=None)

    assert result.fire_detected is True
    assert result.facts["person_near"] == "Unknown"
    assert result.facts["no_person_long"] == "Unknown"
    assert result.level is SystemStatus.NORMAL
    assert result.alert_level is None
    assert "N1" not in result.rules_fired
    assert "N2" not in result.rules_fired
    assert "W1" not in result.rules_fired
    assert "C6" not in result.rules_fired
    assert any("attendance rules are inactive" in reason for reason in result.reasons)


def test_sensor_facts_are_unknown_and_sensor_rules_never_fire():
    engine = ReasoningEngine(zone=ZONE)
    result = _feed(
        engine, 5, center=INSIDE, persons=[NEAR_PERSON], smoke=True
    )
    for token in SENSOR_FACTS:
        assert result.facts[token] == "Unknown"

    engine = ReasoningEngine(zone=ZONE)
    result = _feed(engine, 5, center=OUTSIDE_POINT, smoke=True)
    for rule_id in ("E2", "W3", "D3", "D4", "K2", "C4", "C5", "R1", "R2", "R3", "R4", "R8", "R9", "R10", "R12"):
        assert rule_id not in result.rules_fired


def test_rule_config_validates_thresholds():
    with pytest.raises(ValueError):
        RuleConfig(vote_window=0)
    with pytest.raises(ValueError):
        RuleConfig(vote_window=5, vote_min_hits=6)
    with pytest.raises(ValueError):
        RuleConfig(vote_min_hits=0)
    with pytest.raises(ValueError):
        RuleConfig(grow_ratio=1.0)
    with pytest.raises(ValueError):
        RuleConfig(flicker_min=-0.1)
    with pytest.raises(ValueError):
        RuleConfig(person_margin_px=-1.0)
    with pytest.raises(ValueError):
        RuleConfig(no_person_seconds=-1.0)
