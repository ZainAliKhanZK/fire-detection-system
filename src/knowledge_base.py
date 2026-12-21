"""Camera-side knowledge base transcribed from the project report (Appendix A).

The rule catalogue is kept as readable data so the safety logic can be audited
without reading the inference engine in :mod:`src.reasoning`.

What is implemented
-------------------
* Zone ontology: **O1** (stove zone is expected-flame) and **O2** (every other
  zone is unexpected-flame).
* Evidence rules: **E1** (a persistent, flickering fire box becomes Fire).
  **E2** (a still box accepted only when a sensor agrees) is inactive because
  this build has no sensors.
* Classification rules: **C1, C2, C3, C6** (camera version) and **C7**.
* Flag rules: **R5** (possible lookalike), **R6** (unattended stove flame),
  **R7** (spreading fire), **R11** (camera offline notice).
* Alert-level rules: **N1, N2, W1, W2, D1, D2, K1** and **H1** (highest level
  wins, applied by the engine).
* Action rules **T1-T8** live in :mod:`src.alerts`: T1 log only, T2 snapshot +
  Telegram + log for Warning/Danger/Critical, T4 repeat Critical until a user
  replies, T5 cooldown suppression unless the level rises, T6 retry failed
  sends, T7 store Confirm/False-alarm replies and stop repeats, T8 send a
  camera-offline notice once. Sensor-only rules and the local siren (T3) are
  intentionally not active in this camera + Telegram build.

Three-valued facts
------------------
Every fact is **Supported**, **Negated** or **Unknown**. A rule condition in
``all`` must be Supported; a condition in ``none`` must be Negated. An Unknown
fact never satisfies a condition. With no sensors connected, all sensor facts
are Unknown, which is why E2 and every sensor-only rule cannot fire.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.status import SystemStatus

# --------------------------------------------------------------------- fact tokens
CAMERA_EVALUATED = "camera_evaluated"
CAMERA_NOT_EVALUATED = "camera_not_evaluated"
NO_FIRE = "no_fire"
NO_SMOKE = "no_smoke"
FIRE_ANY = "fire:any"
SMOKE = "smoke"
FLICKERING = "flickering"
GROWING = "growing"
PERSON_NEAR = "person_near"
NO_PERSON_LONG = "no_person_long"
LEVEL_DANGER = "level:danger"

# Tokens are ``fact:zone`` with the zone tokens below.
STOVE = "stove"
OUTSIDE = "outside"


def voted_fire(zone: str) -> str:
    return f"voted_fire:{zone}"


def fire(zone: str) -> str:
    return f"fire:{zone}"


# Human-readable labels for the dashboard / event log.
FACT_LABELS: dict[str, str] = {
    CAMERA_EVALUATED: "Camera window evaluated",
    CAMERA_NOT_EVALUATED: "Waiting for enough sampled frames",
    NO_FIRE: "No accepted fire in any zone",
    NO_SMOKE: "No accepted smoke",
    FIRE_ANY: "Fire accepted in some zone",
    SMOKE: "Smoke accepted (voted)",
    FLICKERING: "Fire box flickering",
    GROWING: "Fire box growing",
    PERSON_NEAR: "Person near stove zone",
    NO_PERSON_LONG: "No person near stove for the configured time",
    LEVEL_DANGER: "Danger level derived",
    voted_fire(STOVE): "Voted fire box (stove zone)",
    voted_fire(OUTSIDE): "Voted fire box (outside stove zone)",
    fire(STOVE): "Fire (stove zone)",
    fire(OUTSIDE): "Fire (outside stove zone)",
    # Sensor facts are always Unknown in this camera-only build.
    "sensor_flame": "Flame sensor active (sensor not connected)",
    "sensor_smoke_high": "Smoke sensor high (sensor not connected)",
    "temp_high": "Temperature high (sensor not connected)",
    "temp_rising": "Temperature rising (sensor not connected)",
    "sensor_offline": "Sensor unit offline (no sensor unit in this build)",
}

SENSOR_FACTS: tuple[str, ...] = (
    "sensor_flame",
    "sensor_smoke_high",
    "temp_high",
    "temp_rising",
    "sensor_offline",
)


# ----------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rule:
    """One declarative rule from the report's rule catalogue."""

    id: str
    group: str  # "event" | "flag" | "level" | "critical"
    conclusion: str
    reason: str
    all: tuple[str, ...] = ()   # these facts must be Supported
    none: tuple[str, ...] = ()  # these facts must be Negated
    level: SystemStatus | None = None


# A.3 Classification rules. C4/C5 need sensors and are omitted; C6 is the
# camera-only "No event" rule (the sensor clauses cannot be satisfied without a
# sensor unit, so camera facts alone decide it in this build).
EVENT_RULES: tuple[Rule, ...] = (
    Rule(
        id="C1",
        group="event",
        conclusion="StoveFlame",
        all=(fire(STOVE),),
        reason="Flame in the stove zone (C1).",
    ),
    Rule(
        id="C2",
        group="event",
        conclusion="UnexpectedFire",
        all=(fire(OUTSIDE),),
        reason="Fire outside the stove zone (C2).",
    ),
    Rule(
        id="C3",
        group="event",
        conclusion="SmokeEvent",
        all=(SMOKE,),
        reason="Smoke seen by the camera (C3).",
    ),
    Rule(
        id="C6",
        group="event",
        conclusion="NoEvent",
        all=(CAMERA_EVALUATED, NO_FIRE, NO_SMOKE),
        reason="No fire or smoke after the voting check (C6).",
    ),
    Rule(
        id="C7",
        group="event",
        conclusion="NotEstablished",
        all=(CAMERA_NOT_EVALUATED,),
        reason="Not enough sampled frames yet to decide (C7).",
    ),
)

# A.4 Flag rules that can fire from camera facts. R1-R4 and R8-R10, R12 need
# sensor facts; they remain Unknown and never fire in this build.
FLAG_RULES: tuple[Rule, ...] = (
    Rule(
        id="R5",
        group="flag",
        conclusion="PossibleLookalike(stove)",
        all=(voted_fire(STOVE),),
        none=(FLICKERING, fire(STOVE)),
        reason="Possible lookalike: still fire-like box in the stove zone with no sensor agreement (R5).",
    ),
    Rule(
        id="R5",
        group="flag",
        conclusion="PossibleLookalike(outside)",
        all=(voted_fire(OUTSIDE),),
        none=(FLICKERING, fire(OUTSIDE)),
        reason="Possible lookalike: still fire-like box outside the stove zone with no sensor agreement (R5).",
    ),
    Rule(
        id="R6",
        group="flag",
        conclusion="UnattendedStoveFlame",
        all=(fire(STOVE), NO_PERSON_LONG),
        reason="Stove flame left unattended (R6).",
    ),
    Rule(
        id="R7",
        group="flag",
        conclusion="SpreadingFire",
        all=(FIRE_ANY, GROWING),
        reason="Fire is growing (R7).",
    ),
)

# A.5 Alert-level rules. K1 reads Level(Danger), so the engine derives
# ``level:danger`` after evaluating N/W/D rules and before K1.
ALERT_RULES: tuple[Rule, ...] = (
    Rule(
        id="N1",
        group="level",
        conclusion="Normal",
        level=SystemStatus.NORMAL,
        all=(fire(STOVE), PERSON_NEAR),
        none=(GROWING,),
        reason="Attended stove flame: fire in the stove zone, person near and flame not growing (N1).",
    ),
    Rule(
        id="N2",
        group="level",
        conclusion="Normal",
        level=SystemStatus.NORMAL,
        all=(fire(STOVE),),
        none=(PERSON_NEAR, NO_PERSON_LONG, GROWING),
        reason="Stove flame with a person only just away (N2).",
    ),
    Rule(
        id="W1",
        group="level",
        conclusion="Warning",
        level=SystemStatus.WARNING,
        all=(fire(STOVE), NO_PERSON_LONG),
        none=(GROWING,),
        reason="Unattended stove flame: no person near for the configured time (W1).",
    ),
    Rule(
        id="W2",
        group="level",
        conclusion="Warning",
        level=SystemStatus.WARNING,
        all=(SMOKE,),
        reason="Smoke seen by the camera (W2).",
    ),
    Rule(
        id="D1",
        group="level",
        conclusion="Danger",
        level=SystemStatus.DANGER,
        all=(fire(OUTSIDE),),
        reason="Fire outside the stove zone (D1).",
    ),
    Rule(
        id="D2",
        group="level",
        conclusion="Danger",
        level=SystemStatus.DANGER,
        all=(fire(STOVE), GROWING),
        reason="Stove flame is growing quickly (D2).",
    ),
    Rule(
        id="K1",
        group="critical",
        conclusion="Critical",
        level=SystemStatus.CRITICAL,
        all=(LEVEL_DANGER, SMOKE),
        reason="Danger conditions together with smoke (K1).",
    ),
)

# Kept for transparency / documentation: rules in the report that cannot fire
# because this build deliberately has no physical sensor unit.
SENSOR_ONLY_RULES_NOT_ACTIVE: tuple[str, ...] = (
    "E2 (still box accepted only when a sensor agrees)",
    "W3 (smoke sensor high alone -> Warning)",
    "D3 (flame sensor active with no stove fire -> Danger)",
    "D4 (temperature rising and high -> Danger)",
    "K2 (confirmed fire outside stove with rising temperature -> Critical)",
    "C4 (flame sensor event)",
    "C5 (heat build-up event)",
    "R1, R2, R3, R4, R8, R9 (sensor confirmation / sensor-only tags)",
    "R10, R12 (sensor offline / monitoring lost with both sources offline)",
    "T3 (local siren for Danger/Critical)",
)
