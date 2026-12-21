# Architecture — Camera-Only Rules + Telegram Alerts

This document explains how the camera-based Fire & Smoke Detection System is put
together: capture, pretrained detection, the camera-side reasoning engine that
implements the KRR report's camera rules, Telegram action rules, storage and the
dashboard. It also states clearly what is intentionally absent.

## 1. Scope

**Implemented**

- Video capture from a laptop webcam index or a phone IP camera stream
  (`http://…/video` MJPEG or RTSP) with automatic retry and a clear disconnected state.
- Pretrained YOLOv8n **fire/smoke** detection on the newest available AI frame.
- **Decoupled live feed:** capture/display and AI inference are separate
  threads, so the annotated video is published at the camera's frame rate even
  on a CPU that can only run inference at a few frames per second.
- Pretrained YOLOv8n **COCO person** detection on sampled AI frames, used only to
  decide whether a person is near the stove zone.
- Camera-side rule engine from the report's Appendix A: 3-of-5 voting, flicker
  and growth checks, stove-zone classification, attendance timing, rule traces
  and highest-level selection.
- Telegram alerting with snapshot + inline **Confirm / False alarm** buttons,
  Critical repeat until reply, cooldown suppression, failed-send retry, reply
  storage and one camera-offline notice per outage.
- Streamlit dashboard and SQLite (`detections` history + `events` log).

**Not implemented (by design)**

- Physical sensors, ESP32 firmware, sensor HTTP endpoint, Prolog engine.
- Sensor-dependent rules (`E2`, `W3`, `D3`, `D4`, `K2`, `C4`, `C5`, `R1`–`R4`,
  `R8`–`R10`, `R12`): all sensor facts remain `Unknown`, which never satisfies a
  rule condition.
- Local siren (`T3`).

## 2. High-level diagram

```text
Camera source (webcam index / phone URL / video file)
        │ BGR frames
        ▼
src/camera.py  CameraStream
  open / read / release, reconnect, file FPS pacing
        │
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│ src/stream.py  DetectionService  (two daemon threads)               │
│                                                                     │
│  Capture/display thread                 AI/detection thread         │
│  • reads every camera frame             • waits for newest raw frame│
│  • annotates with latest overlay        • FireSmokeDetector.predict │
│  • JPEG-encodes and publishes           • every SAMPLE_EVERYth AI   │
│    StreamSnapshot at camera rate          frame: PersonDetector +   │
│  • handles reconnect / T8 offline         ReasoningEngine.update    │
│  • new raw frame ──► [latest frame slot + Condition] ──►            │
│                    ◄── overlay: detections, status ◄──              │
│                                         • log accepted facts        │
│                                         • AlertManager.process      │
└─────────────────────────────────────────────────────────────────────┘
        │ get_snapshot() from independent Streamlit fragments
        ▼
dashboard/app.py  Streamlit UI
  live feed fragment (0.07 s) │ summary/info (0.5 s) │ tables (0.75 s)

Telegram path (inside AlertManager daemon thread):
  alerts.py ──► telegram_bot.TelegramClient ──► Bot API (sendPhoto, getUpdates, …)
  events row records telegram_status (pending/sent/retrying/disabled/suppressed),
  telegram_message_id, reply and replied_at.
```

## 3. Module responsibilities

| Module | Responsibility | Key API |
|---|---|---|
| `src/config.py` | Read settings from environment/optional `.env`, resolve paths against project root, clamp invalid values | `get_settings() -> Settings` |
| `src/camera.py` | Open webcam/URL/file, read frames, release, validate URLs, expose native FPS pacing for local files | `CameraStream.open()/read()/release()`, `.frame_interval`, `normalize_stream_url()`, `parse_source()` |
| `src/detection.py` | Load pretrained weights, run inference, map classes; `PersonDetector` keeps only COCO class 0 | `FireSmokeDetector.predict()`, `PersonDetector.predict()`, `build_class_map()` |
| `src/zone.py` | Normalized stove rectangle `(x1, y1, x2, y2)` in 0..1, pixel conversion, box-centre membership, margin test, JSON load/save/clear | `StoveZone`, `load_zone()`, `save_zone()`, `clear_zone()`, `ZoneError` |
| `src/knowledge_base.py` | Report rule catalogue as data (`Rule`), fact labels, list of inactive sensor/out-of-scope rules | `EVENT_RULES`, `FLAG_RULES`, `ALERT_RULES`, `SENSOR_FACTS`, `FACT_LABELS`, `SENSOR_ONLY_RULES_NOT_ACTIVE` |
| `src/status.py` | Status enum, severity rank, colours, icons, descriptions | `SystemStatus`, `STATUS_RANK`, `STATUS_COLORS`, `STATUS_ICONS`, `STATUS_DESCRIPTIONS` |
| `src/reasoning.py` | Stateful per-window facts and rule evaluation; no I/O | `ReasoningEngine.update(...) -> ReasoningResult`, `RuleConfig`, `FactState` |
| `src/alerts.py` | Action rules T1/T2/T4–T8: event logging, snapshots, inline buttons, cooldown, retries, repeats, reply polling, offline notice | `AlertManager.process()`, `.notify_camera_offline()`, `.notify_camera_online()`, `.start()/.stop()`, `.get_status()`, `AlertConfig` |
| `src/telegram_bot.py` | Thin Bot API client over `requests`; all calls POST, configurable base URL for a local stub | `TelegramClient.send_photo()`, `.send_message()`, `.get_updates()`, `.answer_callback_query()`, `.edit_message_reply_markup()` |
| `src/database.py` | Create/query SQLite `detections` and `events` tables; short-lived connections, WAL mode | `DetectionDatabase.log_detection()/get_history()`, `.log_event()/get_events()/get_event()`, `.update_event_*()`, `.record_event_reply()` |
| `src/utils.py` | Annotate boxes/labels/status/FPS + zone outline, JPEG encoding, FPS counter, timestamp | `annotate_frame()`, `encode_frame_jpeg()`, `FpsCounter`, `format_timestamp()` |
| `src/stream.py` | Two-thread service: capture/display loop + AI/reasoning loop; shared newest-frame slot and epoch-based reset; owns alert-manager lifecycle; publishes snapshots | `DetectionService.start()/stop()/get_snapshot()/get_alert_status()`, `StreamSnapshot` |
| `src/main.py` | Launcher: `python -m src.main` runs Streamlit on `dashboard/app.py` | `main()` |
| `dashboard/app.py` | UI only; builds service, detectors, zone, alert manager on Start and renders snapshots/queries | Streamlit page |
| `scripts/download_model.py` | Download/verify the two checkpoints (`--model all|fire-smoke|person`, `--force`) | CLI |

## 4. Per-frame / per-window data flow

1. `DetectionService.start()` creates two daemon threads and a shared
   `threading.Condition` guarding the public `StreamSnapshot`, the newest raw
   frame slot (`_latest_frame`, `_frame_seq`) and a reset epoch counter.
2. **Capture/display thread** (`_run_capture`) opens `CameraStream(source)` in a
   loop. If opening or reading fails it releases the camera, marks
   `Disconnected` with an error message, clears stale decisions, and retries
   after ~1.5–2 s. Local video files are paced to their native FPS; webcams and
   network streams block in `read()` at their own rate.
3. On every received camera frame:
   - The raw frame is placed in the newest-frame slot and the condition is
     notified so the AI thread can pick it up.
   - The capture thread reads the current overlay (latest raw fire/smoke boxes,
     person boxes, level and zone), draws them with `annotate_frame`, encodes a
     JPEG and publishes `frame_jpeg`, live feed `fps`, `frames_processed`,
     timestamp and connection state in `StreamSnapshot`.
   - This loop does **not** run inference, so it publishes at camera frame rate.
4. **AI/detection thread** (`_run_detector`) waits for a frame sequence number
   newer than the last one it processed, then copies the newest frame. It never
   queues old frames: if inference is slower than the camera, intermediate
   frames are simply skipped for AI while the live feed has already shown them.
   - `FireSmokeDetector.predict(frame)` runs on every AI-processed frame
     (`IMAGE_SIZE`, default 416) and returns `fire` / `smoke` `Detection`s above
     `CONFIDENCE_THRESHOLD` (default 0.35).
   - Every `SAMPLE_EVERY`-th **AI-processed** frame (default 5), it also runs:
     - `PersonDetector.predict(frame)` (`PERSON_IMAGE_SIZE`, default 320)
       returning `person` detections above `PERSON_CONFIDENCE_THRESHOLD`
       (default 0.40); if unavailable or raising, `person_detections=None`
       (person facts become `Unknown`).
     - `ReasoningEngine.update(fire, smoke, person, frame.shape, now)` to record
       one sample, recompute facts over the last `VOTE_WINDOW` samples and
       evaluate the rules.
     - Accepted `fire` / `smoke` facts are logged to `detections` (throttled per
       class by `EVENT_LOG_COOLDOWN_SECONDS`).
     - `AlertManager.process(result, annotated_frame, camera_label,
       timestamp=...)` logs an `events` row when the decision signature changed
       and schedules Telegram work according to T1/T2/T4/T5.
   - After each AI frame it updates the snapshot fields it owns:
     `detections`, `inference_fps`, `ai_frames_processed`; on sampled frames it
     also updates `person_detections`, `status` and `samples_processed`.
5. **Disconnect/reset safety:** a camera failure calls `_clear_decision_state()`,
   which increments `_reset_epoch`, drops the raw frame slot and clears stale
   status/detections. Any in-flight inference that started before the reset is
   discarded by epoch checks, so a stale frame cannot log events or trigger
   Telegram. The AI thread also resets its `ReasoningEngine` when it sees the
   new epoch.
6. **Camera-offline notice:** after `CAMERA_OFFLINE_SECONDS` (default 10 s) of
   failure the capture thread calls `AlertManager.notify_camera_offline()` once
   (`R11` + `T8`). On the next received frame it calls `notify_camera_online()`
   so a later outage produces a new notice.
7. **Streamlit dashboard:** reads `service.get_snapshot()` and the SQLite tables
   in independent fragments: live feed video every 0.07 s, summary/info every
   0.5 s, event/history tables every 0.75 s. Heavy tables and DB queries never
   run in the fast video fragment.

### Decision windows and timing

- The **live feed** is published at camera rate; **fire/smoke inference** runs
  on the newest available frame as fast as the CPU allows; **rule reasoning**
  consumes only sampled AI frames.
- With defaults `SAMPLE_EVERY=5` and `VOTE_WINDOW=5`, a 7 AI FPS CPU produces a
  rule sample roughly every 0.7 s, the first evaluation after 3 samples (~2.1 s)
  and a full 5-sample window in ~3.5 s. Faster hardware or a smaller `IMAGE_SIZE`
  shortens this; slower hardware lengthens it.
- `IMAGE_SIZE` and `PERSON_IMAGE_SIZE` are model input sizes only; the displayed
  video resolution is unchanged.
- A window is evaluated after `evaluation_min_samples = max(3, VOTE_MIN_HITS)`
  sampled frames have been collected. Before that, the result is **Normal** with
  event `NotEstablished` (`C7`) and no alert level.
- The no-person timer starts at the first evaluated sample (or resets when the
  camera reconnects) and is anchored to the last sample with a person near the
  stove. `NoPersonLong` becomes Supported when `now - anchor >= NO_PERSON_SECONDS`.
- `now` is `time.monotonic()` in production and is injectable in tests.

## 5. Reasoning engine

### 5.1 Facts and three-valued logic

`ReasoningEngine` computes facts with state `Supported`, `Negated`, or
`Unknown`. A rule in `knowledge_base.py` has `all` facts that must be Supported
and `none` facts that must be Negated; `Unknown` never satisfies either.

Facts computed from camera + person evidence:

| Fact token | Supported when | Negated when | Unknown when |
|---|---|---|---|
| `voted_fire:stove` / `voted_fire:outside` | ≥ `VOTE_MIN_HITS` of the last `VOTE_WINDOW` samples have a fire box whose centre is in that zone | evaluated and vote below threshold | not evaluated yet, or `stove` when no zone is set |
| `smoke` | ≥ `VOTE_MIN_HITS` sampled frames contain a smoke box | evaluated and below threshold | not evaluated yet |
| `flickering` | max relative change in fire-box area or aspect between consecutive fire samples > `FLICKER_MIN` | evaluated, ≥ 3 fire samples, variation ≤ threshold | evaluated with < 3 fire samples |
| `growing` | latest fire-box area > `GROW_RATIO` × earliest fire-box area in the window | evaluated with ≥ 3 fire samples and ratio not exceeded | evaluated with < 3 fire samples |
| `fire:stove` / `fire:outside` | decided by `E1`: voted fire in zone AND `flickering` Supported | voted fire in zone but `flickering` Negated (still box → `R5`), or zone not voted | not evaluated / not enough fire samples (E2 can never fire because sensors are Unknown) |
| `fire:any` | at least one zone accepted | evaluated and no zone accepted | not evaluated yet |
| `no_fire` | evaluated and no zone accepted | a zone is accepted | not evaluated yet |
| `no_smoke` | evaluated and `smoke` Negated | `smoke` Supported | not evaluated yet |
| `camera_evaluated` / `camera_not_evaluated` | window has ≥ `evaluation_min_samples` samples | otherwise | — |
| `person_near` | a person box in the latest sample overlaps or is within `PERSON_MARGIN_PX` of the stove zone | person tracking available and no such box | no stove zone or person tracking unavailable |
| `no_person_long` | person tracking available and no near-person for `NO_PERSON_SECONDS` | tracking available and time not elapsed | no zone or person tracking unavailable |
| `level:danger` | any Danger-level rule fired in this window | evaluated and none fired | not evaluated yet |

Sensor facts (`sensor_flame`, `sensor_smoke_high`, `temp_high`, `temp_rising`,
`sensor_offline`) are always `Unknown`. They appear in the dashboard facts table
labelled as sensor facts not connected.

Flicker/growth details: per sample the engine takes the largest fire box,
computes its area as a fraction of frame area and its aspect ratio. Flicker is
the maximum over consecutive fire samples of
`max(|Δarea| / max(area), |Δaspect| / max(aspect))`. Growth compares the latest
fire sample's area with the earliest in the window. Live-box inference can
therefore produce `growing` toggling as boxes change size; alert-level rules
still choose the highest level and the event/cooldown logic handles repeats.

### 5.2 Active rules (transcribed from Appendix A)

Zone/evidence:

- **O1** `stove` zone is expected flame; **O2** every other zone is unexpected
  flame. With no zone, all detections are outside.
- **E1** `VotedFireBox(zone) ∧ Flickering → Fire(zone)`.
- **E2** (still box + sensor agreement) is inactive.

Classification (camera versions; sensor-only C4/C5 inactive):

- **C1** `Fire(stove) → StoveFlame`
- **C2** `Fire(outside) → UnexpectedFire`
- **C3** `Smoke → SmokeEvent` (the sensor-high alternative never holds)
- **C6** `CameraEvaluated ∧ NoFire ∧ NoSmoke → NoEvent` (camera-only version
  of the no-event rule; sensor clauses are not required because this build has
  no sensors)
- **C7** `NotEvaluated → NotEstablished`

Flags:

- **R5** voted still fire box with no accepted fire → `PossibleLookalike(zone)`
- **R6** `Fire(stove) ∧ NoPersonLong → UnattendedStoveFlame`
- **R7** `Fire(any) ∧ Growing → SpreadingFire`
- **R11** tracked by the worker/alert manager as a camera offline notice

Alert levels (evaluated in a fixed sequence so `K1` can read `Level(Danger)`):

| Rule | `all` | `none` | Level |
|---|---|---|---|
| `N1` | `fire:stove`, `person_near` | `growing` | Normal |
| `N2` | `fire:stove` | `person_near`, `no_person_long`, `growing` | Normal |
| `W1` | `fire:stove`, `no_person_long` | `growing` | Warning |
| `W2` | `smoke` | — | Warning |
| `D1` | `fire:outside` | — | Danger |
| `D2` | `fire:stove`, `growing` | — | Danger |
| `K1` | `level:danger`, `smoke` | — | Critical |

**H1**: the highest level among firing rules is reported; reasons come from
winning rules (for Critical, also the Danger rule reasons).

### 5.3 `ReasoningResult`

Carries `level`, `alert_level` (None when no level rule fired), `event_types`,
`flags`, `reasons`, `rules_fired` (O1/O2, E1, matched event/flag/alert rule ids),
`level_rules`, accepted facts (`fire_detected`, `smoke_detected`, confidences,
zones, `zone_label`, `primary_zone`, `detection_type`), the full `facts` map and
`facts_supported`.

When a fire fact is accepted but no N/W/D rule can decide attendance (e.g. stove
zone set but person tracker unavailable), the engine reports **Normal** with an
explicit reason that attendance rules are inactive.

## 6. Alert / Telegram subsystem

### 6.1 Rule mapping

| Rule | Implementation |
|---|---|
| T1 | `AlertManager.process`: `alert_level is None` → event logged with `telegram_status="not_required"`, actions `T1 LogOnly`; no snapshot/photo. |
| T2 | For Warning/Danger/Critical: saves `data/snapshots/alert_<event_id>_<stamp>.jpg`, creates an `AlertJob` (photo + caption + inline keyboard), logs event, worker sends and marks `sent` with `message_id`. |
| T3 | Omitted (no siren). |
| T4 | For Critical, `_critical` state is kept. After the first send succeeds, a reminder (`REMINDER - CRITICAL …`) is sent every `critical_repeat_seconds` until a reply arrives or the Critical condition ends. |
| T5 | Per `primary_zone`, remembers last sent time and level. Same/lower level inside `cooldown_seconds` → event logged with `telegram_status="suppressed"` and `T5`; a higher level is sent immediately. Critical bypasses T5. |
| T6 | Failed `send_photo`/`send_message`/repeat keeps the job with `next_attempt = now + retry_seconds`, sets event status `retrying`, records `last_error`, and retries; a fatal API error does not crash the worker. |
| T7 | Worker polls `getUpdates(offset, timeout=0, allowed_updates=["callback_query"])`. `c:<event_id>:ok|fa` callbacks from the configured chat are stored via `record_event_reply` (`Confirm` / `False alarm`, timestamp), the inline keyboard is removed, the callback is answered, and any matching Critical repeat is cancelled. Callbacks from other chats are answered "Not authorised" and ignored. |
| T8 | `notify_camera_offline` is called once per offline episode after `CAMERA_OFFLINE_SECONDS`; logs a `Notice` event (`CameraOfflineNotice`, rule `R11`) and sends a text notice (no photo). `notify_camera_online` re-arms it; `_offline_active` and `_last_signature=None` also ensure the first decision after reconnect is logged fresh. |

### 6.2 Signatures and event log

`process()` builds a signature `(alert_level, event_types, rules_fired,
primary_zone)`. If it matches the previous signature, nothing is logged (e.g.
the same Normal/NoEvent window every 1.5 s). If any element changes, an event
row is logged; repeated alerts subject to T5 appear as `suppressed`. A new
trip/level/rule trace therefore has its own row and the dashboard shows the
latest decisions without logging every frame.

The caption format is:

```text
<LEVEL>  <YYYY-MM-DD HH:MM:SS>
Zone: <zone_label>
Reason: <reasons joined by '; '>
Rules: <rules_fired joined by ', '>
```

truncated to Telegram's 1024-character caption limit.

### 6.3 Threading and lifecycle

- `AlertManager` starts its daemon thread on `process()` / `notify_camera_offline()`
  if a configured client exists; `stop()` sets an event, wakes it and joins.
  `DetectionService.stop()` stops the alert manager after the camera worker ends.
- All state shared with the worker is guarded by `threading.RLock`. Network I/O
  happens outside the Python GIL/worker loop in the alert thread, so camera
  inference is never blocked by slow Telegram calls.
- `TelegramClient` uses `requests` with explicit timeouts. `sendPhoto` uses
  multipart form data; other methods use form-encoded POST. Errors are raised as
  `TelegramError` with the API description.
- Callback data is tiny (`c:<id>:ok` / `c:<id>:fa`), avoiding Telegram's 64-byte
  limit and needing no server-side token map.

## 7. Database schema

```sql
CREATE TABLE IF NOT EXISTS detections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,          -- local time, YYYY-MM-DD HH:MM:SS
    detection_type  TEXT    NOT NULL CHECK (detection_type IN ('fire', 'smoke')),
    confidence      REAL    NOT NULL,          -- 0.0 .. 1.0
    camera_source   TEXT    NOT NULL,          -- "Laptop Webcam" / "Mobile Phone Camera" / label
    status          TEXT    NOT NULL           -- level at the time of logging
);

CREATE TABLE IF NOT EXISTS events (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    level                TEXT    NOT NULL,     -- Normal | Warning | Danger | Critical | Notice
    event_type           TEXT    NOT NULL DEFAULT '',
    zone                 TEXT    NOT NULL DEFAULT '',
    detection_type       TEXT    NOT NULL DEFAULT '',  -- fire | smoke | fire+smoke
    confidence           REAL    NOT NULL DEFAULT 0.0,
    reasons              TEXT    NOT NULL DEFAULT '',
    rules_fired          TEXT    NOT NULL DEFAULT '',
    facts                TEXT    NOT NULL DEFAULT '{}',  -- JSON fact -> state
    actions              TEXT    NOT NULL DEFAULT '',    -- T-rule actions
    camera_source        TEXT    NOT NULL DEFAULT '',
    snapshot_path        TEXT    NOT NULL DEFAULT '',
    reply                TEXT    NOT NULL DEFAULT '',    -- Confirm | False alarm
    replied_at           TEXT    NOT NULL DEFAULT '',
    telegram_status      TEXT    NOT NULL DEFAULT '',    -- pending/sent/retrying/suppressed/disabled/not_required
    telegram_message_id  INTEGER
);
```

- Databases are created under `data/` (path configurable), using WAL mode and a
  short-lived connection per operation, so the worker, alert thread and
  Streamlit readers can safely share the file.
- Accepted detections in `detections` are throttled per class by
  `EVENT_LOG_COOLDOWN_SECONDS`; rejected raw model boxes never reach it.
- Snapshots live under `data/snapshots/` (configurable) and are referenced by
  `events.snapshot_path`.

## 8. Concurrency model

- **Capture/display thread** (`_run_capture`): daemon thread owning
  `CameraStream`. Reads every frame, annotates with the latest overlay, encodes
  JPEG, publishes display fields and handles reconnect/T8. `frame_interval > 0`
  paces local video files; live cameras/streams are naturally paced by `read()`.
- **AI/detection thread** (`_run_detector`): daemon thread using only the newest
  raw frame. Runs both detectors, the reasoning engine and alert evaluation.
  Never touches the camera. A slow model therefore reduces AI FPS, not live feed
  FPS.
- **Shared state:** one `threading.Condition` guards `StreamSnapshot`, the
  newest-frame slot (`_latest_frame`, `_frame_seq`) and `_reset_epoch`.
  `get_snapshot()` returns a copy (including copied detection lists).
  `ReasoningResult` is frozen and its `facts` dict is never mutated after
  creation. The capture thread only reads the overlay fields; the AI thread only
  writes them, both under the condition.
- **Reset safety:** `_clear_decision_state()` increments `_reset_epoch` and
  drops the frame slot. `_update_if_epoch()` and `_epoch_is()` make the AI
  thread discard stale in-flight results after a disconnect/reconnect; the
  engine is reset on epoch change.
- **Stopping:** `stop()` sets the stop event, wakes the condition, joins both
  threads up to the timeout, releases the camera in the capture thread's
  `finally`, stops the alert worker, and is idempotent. If the capture thread
  exits unexpectedly it sets the stop event so the AI thread terminates too.
- **Alert worker:** separate daemon thread owned by `AlertManager` (Telegram
  network calls never block capture or inference).
- **Streamlit:** one service per browser session; state lives in
  `st.session_state`. Independent fragments update live video (0.07 s),
  summary/status (0.5 s) and event/history tables (0.75 s) without reloading
  the page or losing sidebar values. Sidebar settings and zone inputs are
  disabled while running; Start/Stop create/stop the service.
- **Detectors:** created at Start, loaded once, then used only by the AI thread.
  `AlertManager` gets the same `DetectionDatabase` instance and its own
  `TelegramClient`. SQLite uses short-lived WAL connections so all threads and
  UI fragments can read/write safely.

## 9. Model choice and assumptions

- Official COCO YOLOv8 weights have no `fire`/`smoke` classes, so the fire/smoke
  model is the community checkpoint `rabahdev/fire-smoke-yolov8n`
  (`models/fire_smoke_yolov8n.pt`, classes `smoke` and `fire`); class mapping
  is flexible (`fire`/`flame` and `smoke` substrings).
- The person detector is official `yolov8n.pt` (COCO), filtered to class `0`
  (`person`); `--model person` downloads it.
- Inference runs on CPU by default at `IMAGE_SIZE=416` (fire/smoke) and
  `PERSON_IMAGE_SIZE=320` (person); no training code exists here. No accuracy
  claims are made; lower input sizes trade small-object detail for speed.
- In the verification workspace (real laptop webcam, both real models), the
  raw webcam delivered ~15.5 FPS, the display thread sustained 15.0 FPS, and AI
  inference ran at 7.3 FPS. On slower CPUs AI FPS is lower and rule decisions
  take longer, while the live feed remains decoupled.

## 10. Known limitations and natural extensions

- **CPU inference speed and latency:** boxes, facts and status update at AI
  inference FPS, not camera FPS; boxes are overlaid from the latest completed
  inference and can lag the video by one inference (~0.14 s in the verification
  run, more on slow CPUs). Frames between AI inferences are skipped for
  detection (never queued). This is the cost of keeping the live feed smooth
  without a GPU.
- **No sensors:** adding an ESP32/sensor endpoint later would populate the five
  sensor facts and activate `E2`, `W3`, `D3`, `D4`, `K2`, sensor flags and `T3`.
  The rule data model already reserves those tokens and rules.
- **Telegram live testing:** requires the user's own bot token/chat id; the
  code is covered by a local HTTP stub and an in-memory fake client.
- **Stove zone entry:** currently percent inputs (not drag-to-draw on the live
  frame). The zone is stored as normalized coordinates so a future canvas UI can
  replace the inputs without touching the reasoning engine.
- **Camera-only attendance:** N1/N2/W1/R6 need the person detector; if it is
  unavailable, person facts stay Unknown and attendance rules are inactive
  (the UI requires the person model when a zone is saved).
- **Replies do not adapt thresholds:** `T7` stores Confirm/False alarm for later
  tuning as described in the report; no automatic threshold learning exists.
- **Siren (`T3`) and Prolog cross-check** are not part of this build.
