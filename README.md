# 🔥 Fire & Smoke Detection System — Camera Rules + Telegram Alerts

A camera-based fire and smoke detection system built from the KRR report *"Knowledge Based Fire Detection System Using Heat Sensors & Camera Monitoring."* This build implements the report's **camera-only detection rules** and its **Telegram notification rules**, with a live **Streamlit dashboard**, **OpenCV** camera capture, **pretrained YOLO models** (no training), and **SQLite** storage.

> ⚠️ **Safety notice:** This is an educational prototype. It is **not** certified fire-safety equipment and must not replace a working smoke detector, fire alarm, or emergency services.

---

## 📌 Scope of this build

**Implemented**

- Two camera sources: laptop webcam (built-in/USB) or phone IP camera stream (MJPEG/RTSP URL, e.g. Android **IP Webcam** over the same Wi-Fi).
- Pretrained **YOLOv8n fire/smoke** detector (`models/fire_smoke_yolov8n.pt`) running on the newest camera frame.
- **Smooth live feed:** capture/display and AI inference run in separate threads, so the video is shown and annotated at the camera's frame rate even when CPU inference is slower than the camera.
- Pretrained **YOLOv8n COCO person** detector (`models/yolov8n.pt`), restricted to the `person` class (class 0), used only to check stove-zone attendance.
- Camera-side rule engine with **three-valued facts** (`Supported`, `Negated`, `Unknown`), 3-of-5 voting, flicker and growth checks, stove-zone classification, attendance timer, and final alert level (highest rule wins).
- **Telegram alerts** for Warning/Danger/Critical: snapshot + level + timestamp + zone + reasons + rules, with **Confirm / False alarm** inline buttons; Critical repeats until a reply; cooldown suppression; failed-send retry; camera-offline notice once per outage.
- **Dashboard:** live annotated feed refreshed at camera rate, system status, fire/smoke status, peak confidence, total detections, current facts/rules/reasons, alert & rule event log with Telegram reply, detection history, stove-zone controls, Telegram status and test button.
- **SQLite** storage in `data/detection_history.db`: `detections` (accepted fire/smoke facts) and `events` (rule decisions, snapshots, Telegram status and replies).

**Not part of this build**

- **No physical sensors / ESP32 firmware / sensor HTTP endpoint.** Sensor facts (`sensor_flame`, `sensor_smoke_high`, `temp_high`, `temp_rising`, `sensor_offline`) are always **`Unknown`**, so rules that require sensors never fire: `E2`, `W3`, `D3`, `D4`, `K2`, `C4`, `C5`, `R1`–`R4`, `R8`–`R10`, `R12`.
- **No local siren (`T3`)** and no Prolog version.
- A camera that is offline cannot make the scene look safer: sensor-independent rules still run when frames arrive; while the camera is offline the status is shown as disconnected, the rule window resets, and a **Camera offline** notice (`R11` + `T8`) is sent once after the configured timeout.

---

## 🧠 Rules and statuses

The rule catalogue lives in `src/knowledge_base.py`; the evaluator is `src/reasoning.py`. Thresholds are provisional report defaults and are configurable in `.env`.

| Rule group | Active rules | What fires |
|---|---|---|
| Zones | `O1`, `O2` | `O1`: stove zone is expected-flame. `O2`: every other zone is unexpected-flame. If no stove zone is saved, every detected flame is classified `outside` (O2). |
| Evidence | `E1` | `E1`: a fire box appears in **≥ 3 of the last 5 sampled frames** in a zone **and** the fire box flickers (area/aspect changes by more than the flicker minimum) → accepted `Fire(zone)`. |
| Evidence (inactive) | `E2` | Still fire box accepted only when a sensor agrees — inactive because all sensor facts are `Unknown`. A persistent but perfectly still box is rejected as a possible lookalike (`R5`). |
| Classification | `C1`, `C2`, `C3`, `C6`, `C7` | `C1`: `StoveFlame`; `C2`: `UnexpectedFire` (fire outside stove zone); `C3`: `SmokeEvent` (smoke voted ≥ 3 of 5); `C6`: `NoEvent` (camera evaluated, no accepted fire, no accepted smoke — camera-only version); `C7`: `NotEstablished` before 3 sampled frames exist. |
| Flags | `R5`, `R6`, `R7`, `R11` | `R5`: possible lookalike (voted still box, no accepted fire); `R6`: unattended stove flame; `R7`: spreading fire (accepted fire grows by > 1.3× in the window); `R11`: camera offline for ≥ `CAMERA_OFFLINE_SECONDS` (default 10 s). |
| Alert levels | `N1`, `N2`, `W1`, `W2`, `D1`, `D2`, `K1`, `H1` | See table below; `H1`: highest fired level is reported. |
| Action / Telegram | `T1`, `T2`, `T4`, `T5`, `T6`, `T7`, `T8` | See Telegram section below. |
| Inactive (sensor/out of scope) | `E2`, `W3`, `D3`, `D4`, `K2`, `C4`, `C5`, `R1`–`R4`, `R8`–`R10`, `R12`, `T3` | Need a physical sensor unit or the omitted local siren. |

### Alert level rules (highest level wins, `H1`)

| Level | Rule(s) | Condition |
|---|---|---|
| **Normal** (log only, `T1`) | `C6` | Camera evaluated; no accepted fire and no accepted smoke. |
| **Normal** | `N1` | Accepted stove-zone fire + person near stove zone + fire not growing. |
| **Normal** | `N2` | Accepted stove-zone fire, person not near, but fewer than `NO_PERSON_SECONDS` (default 180 s) since a person was last near, and not growing. |
| **Warning** (`T2`) | `W1` | Accepted stove-zone fire + no person near for at least `NO_PERSON_SECONDS` + not growing. |
| **Warning** (`T2`) | `W2` | Accepted smoke (voted ≥ 3 of 5). |
| **Danger** (`T2`) | `D1` | Accepted fire **outside** the stove zone (or any accepted fire when no zone is saved). |
| **Danger** (`T2`) | `D2` | Accepted stove-zone fire + growing (latest fire box area > 1.3 × earliest area in the sampled window). |
| **Critical** (`T2`, `T4`) | `K1` | A Danger level rule fired **and** accepted smoke. |

Notes:

- `Normal` means either "no event" (`C6`) or an attended stove flame (`N1`/`N2`). Only **Warning / Danger / Critical** trigger Telegram (`T2`).
- Facts are recomputed from the latest 5 sampled frames every cycle (non-monotonic): if a person returns, `NoPersonLong` stops holding, `W1` stops firing, and `N1` takes over; if smoke disappears, `K1` stops firing and the level drops. A new rule that produces a higher level overrides a lower one.
- `Unknown` never satisfies a rule condition and is never treated as `Negated`.

---

## ✨ Dashboard preview

- **Status banner** with level colour and reason.
- **Metric cards:** System Status, Fire, Smoke, Peak Confidence, Total Detections.
- **Live feed** shows the latest annotated frame (bounding boxes, labels, confidence, stove-zone outline, FPS) through a self-refreshing player that pulls frames from a built-in `/frame` endpoint (bypassing Streamlit's media manager, which garbage-collected image URLs and made the video disappear). The display output is throttled to `DISPLAY_FPS` (default 8); boxes update at AI inference rate.
- **Current reading:** connection state, "why this status" reasons, rules fired at the reported level, three-valued facts table, raw boxes, stream info (live feed FPS, AI inference FPS, displayed/AI frame counts, decision samples, last update), Telegram worker state.
- **Alert & rule event log:** every logged decision window with level, event types, zone, detection, confidence, reasons, rules fired, user reply and Telegram status.
- **Detection history:** accepted fire/smoke facts with timestamp, type, confidence, status and camera source.
- **Sidebar:** camera source/URL, confidence threshold, rule sampling interval, stove-zone rectangle (percent inputs with Save/Clear), Start/Stop, Telegram status + "Send test message".

Settings and the stove zone are locked while the camera is running; stop the camera to change them.

### Smooth live feed on CPU

- **Capture/display** and **AI inference** are separate threads. Frames are read, annotated, JPEG-encoded and published (throttled to `DISPLAY_FPS`, default 8) while the fire/smoke + person models always work on the newest available frame. Slow inference therefore does not freeze or stutter the live video.
- The live video is rendered by a self-refreshing `<img>` fed from the built-in `/frame` endpoint (`src/live_server.py`). Streamlit's media manager garbage-collected image URLs while the browser was still fetching them, which made the video disappear and lag; the stable `/frame` URL avoids that race entirely.
- Model **input** sizes are `IMAGE_SIZE=416` (fire/smoke) and `PERSON_IMAGE_SIZE=320` (person) by default. These are resized model inputs only; they do not change the displayed video resolution. Raise them for finer detail or lower them for more AI FPS on slow CPUs.
- `SAMPLE_EVERY` counts **AI-processed frames** (not camera frames). With a 7 AI FPS laptop CPU and `SAMPLE_EVERY=5`, the rule engine receives a sample roughly every 0.7 s and completes its 5-sample voting window in about 3.5 s. Fire/smoke boxes and the live feed still update continuously.
- New optional sources: **Recorded video** (upload mp4/avi/mov/mkv) and **Picture capture** (one still every `PICTURE_INTERVAL` seconds, default 5 s; configurable via the sidebar "Capture interval (seconds)"). Sensor-only rules stay inactive (no physical sensors).

---

## 🗂️ Project structure

```text
fire-smoke-detection/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── models/
│   ├── fire_smoke_yolov8n.pt        # Pretrained fire/smoke weights (download; git-ignored)
│   └── yolov8n.pt                   # Pretrained COCO person weights (download; git-ignored)
├── src/
│   ├── __init__.py
│   ├── main.py                      # Launcher: python -m src.main
│   ├── config.py                    # Settings from environment / .env
│   ├── camera.py                    # Webcam + phone stream capture, reconnection
│   ├── detection.py                 # FireSmokeDetector + PersonDetector (inference only)
│   ├── knowledge_base.py            # Report rule catalogue, fact labels, inactive rules
│   ├── reasoning.py                 # Three-valued facts, voting/flicker/growth, level rules
│   ├── zone.py                      # Stove-zone rectangle geometry + JSON persistence
│   ├── status.py                    # SystemStatus enum, rank, colours, icons, descriptions
│   ├── alerts.py                    # Action rules T1/T2/T4-T8, snapshots, replies
│   ├── telegram_bot.py              # Telegram Bot API client (requests)
│   ├── database.py                  # SQLite detections + events
│   ├── stream.py                    # Two-thread capture/display + AI/reasoning service
│   └── utils.py                     # Annotation, JPEG encoding, FPS, timestamps
├── dashboard/
│   ├── __init__.py
│   └── app.py                       # Streamlit dashboard
├── scripts/
│   └── download_model.py            # Downloads both pretrained checkpoints
├── data/                            # Runtime data (git-ignored)
│   ├── detection_history.db
│   ├── stove_zone.json
│   └── snapshots/                   # Alert snapshots
├── tests/                           # pytest suite (83 tests)
└── docs/
    └── architecture.md              # Architecture, data flow and rule details
```

---

## 💻 Requirements

- **Windows 10/11** (macOS/Linux work with the same Python commands).
- **Python 3.10 or newer** (verified with Python 3.13.7).
- A laptop webcam or a phone camera on the same Wi-Fi network.
- Internet access for the first dependency install and model download; inference runs offline afterwards (Telegram alerts need internet access to `api.telegram.org`).

---

## 🚀 Quick start (Windows PowerShell)

```powershell
cd "C:\Users\Dell\Documents\Default Project\fire-smoke-detection"

# 1. Create and activate a virtual environment (or call .venv\Scripts\python.exe directly)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download BOTH pretrained checkpoints into models/
.\.venv\Scripts\python.exe scripts\download_model.py

# 3. (Optional) configure Telegram and other settings
Copy-Item .env.example .env
#    Edit .env and set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID

# 4. Start the dashboard
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Open **http://localhost:8501** if the browser does not open automatically.

Useful script options:

```powershell
.\.venv\Scripts\python.exe scripts\download_model.py --model fire-smoke   # only fire/smoke weights
.\.venv\Scripts\python.exe scripts\download_model.py --model person       # only COCO person weights
.\.venv\Scripts\python.exe scripts\download_model.py --force              # re-download both
```

### Model weights

| File | Source | Size | Classes used | Purpose |
|---|---|---|---|---|
| `models/fire_smoke_yolov8n.pt` | [`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n) (`best.pt`) | 6,229,802 bytes (≈5.9 MiB) | `fire`, `smoke` | Fire/smoke detection |
| `models/yolov8n.pt` | [Ultralytics assets v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) | 6,549,796 bytes (≈6.2 MiB) | COCO `person` (class 0) only | Stove-zone attendance |

- Both are **pretrained third-party checkpoints**; no training happens in this project.
- Both inherit the **AGPL-3.0** licence from Ultralytics.
- **No accuracy, precision, recall or false-alarm numbers are claimed here.** Accuracy depends on camera, lighting, distance and scene; validate on your own footage.

---

## 📨 Telegram setup

1. In Telegram, open **@BotFather**, send `/newbot`, follow the prompts, and copy the **bot token** (looks like `123456:ABC...`).
2. Open a chat with your new bot (or add it to a group) and send it any message (e.g. `/start`).
3. Open in a browser:
   `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates`
   and find your numeric `chat.id` in the response (`result[].message.chat.id`). For groups/channels the id is usually negative.
4. Copy `.env.example` to `.env` and set:
   ```dotenv
   TELEGRAM_BOT_TOKEN=123456:ABC...
   TELEGRAM_CHAT_ID=123456789
   ```
5. **Restart Streamlit completely** (`.env` is read at process start). The sidebar should show **● Configured**; press **Send test message** to confirm delivery.
6. Press **▶ Start camera**. When a Warning, Danger or Critical rule fires, a photo with the annotated frame and caption is sent with **Confirm** / **False alarm** buttons.

**Message contents (`T2`):** level (`WARNING` / `DANGER` / `CRITICAL`), local timestamp, zone, reason(s), fired rules, and the annotated snapshot. Critical reminders are prefixed `REMINDER - CRITICAL` and repeat until a button is pressed or the Critical condition ends.

### Telegram action rules

| Rule | Behaviour |
|---|---|
| `T1` | Normal / no alert level: log event only, no Telegram message. |
| `T2` | Warning / Danger / Critical: save annotated snapshot to `data/snapshots/`, send Telegram photo + caption + buttons, log event. |
| `T4` | Critical repeats every `CRITICAL_REPEAT_SECONDS` (default 30 s) until the user presses Confirm or False alarm, or the Critical condition ends. |
| `T5` | The same level for the same zone is suppressed within `TELEGRAM_COOLDOWN_SECONDS` (default 60 s) unless the level rises. A rise (e.g. Warning → Danger) is sent immediately. Critical is exempt and handled by `T4`. Suppressed events are still logged with status `suppressed`. |
| `T6` | A failed Telegram send is kept and retried every `TELEGRAM_RETRY_SECONDS` (default 10 s); the event shows `retrying` until it succeeds (`sent`). |
| `T7` | Pressing **Confirm** or **False alarm** stores the reply on the matching event (from the configured chat only), removes the buttons on that message and stops any Critical repeats. No threshold adapts automatically yet. |
| `T8` | Camera offline for `CAMERA_OFFLINE_SECONDS` (default 10 s): send one offline notice per outage, log a `Notice` event (`R11`). When frames return, the camera is marked online and a later outage can send a new notice. |
| `T3` | Local siren — **not implemented** in this build. |

If Telegram is **not configured** (`TELEGRAM_BOT_TOKEN` or `TELEGRAM_CHAT_ID` empty), the system still runs the rules, logs events and saves snapshots; alert events show Telegram status `disabled`. No network calls are made.

---

## 🎥 Using the dashboard

### Camera sources

- **Laptop Webcam:** choose `Laptop Webcam`, keep index `0` for the built-in camera; try `1` or `2` for USB/external cameras. Close other apps that may hold the webcam.
- **Mobile Phone Camera (same Wi-Fi):** choose `Mobile Phone Camera`, paste the full stream URL, then Start.
  - **Android:** install **IP Webcam** (free), open it, tap **Start server**, and use `http://<phone-ip>:8080/video` (for example `http://192.168.1.50:8080/video`).
  - **iPhone:** use any free IP-camera app that exposes an MJPEG or RTSP URL, start its server, and paste that URL.
  - Both devices must be on the same Wi-Fi (not a guest/isolated network); keep the phone screen on; allow the app through the firewall. If no scheme is given, `http://` is added automatically.
- Camera source, thresholds, sampling and zone can only be changed while the camera is stopped. The worker retries a lost camera every ~1.5–2 s and resets the rule window on reconnect.

### Stove zone

- The sidebar **Stove zone** uses four percentages of the frame: `X1`, `Y1`, `X2`, `Y2` (0–100). Press **💾 Save zone** to store `data/stove_zone.json`; **🗑️ Clear zone** removes it.
- A fire box belongs to the stove zone when its **centre** is inside the rectangle. A person is **near** when their box overlaps the rectangle or is within `PERSON_MARGIN_PX` (default 60 px) of it.
- **No saved zone:** every fire is treated as outside the stove zone (`O2` → `D1` Danger when accepted), and attendance rules (`N1`, `N2`, `W1`, `R6`) are inactive.
- **Saved zone with person model missing:** starting the camera is blocked with instructions to download `yolov8n.pt`, because attendance rules would otherwise be unsafe. With no zone, the camera can run without the person model; person facts remain `Unknown` and attendance rules do not fire.
- The zone is a manually entered rectangle (numeric percent inputs), not mouse drawing.

### Detection history and event log

- `data/detection_history.db` (SQLite, WAL mode) stores:
  - `detections`: one row per accepted fire/smoke fact, throttled per class by `EVENT_LOG_COOLDOWN_SECONDS` (default 5 s). Raw model boxes rejected by voting/flicker checks are not logged here.
  - `events`: one row whenever the decision state changes (level, event types, rules fired, zone), plus camera-offline notices. Columns include reasons, facts JSON, actions, snapshot path, Telegram status/message id, and the user's reply/timestamp.
- Quick database check:
  ```powershell
  .\.venv\Scripts\python.exe -c "from src.database import DetectionDatabase; db=DetectionDatabase('data/detection_history.db'); print(db.count_detections(), db.count_events()); print(db.get_history(limit=3)); print(db.get_events(limit=3))"
  ```

---

## ⚙️ Configuration (`.env`)

Copy `.env.example` to `.env`. All values are optional; defaults apply when missing. PowerShell environment variables take precedence over `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `DEFAULT_CAMERA_SOURCE` | `webcam` | `webcam` or `mobile` (initial radio selection) |
| `WEBCAM_INDEX` | `0` | Default laptop webcam index |
| `MOBILE_STREAM_URL` | *(empty)* | Prefilled phone stream URL |
| `MODEL_PATH` | `models/fire_smoke_yolov8n.pt` | Fire/smoke weights |
| `PERSON_MODEL_PATH` | `models/yolov8n.pt` | COCO person weights |
| `CONFIDENCE_THRESHOLD` | `0.35` | Fire/smoke detection confidence threshold |
| `PERSON_CONFIDENCE_THRESHOLD` | `0.40` | Person detection confidence threshold |
| `IOU_THRESHOLD` | `0.45` | NMS IoU threshold |
| `IMAGE_SIZE` | `416` | Fire/smoke model input size in px (lower = faster CPU, higher = finer detail; `640` for maximum detail) |
| `PERSON_IMAGE_SIZE` | `320` | Person model input size in px |
| `SAMPLE_EVERY` | `5` | Counts AI-processed frames: every Nth AI frame runs the person model, rule engine and alert evaluation |
| `VOTE_WINDOW` | `5` | Number of sampled frames kept for voting/flicker/growth |
| `VOTE_MIN_HITS` | `3` | Sampled frames (out of the window) needed to support fire/smoke |
| `GROW_RATIO` | `1.3` | Fire-box area ratio (latest vs earliest in window) counted as growing |
| `FLICKER_MIN` | `0.05` | Minimum relative area/aspect variation counted as flickering |
| `PERSON_MARGIN_PX` | `60.0` | Extra distance around the stove zone counted as person-near |
| `NO_PERSON_SECONDS` | `180.0` | Time without a person near the stove before `NoPersonLong` |
| `CAMERA_OFFLINE_SECONDS` | `10.0` | No frames for this long triggers the camera-offline notice |
| `STOVE_ZONE_PATH` | `data/stove_zone.json` | Saved stove-zone rectangle |
| `SNAPSHOT_DIR` | `data/snapshots` | Alert snapshot folder |
| `DATABASE_PATH` | `data/detection_history.db` | SQLite database |
| `EVENT_LOG_COOLDOWN_SECONDS` | `5.0` | Minimum seconds between logged detections of the same class |
| `HISTORY_LIMIT` | `100` | Default table row count and limit option |
| `JPEG_QUALITY` | `85` | Dashboard JPEG quality (1–100) |
| `TELEGRAM_BOT_TOKEN` | *(empty)* | BotFather bot token; empty disables Telegram |
| `TELEGRAM_CHAT_ID` | *(empty)* | Target chat id; empty disables Telegram |
| `TELEGRAM_API_BASE` | `https://api.telegram.org` | Bot API base URL (overridable for a local stub) |
| `TELEGRAM_COOLDOWN_SECONDS` | `60.0` | `T5` same-zone same-level suppression window |
| `CRITICAL_REPEAT_SECONDS` | `30.0` | `T4` Critical reminder interval |
| `TELEGRAM_RETRY_SECONDS` | `10.0` | `T6` retry delay after a failed send |
| `TELEGRAM_POLL_INTERVAL` | `1.0` | How often the worker polls for button replies |
| `TELEGRAM_TIMEOUT` | `10.0` | HTTP timeout for Telegram calls |

---

## 🧪 Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite (83 tests) runs **without a physical camera, network or real Telegram credentials**:

- `tests/test_status.py` — status order and presentation metadata.
- `tests/test_reasoning.py` — voting, `E1`/`R5` flicker acceptance/rejection, attended/unattended stove flame (`N1`/`N2`/`W1`/`R6`), growing flame (`D2`/`R7`), outside fire (`D1`), smoke (`W2`), `K1` Critical, zone-absent behavior, missing person tracker, sensor facts staying `Unknown`/sensor rules never firing, threshold validation.
- `tests/test_zone.py` — normalized rectangle geometry, margin, persistence, corrupt file handling.
- `tests/test_database.py` — detection history plus events, JSON facts, updates, replies and validation.
- `tests/test_config.py` — defaults, env overrides, path resolution, clamping invalid values.
- `tests/test_telegram_bot.py` — real `TelegramClient` HTTP calls against a **local HTTP stub**: multipart `sendPhoto`, `sendMessage`, `getUpdates`, callback answers, edit markup, error handling.
- `tests/test_alerts.py` — action rules with a fake client: `T1` log-only, `T2` snapshot + photo + buttons, disabled Telegram, `T5` cooldown/level-rise, `T6` retry, `T4`/`T7` Critical repeat + Confirm/False alarm reply + unauthorised chat rejection, `T8` offline notice once.
- `tests/test_stream.py` — full two-thread service with synthetic video and stub detectors: Danger pipeline logging + T2 end-to-end with fake Telegram, attended stove `N1`, unreachable camera state, `T8` offline notice once, and a slow 250 ms detector that still leaves the 30 fps live feed smooth.
- `tests/test_camera.py` — source parsing, URL validation, local HTTP MJPEG open/read, native-FPS pacing metadata for video files.
- `tests/test_detection.py` — class-name mapping, missing-weight errors, fake-model person filtering/clamping, and real-model load/inference smoke tests on a blank frame for both checkpoints (class metadata only, no accuracy claim).
- `tests/test_dashboard.py` — Streamlit AppTest rendering the idle dashboard, stored events/history, zone save, and the live-status branch (metrics, reasons, facts, locked controls) with a fake running service.
- `tests/test_utils.py` — annotation (including zone and person), JPEG encoding, timestamps, FPS helper.

### Verification actually performed in this workspace

Recorded on 2026-12-21 (Windows, Python 3.13.7, ultralytics 8.4.251, streamlit 1.68.0, opencv-python 5.1.0.95, requests 2.34.2, pytest 9.2.0):

- **Automated suite:** `83 passed` with pytest.
- **Real laptop webcam + both real models + rule engine (no Telegram configured, default `IMAGE_SIZE=416`, `PERSON_IMAGE_SIZE=320`):** the service connected and in 4.8 s displayed **60 frames at 15.0 live feed FPS** (the raw webcam itself measured 15.5 FPS), while CPU inference ran **7.3 AI FPS** (26 AI frames, 5 rule samples, 1 person box detected). Output stayed **Normal / C6** (no fire or smoke present), produced a 53 KB JPEG frame, and stopped cleanly. The live feed kept pace with the webcam while inference ran separately.
- **Dashboard server:** started headlessly; `/_stcore/health` returned `200 ok` and `/` returned HTTP 200.
- **Telegram:** verified only against a **local HTTP stub** (`test_telegram_bot.py`) and the in-memory fake client (`test_alerts.py`, `test_stream.py`). **Live delivery to a real Telegram bot/chat was not verified here** because no bot token/chat id was available. Provide your own in `.env` and use **Send test message**.
- **Phone camera:** the HTTP MJPEG capture path was verified against a local HTTP MJPEG test server; **no physical phone over Wi-Fi was available**, so a real phone stream was not verified here.
- **Physical sensors / ESP32:** not present by design; **no live sensor data or sensor rules were tested** (sensor facts are always `Unknown`).

These are functional and rule checks only — **not** an accuracy evaluation. Precision, recall and false-alarm rate must be measured on your own footage.

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `Pretrained model weights not found` / `Person model weights not found` | Run `.\.venv\Scripts\python.exe scripts\download_model.py` (downloads both). |
| `A stove zone is configured, but the person model weights are missing` | Run the download script, or clear the stove zone if you do not need attendance rules. |
| Webcam will not open | Close other camera apps; try index `1`/`2`; check Windows camera privacy settings. |
| Phone camera stays disconnected | Same Wi-Fi (no guest/client isolation), correct IP/port and `/video` path, phone screen on, app firewall permission, URL reachable in the laptop browser. |
| Telegram shows **Not configured** in sidebar | Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`, restart Streamlit. |
| Telegram test message fails | Check token/chat id; send `/start` to the bot first; for groups use the negative chat id; check internet/proxy. |
| No Telegram alert for an accepted attended stove flame | That is **Normal** (`N1`) → `T1` log only. Only Warning/Danger/Critical trigger Telegram. |
| Same alert not re-sent within 60 s | `T5` cooldown by same zone/level; a higher level (e.g. Danger → Critical) is sent immediately, and Critical repeats by `T4`. |
| Critical keeps repeating | Press **Confirm** or **False alarm** on the latest Critical message, or let the Critical condition clear. `T7` stores the reply and stops repeats for that event. |
| `Port 8501 is already in use` | `.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.port 8502` |
| Low FPS on CPU | Restart Streamlit after updating. The live feed is split from AI inference; if AI rules feel slow, set `IMAGE_SIZE=320`, `PERSON_IMAGE_SIZE=256`, `SAMPLE_EVERY=10` (and optionally `JPEG_QUALITY=70`) in `.env`. Delete any old `IMAGE_SIZE=640` line. Lower sizes may reduce small-flame/smoke sensitivity. |
| `ultralytics` / `torch` install fails | Confirm Python 3.10–3.13 and internet access; retry `pip install -r requirements.txt`. |

---

## 📚 Credits and licence

- **YOLOv8 / Ultralytics:** https://github.com/ultralytics/ultralytics (AGPL-3.0)
- **Fire/smoke weights:** [`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n) (AGPL-3.0), fine-tuned on D-Fire; **COCO person weights:** Ultralytics `yolov8n.pt` (AGPL-3.0)
- **D-Fire dataset (reference):** P. V. A. de Venâncio, A. C. Lisboa, A. V. Barbosa, *"An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices,"* Neural Computing and Applications, 2022.
- **OpenCV:** https://opencv.org · **Streamlit:** https://streamlit.io · **Telegram Bot API:** https://core.telegram.org/bots/api

This is a university course prototype (Knowledge Representation and Reasoning). Use it responsibly and test only with small, controlled flames where safe, with appropriate supervision and fire-safety equipment nearby.
