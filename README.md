# AirTouch · Touchless desktop control for Windows

[中文说明](README.zh-CN.md) · [Run the desktop app](WINDOWS.md) · [Development case study](CASE-STUDY.md) · [Windows tests](../../actions)

**Built primarily with AI coding agents.** I relied on AI, including OpenAI Codex, for most of the implementation, debugging and test code. I defined the interactions, tried them at my desk, identified failures and directed revisions. AI also helped prepare this public snapshot.

I wanted to open a desktop menu with two fingers. The harder question came later. If a webcam sees a pinch just as I reach for the mouse, which input should win?

## Explore the project

| Interaction | Implementation |
|---|---|
| Move a cursor, pinch to click, handle the second click | [Hand mapping](src/airtouch/mapper.py) · [Pinch logic](src/airtouch/pinch.py) · [Desktop dispatch](integrated/desktop.py) |
| Give physical input priority and show visual feedback | [Windows hooks](integrated/overrides/src/airtouch/mouse_action.py) · [Photon](integrated/overrides/src/photon.py) |
| Switch modes or navigate a supported foreground app | [Gesture routing](integrated/menu_nav.py) · [Three-finger recognition](route_c/three_swipe.py) · [Recovery](route_c/recovery_guard.py) |
| Try a gesture without launching a system action | [AirDemo](air_demo) · [Skeleton preview](preview.py) |
| Browse media and manage windows | [AirLive](air_live) · [AirBili](air_bili) · [AirControl & AirWindow](air_tools) |
| Investigate difficult cases | [Tracking loss](airtouch_loss_diag.py) · [Scroll experiment](scroll_preview.py) · [Pinch timing](compare_timing.py) |

**Attribution.** SAO Utils 2 supplies its menu hierarchy, theme and original navigation UI. AirTouch contributes gesture recognition, input arbitration and the [adapter](integrated/ModeLauncher.qml.in) that sends actions to that UI. The host and its assets are not distributed here.

**Snapshot status.** Frozen personal project. The Windows source build, C# companion apps and optional host adapter have different setup requirements. Read [Windows setup and limitations](WINDOWS.md) before enabling real input. The offline suite covers 321 Python tests plus 11 isolated Qt tests. No live recognition rate is claimed.

## One reproducible failure case

A downward swipe should open a menu once. If a camera loses one hand and picks up another lower in the frame, the apparent motion can look exactly like a swipe. **Should the menu still open?**

AirTouch is a Windows desktop experiment inspired by the menu gesture in Sword Art Online. This repository isolates the decision behind that gesture. Replay synthetic hand landmarks in seconds, or try a local skeleton-only webcam preview. No face footage or game assets are included.

![Synthetic swipe comparison. One continuous downward motion triggers once. An upward motion and a change of hand do not trigger.](trace.svg)

## Try it without a camera

Tested on Windows 11 x64 with Python 3.11. Run these commands in PowerShell from the repository root.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe replay.py
.\.venv\Scripts\python.exe -m pytest -q
~~~

The replay feeds twelve observations at 40 ms intervals into the same state machine. Times below are simulated input timestamps.

| Experiment | Change | Observed result |
|---|---|---|
| Downward | Move two extended fingers down | One event at 280 ms |
| Upward | Reverse the vertical displacement | Zero events |
| Hand swap | Keep the downward path and change track identity at 240 ms | Zero events |

**This focused suite has 15 tests.** They cover pose geometry, short and long gaps, reversals, cooldown, focus reset and dry-run dispatch. Synthetic trajectories cannot establish webcam accuracy, user comfort or live latency.

## Optional webcam preview

Install the extra dependencies and fetch the [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) model directly from Google. The preview processes frames locally, draws a skeleton on a blank canvas and displays the state and event count. It does not save frames or send keystrokes.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r camera.txt
New-Item -Force -ItemType Directory models | Out-Null
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -OutFile models/hand_landmarker.task
if ((Get-FileHash models/hand_landmarker.task).Hash -ne 'FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1') { throw 'Unexpected model hash' }
.\.venv\Scripts\python.exe preview.py --camera 0
~~~

Use an available camera index. Hold the index and middle fingers together, swipe down, then relax the hand before repeating. Press Q or Esc to quit. The preview loads config.json. Replay uses controlled defaults instead. Model loading and an empty frame were checked locally. The extracted preview has not been validated with a volunteer.


The preview processes frames locally. The media companions access third-party sites when run. The tests use synthetic observations and a mock menu host. Generated connection keys, browser profiles, personal recordings, proprietary themes, model weights and binaries are excluded.
