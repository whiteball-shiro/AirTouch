# AirTouch · Two-finger swipe recognition

[中文说明](README.zh-CN.md) · [AI-assisted development notes](CASE-STUDY.md) · [Regression tests](tests/test_state_machine.py)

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

**15 tests passed locally.** They cover pose geometry, short and long gaps, reversals, cooldown, focus reset and dry-run dispatch. Synthetic trajectories cannot establish webcam accuracy, user comfort or live latency.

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

## What is included

- [Hand tracking](src/hand_tracker.py) selects a target and flags uncertain identity.
- [Pose geometry](src/gesture.py) evaluates finger angles and palm scale.
- [Temporal recognition](src/state_machine.py) combines pose, movement, tracking continuity and release.
- [Replay](replay.py) runs without a model. [Synthetic hand builder](synthetic.py) generates 21 landmarks per observation.
- [Windows adapter](src/action.py) is retained for a dry-run test. The two examples do not invoke real desktop actions.

This is a frozen, independently runnable extract. The full personal installation also integrated with SAO Utils 2. The desktop service, launcher, theme, menu navigation and local settings are excluded. No affiliation with SAO Utils or MediaPipe is implied. No maintenance or cross-device accuracy guarantee is offered.
