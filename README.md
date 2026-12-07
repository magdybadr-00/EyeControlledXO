# Eye-Controlled XO

A hands-free Tic-Tac-Toe game for Windows. Each run guides the player through eye/iris readiness, neutral head pose, a 15-point gaze grid, eye-transition response, and head-motion refinement before starting the game. Personal gaze and pose data is saved locally and never bundled or reused for another player.

## Requirements

- Windows 10 or 11
- Python 3.11 verified and recommended
- A working webcam
- The included `face_landmarker.task` model

## Setup

Open PowerShell in this folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

The welcome screen shows the live webcam view with detected eye outlines and iris centers. Center your face until the start button becomes active, then click it or press Space. A Quit button is available in every calibration stage.

The welcome screen reports if the room is too dark, your face is too far away or too close, or your eyes/irises are not visible. Calibration runs through these stages:

1. Eye and iris readiness check, including a personalized open-eye baseline.
2. Neutral, forward-facing head-pose sample.
3. Fifteen gaze targets across the actual XO play area. Look at each target using your eyes while keeping your head forward. Blink frames, head shifts, and statistical outliers are rejected; targets repeat until enough stable samples remain.
4. Follow a target alternating between left and right points. The app records target-following response time separately from the stationary gaze fit.
5. Keep your eyes on the center while slowly turning your head left and right.
6. Keep your eyes on the center while slowly tilting your head up and down.

The head-motion stages estimate per-user horizontal and vertical gaze drift. If movement is too small, the prompt repeats; after three attempts, calibration continues with the documented fallback. Gameplay uses adaptive smoothing that reduces stationary jitter and responds faster to deliberate eye movement. When calibration finishes, the game reports leave-one-target-out error and warns if the estimated error is large relative to a cell. Press Q, Escape, or click Quit to cancel; the game will not start if calibration is canceled or incomplete.

Each launch presents a Full recalibration and, when a valid local profile exists, Reuse + 2-point verification choice. Verification checks the center and opposite corner and records a small bias offset. If verification fails, the app automatically falls back to full recalibration. These player-specific files replace their previous local copies. Do not share those generated personal files with another player.

## Replay and logging

Replay a recorded webcam video without using the system mouse:

```powershell
.\.venv\Scripts\python.exe replay.py --video recordings\sample.mp4 --csv recordings\frame-debug.csv --verbose
```

Use `--calibration` and `--pose` only with private, local copies of your own profiles. Recordings and CSV output are gitignored and never needed for source distribution.

## Controls

- Look at a cell until the dwell bar fills (0.55 seconds), then close your eyes until the blink bar turns green (at least 0.18 seconds) and reopen to place X. The blink must be shorter than 0.65 seconds.
- The computer plays O.
- After a win or draw, close your eyes for at least 1 second and reopen to restart.
- Before the game begins, choose Easy, Medium, or Hard by gaze dwell and blink. A blue pointer follows your gaze, the hovered card highlights, and its bar fills for the configured dwell time. Blink briefly while the bar is filled to select it. Easy mostly uses random moves, Medium takes wins/blocks, and Hard uses depth-aware minimax.
- After a pause/resume or every five minutes, a brief two-point drift recheck can update the local gaze bias.
- Optional wink selection is available in `gaze_config.py` by setting `WINK_MODE = True`; two-eye blinks remain the default.
- R restarts at any time, P pauses, and Q, Escape, or the on-screen Quit button quits.

The application draws an on-screen gaze cursor only. It does not move or click the system mouse.

## Files

- `main.py`: starts calibration and then the game.
- `calibration.py`: guides camera checks, 15-point gaze calibration, transition measurement, and head-motion refinement.
- `face_landmarker.task`: MediaPipe face-landmark model used by both programs.
- `requirements.txt`: tested Python dependencies.
- `user_calibration.npy`: generated locally after a successful eye calibration; excluded from source control.
- `user_pose_correction.json`: generated locally after head-motion refinement; excluded from source control.
