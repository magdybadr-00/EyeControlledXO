# Eye-Controlled XO

A hands-free Tic-Tac-Toe game for Windows. Aim with your head (no calibration, most reliable) or with your eyes (after a short calibration), and blink to select. Personal gaze and pose data is saved locally and never bundled or reused for another player.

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
.\.venv\Scripts\python.exe voice.py --download
```

The last line downloads the offline speech model (about 40 MB) used for voice commands. Skip it to play without voice.

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

The welcome screen shows the live webcam view with detected eye outlines and iris centers. Center your face until the buttons become active, then choose head mode (H), eye mode (Space), or eye mode with your saved calibration (V). In head mode, face the orange target and hold still for two seconds; the game then starts. A Quit button is available in every calibration stage.

The welcome screen reports if the room is too dark, your face is too far away or too close, or your eyes/irises are not visible. Eye mode calibration runs through these stages:

1. Eye and iris readiness check, including a personalized open-eye baseline.
2. Neutral, forward-facing head-pose sample.
3. Nine gaze targets, one in the center of each XO cell. Look at each target using your eyes while keeping your head forward. Blink frames, head shifts, and statistical outliers are rejected; targets repeat until enough stable samples remain.
4. Keep your eyes on the center while slowly turning your head left and right.
5. Keep your eyes on the center while slowly tilting your head up and down.

The head-motion stages estimate per-user horizontal and vertical gaze drift. If movement is too small, the prompt repeats; after three attempts, calibration continues with the documented fallback. Gameplay uses adaptive smoothing that reduces stationary jitter and responds faster to deliberate eye movement. When calibration finishes, the game reports leave-one-target-out error and warns if the estimated error is large relative to a cell. Press Q, Escape, or click Quit to cancel; the game will not start if calibration is canceled or incomplete.

Eye mode can reuse a saved calibration after a 2-point check. Verification checks the center and opposite corner and records a small bias offset. If verification fails, the app automatically falls back to full recalibration. These player-specific files replace their previous local copies. Do not share those generated personal files with another player.

## Controls

- Point at a cell until its bar fills (0.55 seconds), then close your eyes until the bar turns green (at least 0.18 seconds) and reopen to place X. The blink must be shorter than 0.65 seconds.
- The computer plays O.
- After a win or draw, close your eyes for at least 1 second and reopen to restart.
- Before the game begins, choose Easy, Medium, or Hard by pointing and blinking. A pointer follows your head or gaze, the hovered card highlights, and its bar fills for the configured dwell time. Blink briefly while the bar is filled to select it. Easy mostly uses random moves, Medium takes wins/blocks, and Hard uses depth-aware minimax.
- At launch, after a pause, and every five minutes, a brief check re-centers the pointer. Press C to run it at any time.
- Optional wink selection is available in `gaze_config.py` by setting `WINK_MODE = True`; two-eye blinks remain the default.
- R restarts at any time, P pauses, and Q, Escape, or the on-screen Quit button quits.

## Voice commands

Speech is recognized offline with Vosk; nothing is sent over the internet. The game shows "Heard: ..." when it understands a command. Start with `--no-voice` to turn voice off.

| Screen | Say | Does |
|---|---|---|
| Start screen | "head" or "head mode" | Same as H |
| Start screen | "eyes" or "eye mode" | Same as Space |
| Level screen | "easy", "medium" or "hard" | Chooses that level |
| Game | "restart", "repeat", "play again" or "new game" | Same as R |
| Game | "pause" / "resume" or "continue" | Same as P |
| Level screen, game | "center" | Same as C |
| Everywhere above | "quit" or "exit" | Same as Q |

The first time, the computer may ask to allow microphone access for the terminal or editor you run the game from.

The application draws an on-screen cursor only. It does not move or click the system mouse.

## Files

- `main.py`: shows the start screen and then runs the game.
- `calibration.py`: start screen, camera checks, 9-point gaze calibration, and head-motion refinement.
- `gaze_core.py`, `gaze_model.py`, `camera.py`: face measurements, gaze model, and webcam access.
- `gaze_config.py`: settings, including head mode speed and blink timing.
- `voice.py`: offline voice commands, and `python voice.py --download` to fetch the speech model.
- `face_landmarker.task`: MediaPipe face-landmark model used by both programs.
- `requirements.txt`: tested Python dependencies.
- `user_calibration.npy`: generated locally after a successful eye calibration; excluded from source control.
- `user_pose_correction.json`: generated locally after head-motion refinement; excluded from source control.
