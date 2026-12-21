
import cv2
import mediapipe as mp
import numpy as np
import time
import subprocess
import sys
import json
import random
import argparse
import logging
from collections import deque
from pathlib import Path
from camera import LatestFrameCamera
from voice import VoiceCommands
from gaze_model import predict_model, select_gaze_model
from gaze_config import (
    BLINK_BASELINE_UPDATE_RATE,
    BLINK_CALIBRATION_SECONDS,
    BLINK_CLOSE_RATIO,
    BLINK_COOLDOWN,
    BLINK_PROGRESS_DURATION,
    BLINK_REOPEN_RATIO,
    CELL_EDGE_HYSTERESIS,
    DEFAULT_PITCH_COEFFICIENT,
    DEFAULT_YAW_COEFFICIENT,
    DWELL_TIME,
    HEAD_MODE_EXIT_CODE,
    HEAD_PITCH_PER_CELL,
    HEAD_YAW_PER_CELL,
    LOCK_RELEASE_TIME,
    EYE_OPEN_RATIO_MIN,
    GAZE_PREBLINK_BUFFER_SECONDS,
    LONG_BLINK_MIN_DURATION,
    MAX_BLINK_DURATION,
    MIN_BLINK_DURATION,
    USE_YAW_COMPENSATION,
    WINK_MODE,
)
from gaze_core import (
    AdaptiveGazeFilter,
    LEFT_EYE,
    LEFT_IRIS,
    RIGHT_EYE,
    RIGHT_IRIS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    angle_difference,
    get_board_geometry as core_get_board_geometry,
    get_cell_center as core_get_cell_center,
    get_dwell_candidate,
    get_hovered_cell as core_get_hovered_cell,
    calculate_eye_ratio as core_calculate_eye_ratio,
    get_gaze_measurements as core_get_gaze_measurements,
    get_head_pose as core_get_head_pose,
)
from ui_style import (
    ACCENT_AMBER,
    ACCENT_AMBER_ORANGE,
    ACCENT_AMBER_SOFT,
    ACCENT_CRIMSON,
    ACCENT_EMERALD,
    ACCENT_EMERALD_SOFT,
    ACCENT_PRIMARY,
    BG_CANVAS,
    BG_SUBTLE,
    BG_SURFACE,
    BORDER_HAIRLINE,
    BORDER_STRONG,
    DEFAULT_SCOREBOARD,
    EYE_CONTOUR_COLOR,
    FONT,
    IRIS_COLOR,
    STATUS_STRIP_HEIGHT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TOP_BAR_HEIGHT,
    clear_saved_calibration,
    draw_button,
    draw_controls_guide_modal,
    draw_radial_target,
    draw_rounded_rect,
    draw_settings_drawer,
    draw_soft_shadow,
    draw_top_bar,
    load_scoreboard,
    load_settings,
    play_chime,
    point_in_rect,
    save_scoreboard,
    save_settings,
)

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = str(PROJECT_DIR / "face_landmarker.task")
CALIBRATION_FILE = str(PROJECT_DIR / "user_calibration.npy")
CALIBRATION_SCRIPT = str(PROJECT_DIR / "calibration.py")
POSE_CORRECTION_FILE = str(PROJECT_DIR / "user_pose_correction.json")

WINDOW_NAME = "Eye-Controlled XO"
WIN_COMBINATIONS = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6)
]

GAME_QUIT_RECT = (SCREEN_WIDTH - 145, 22, 115, 48)

# How long "Heard: ..." stays on screen after a voice command.
VOICE_HINT_SECONDS = 1.5
VOICE_KEYS = {"restart": "r", "center": "c", "quit": "q"}


def voice_to_key(command, paused, key):
    """Return the key a voice command stands for, or the key that was pressed."""
    if command == ("resume" if paused else "pause"):
        return ord("p")
    if command in VOICE_KEYS:
        return ord(VOICE_KEYS[command])
    return key


def draw_voice_hint(screen, text, origin):
    cv2.putText(
        screen,
        text,
        origin,
        FONT,
        0.50,
        ACCENT_EMERALD,
        2,
        cv2.LINE_AA
    )


def draw_game_quit_button(screen):
    x, y, width, height = GAME_QUIT_RECT
    draw_button(screen, (x, y, width, height), "Quit", variant="secondary", scale=0.48)


def draw_corner_camera_preview(screen, frame, landmarks):
    if frame is None:
        return
    preview_w = min(280, max(200, int(SCREEN_WIDTH * 0.21)))
    preview_h = int(preview_w * 0.5625)
    px = SCREEN_WIDTH - preview_w - 24
    py = SCREEN_HEIGHT - preview_h - 24

    preview = cv2.resize(frame, (preview_w, preview_h))
    if landmarks:
        for eye_indices, iris_indices in (
            (LEFT_EYE, LEFT_IRIS),
            (RIGHT_EYE, RIGHT_IRIS),
        ):
            eye_points = np.array([
                (
                    int(landmarks[index].x * preview_w),
                    int(landmarks[index].y * preview_h),
                )
                for index in eye_indices
            ], dtype=np.int32)
            cv2.polylines(
                preview,
                [eye_points],
                True,
                EYE_CONTOUR_COLOR,
                2,
                cv2.LINE_AA,
            )
            iris_center = np.mean([
                [landmarks[index].x, landmarks[index].y]
                for index in iris_indices
            ], axis=0)
            center = (
                int(iris_center[0] * preview_w),
                int(iris_center[1] * preview_h),
            )
            cv2.circle(preview, center, 6, IRIS_COLOR, 2, cv2.LINE_AA)
            cv2.circle(preview, center, 2, IRIS_COLOR, -1, cv2.LINE_AA)

    draw_soft_shadow(screen, (px, py, preview_w, preview_h), radius=10, offset_y=4, alpha=0.08)
    screen[py:py + preview_h, px:px + preview_w] = preview
    draw_rounded_rect(screen, (px, py, preview_w, preview_h), 10, border_color=BORDER_HAIRLINE, thickness=2)


def _update_dwell_from_x(x, rect, settings):
    rx, _, rw, _ = rect
    ratio = float(np.clip((x - rx) / max(rw, 1), 0.0, 1.0))
    value = round((0.35 + ratio * (1.20 - 0.35)) / 0.05) * 0.05
    settings["dwell_time"] = float(np.clip(value, 0.35, 1.20))
    save_settings(settings)


def handle_game_click(event, x, y, flags, state):

    if event == cv2.EVENT_MOUSEMOVE and state.get("dragging_slider"):
        slider_rect = (state.get("settings_rects") or {}).get("dwell_slider")
        if slider_rect is not None:
            _update_dwell_from_x(x, slider_rect, state["settings"])
        return

    if event == cv2.EVENT_LBUTTONUP:
        state["dragging_slider"] = False
        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Settings drawer interactions
    if state.get("settings_open"):
        s_rects = state.get("settings_rects") or {}
        if point_in_rect(x, y, s_rects.get("close")):
            state["settings_open"] = False
            state["confirm_score"] = False
            state["confirm_cal"] = False
            return
        if point_in_rect(x, y, s_rects.get("dwell_slider")):
            state["dragging_slider"] = True
            _update_dwell_from_x(x, s_rects["dwell_slider"], state["settings"])
            return
        for key in ("wink_mode", "sound_enabled", "voice_enabled", "show_game_preview"):
            if point_in_rect(x, y, s_rects.get(key)):
                state["settings"][key] = not state["settings"][key]
                save_settings(state["settings"])
                if key == "voice_enabled":
                    state["voice_changed"] = True
                return
        if point_in_rect(x, y, s_rects.get("reset_score")):
            state["confirm_score"] = True
            return
        if point_in_rect(x, y, s_rects.get("reset_score_confirm")):
            state["reset_score"] = True
            state["confirm_score"] = False
            return
        if point_in_rect(x, y, s_rects.get("reset_score_cancel")):
            state["confirm_score"] = False
            return
        if point_in_rect(x, y, s_rects.get("clear_cal")) and state.get("saved_available"):
            state["confirm_cal"] = True
            return
        if point_in_rect(x, y, s_rects.get("clear_cal_confirm")):
            clear_saved_calibration()
            state["saved_available"] = False
            state["confirm_cal"] = False
            return
        if point_in_rect(x, y, s_rects.get("clear_cal_cancel")):
            state["confirm_cal"] = False
            return
        if x < SCREEN_WIDTH - min(400, SCREEN_WIDTH - 32):
            state["settings_open"] = False
            state["confirm_score"] = False
            state["confirm_cal"] = False
        return

    # Controls guide modal
    if state.get("guide_open"):
        g_rects = state.get("guide_rects") or {}
        if point_in_rect(x, y, g_rects.get("close")):
            state["guide_open"] = False
        return

    # Top bar buttons
    top_rects = state.get("top_rects") or {}
    if point_in_rect(x, y, top_rects.get("guide")):
        state["guide_open"] = True
        state["settings_open"] = False
        return
    if point_in_rect(x, y, top_rects.get("settings")):
        state["settings_open"] = True
        state["guide_open"] = False
        return
    if point_in_rect(x, y, top_rects.get("camera")):
        state["settings"]["show_game_preview"] = not state["settings"].get("show_game_preview", False)
        save_settings(state["settings"])
        return
    if point_in_rect(x, y, top_rects.get("right")):
        state["quit"] = True
        return

    # Pause modal actions
    if state.get("paused"):
        p_rects = state.get("pause_rects") or {}
        if point_in_rect(x, y, p_rects.get("resume")):
            state["action"] = "pause"
        elif point_in_rect(x, y, p_rects.get("quit")):
            state["quit"] = True
        return

    # Difficulty card click selection
    if state.get("difficulty_active"):
        chosen = get_difficulty_option((x, y))
        if chosen is not None:
            state["difficulty_click"] = chosen
        return

    # End-of-round banner button
    if point_in_rect(x, y, state.get("play_again_rect")):
        state["action"] = "restart"
        return

    # Game status strip buttons
    strip_rects = state.get("strip_rects") or {}
    for action_name in ("restart", "pause", "recenter"):
        if point_in_rect(x, y, strip_rects.get(action_name)):
            state["action"] = action_name
            return

    if not top_rects and point_in_rect(x, y, GAME_QUIT_RECT):
        state["quit"] = True


# ==========================================
# CALIBRATION
# ==========================================

def train_calibration():

    calibration = np.load(CALIBRATION_FILE)

    if calibration.ndim != 2 or calibration.shape[1] != 16 or calibration.shape[0] < 9:
        raise ValueError("Invalid gaze calibration file. Expected 16-column targets.")

    targets = calibration[:, 0:2]
    measurements = calibration[:, 2:4]
    _, _, _, cell_size = get_board_geometry()
    model, baseline_cell_error = select_gaze_model(
        measurements,
        targets,
        (SCREEN_WIDTH, SCREEN_HEIGHT),
        cell_size
    )

    print(f"\nGaze calibration loaded ({len(calibration)} targets).")
    print(f"Gaze model ridge: {model['alpha']:.3g}")
    print(
        f"Leave-one-target-out RMSE: "
        f"X={model['loo_rmse_px'][0]:.0f}px, "
        f"Y={model['loo_rmse_px'][1]:.0f}px "
        f"({model['loo_cell_error'] * 100:.1f}% of a cell)"
    )
    print(f"Unregularized CV error: {baseline_cell_error * 100:.1f}% of a cell")
    if model["loo_cell_error"] > 0.45:
        print(
            "Accuracy warning: estimated error is large relative to a cell. "
            "Check lighting, face framing, and target fixation before playing."
        )

    return model


def load_pose_correction():

    try:
        with open(POSE_CORRECTION_FILE, "r", encoding="utf-8") as correction_file:
            settings = json.load(correction_file)

        pose_settings = {
            "yaw_coefficient": float(settings["yaw_coefficient"]),
            "pitch_coefficient": float(settings["pitch_coefficient"]),
            "neutral_yaw": float(settings["neutral_yaw"]),
            "neutral_pitch": float(settings["neutral_pitch"]),
            "eye_open_baseline": np.asarray(settings["eye_open_baseline"], dtype=float),
            "eye_close_threshold": np.asarray(settings["eye_close_threshold"], dtype=float),
            "eye_reopen_threshold": np.asarray(settings["eye_reopen_threshold"], dtype=float),
            "gaze_bias_px": settings.get("gaze_bias_px", [0.0, 0.0])
        }

        if (
            not np.isfinite(pose_settings["yaw_coefficient"])
            or not np.isfinite(pose_settings["pitch_coefficient"])
            or not np.isfinite(pose_settings["neutral_yaw"])
            or not np.isfinite(pose_settings["neutral_pitch"])
            or abs(pose_settings["yaw_coefficient"]) > 80
            or abs(pose_settings["pitch_coefficient"]) > 80
            or pose_settings["eye_open_baseline"].shape != (2,)
            or pose_settings["eye_close_threshold"].shape != (2,)
            or pose_settings["eye_reopen_threshold"].shape != (2,)
            or np.any(pose_settings["eye_open_baseline"] <= EYE_OPEN_RATIO_MIN)
            or np.any(pose_settings["eye_close_threshold"] >= pose_settings["eye_reopen_threshold"])
            or np.any(pose_settings["eye_reopen_threshold"] >= pose_settings["eye_open_baseline"])
        ):
            raise ValueError("Pose/blink calibration values are outside valid limits.")

        return pose_settings

    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        print(f"Using default head correction: {error}")
        return {
            "yaw_coefficient": DEFAULT_YAW_COEFFICIENT,
            "pitch_coefficient": DEFAULT_PITCH_COEFFICIENT,
            "neutral_yaw": 0.0,
            "neutral_pitch": 0.0,
            "eye_open_baseline": None,
            "eye_close_threshold": None,
            "eye_reopen_threshold": None
        }


# ==========================================
# EYE MEASUREMENTS
# ==========================================

def get_gaze_measurements(landmarks, frame_width, frame_height):
    return core_get_gaze_measurements(landmarks, frame_width, frame_height)


# ==========================================
# BLINK DETECTION
# ==========================================

def calculate_eye_ratio(landmarks, eye_indices):
    return core_calculate_eye_ratio(landmarks, eye_indices)


class BlinkDetector:

    def __init__(self, blink_profile=None):
        self.start_time = time.monotonic()
        self.open_samples = []
        self.eye_baseline = None
        self.close_thresholds = None
        self.reopen_thresholds = None
        self.closed_start = None
        self.closed_eye = None
        self.last_blink_time = 0

        if blink_profile is not None and blink_profile.get("eye_open_baseline") is not None:
            self.eye_baseline = np.asarray(blink_profile["eye_open_baseline"], dtype=float)
            self.close_thresholds = np.asarray(blink_profile["eye_close_threshold"], dtype=float)
            self.reopen_thresholds = np.asarray(blink_profile["eye_reopen_threshold"], dtype=float)
            if (
                self.eye_baseline.shape != (2,)
                or self.close_thresholds.shape != (2,)
                or self.reopen_thresholds.shape != (2,)
                or not np.all(np.isfinite(self.eye_baseline))
                or np.any(self.eye_baseline <= EYE_OPEN_RATIO_MIN)
            ):
                self.eye_baseline = None
                self.close_thresholds = None
                self.reopen_thresholds = None
        if self.eye_baseline is not None:
            print(
                "Using calibrated blink baselines: "
                f"L={self.eye_baseline[0]:.3f}, "
                f"R={self.eye_baseline[1]:.3f}"
            )

    @property
    def baseline(self):
        if self.eye_baseline is None:
            return None
        return float(np.mean(self.eye_baseline))

    def update(self, landmarks, wink_mode=None):
        use_wink = WINK_MODE if wink_mode is None else wink_mode

        now = time.monotonic()
        left_ratio = calculate_eye_ratio(landmarks, LEFT_EYE)
        right_ratio = calculate_eye_ratio(landmarks, RIGHT_EYE)
        if left_ratio is None or right_ratio is None:
            return False, False, False, None
        ratios = np.asarray([left_ratio, right_ratio], dtype=float)
        ratio = float(np.mean(ratios))

        if self.eye_baseline is None:

            if now - self.start_time < BLINK_CALIBRATION_SECONDS:

                if np.all(ratios > EYE_OPEN_RATIO_MIN):
                    self.open_samples.append(ratios.copy())

                return False, False, False, ratio

            if len(self.open_samples) < 10:

                self.start_time = now
                self.open_samples.clear()

                return False, False, False, ratio

            self.eye_baseline = np.median(self.open_samples, axis=0)
            self.close_thresholds = self.eye_baseline * BLINK_CLOSE_RATIO
            self.reopen_thresholds = self.eye_baseline * BLINK_REOPEN_RATIO

            print(
                f"Blink detection ready. "
                f"Baseline L={self.eye_baseline[0]:.3f}, "
                f"R={self.eye_baseline[1]:.3f}"
            )

        if self.closed_start is not None:
            reopened = (
                np.all(ratios >= self.reopen_thresholds)
                if self.closed_eye is None
                else ratios[self.closed_eye] >= self.reopen_thresholds[self.closed_eye]
            )
            if reopened:
                duration = now - self.closed_start
                self.closed_start = None
                was_wink = self.closed_eye is not None
                self.closed_eye = None

                if now - self.last_blink_time < BLINK_COOLDOWN:
                    return False, False, False, ratio

                if duration >= LONG_BLINK_MIN_DURATION and not was_wink:
                    self.last_blink_time = now
                    return False, True, False, ratio

                if MIN_BLINK_DURATION <= duration <= MAX_BLINK_DURATION:
                    self.last_blink_time = now
                    return True, False, False, ratio

                return False, False, False, ratio

            return False, False, True, ratio

        below_threshold = ratios < self.close_thresholds
        if np.all(below_threshold):
            if self.closed_start is None:
                self.closed_start = now
                self.closed_eye = None
            return False, False, True, ratio

        if use_wink and np.any(below_threshold):
            if self.closed_start is None:
                self.closed_start = now
                self.closed_eye = int(np.argmin(ratios))
            return False, False, True, ratio

        if np.all(ratios >= self.reopen_thresholds):
            self.eye_baseline += BLINK_BASELINE_UPDATE_RATE * (
                ratios - self.eye_baseline
            )
            self.close_thresholds = self.eye_baseline * BLINK_CLOSE_RATIO
            self.reopen_thresholds = self.eye_baseline * BLINK_REOPEN_RATIO

        return False, False, False, ratio


# ==========================================
# HEAD POSE
# ==========================================

def get_head_pose(landmarks, frame_width, frame_height):
    return core_get_head_pose(landmarks, frame_width, frame_height)


# ==========================================
# GAZE MAPPING
# ==========================================

DRIFT_SETTLE_SECONDS = 1.2
DRIFT_RECORD_SECONDS = 0.8


def assess_drift(errors, cell_size):
    """Return the offset to add to the gaze and whether both targets agree on it."""
    errors = np.asarray(errors, dtype=float)
    correction = np.mean(errors, axis=0)
    spread = float(np.max(np.linalg.norm(errors - correction, axis=1)))
    return correction, spread <= cell_size * 0.5


def draw_drift_target(screen, target, head_mode, progress=0.0):
    x, y = int(target[0]), int(target[1])
    overlay = np.full_like(screen, BG_CANVAS)
    cv2.addWeighted(overlay, 0.86, screen, 0.14, 0, screen)

    title = (
        "Center your head"
        if head_mode
        else "Quick gaze check"
    )
    subtitle = (
        "Face the amber target and hold still with both eyes open."
        if head_mode
        else "Look steadily at the amber target while holding your head still."
    )
    (tw, _), _ = cv2.getTextSize(title, FONT, 0.72, 2)
    cv2.putText(
        screen,
        title,
        ((SCREEN_WIDTH - tw) // 2, TOP_BAR_HEIGHT + 44),
        FONT,
        0.72,
        TEXT_PRIMARY,
        2,
        cv2.LINE_AA,
    )
    (sw, _), _ = cv2.getTextSize(subtitle, FONT, 0.48, 1)
    cv2.putText(
        screen,
        subtitle,
        ((SCREEN_WIDTH - sw) // 2, TOP_BAR_HEIGHT + 74),
        FONT,
        0.48,
        TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )
    draw_radial_target(screen, x, y, progress=progress, warn=False)


def map_head(pose, neutral_yaw, neutral_pitch):
    """Point with the head: one cell per HEAD_*_PER_CELL degrees from neutral."""
    center_x, center_y = get_cell_center(4)
    _, _, cell_width, cell_height = get_board_geometry()
    # The frame is mirrored, so positive yaw is the player's left; positive pitch is down.
    x = center_x - float(angle_difference(pose[0], neutral_yaw)) / HEAD_YAW_PER_CELL * cell_width
    y = center_y + float(angle_difference(pose[1], neutral_pitch)) / HEAD_PITCH_PER_CELL * cell_height
    return np.array([
        np.clip(x, 0, SCREEN_WIDTH - 1),
        np.clip(y, 0, SCREEN_HEIGHT - 1)
    ], dtype=float)


def map_gaze(measurements, model):

    prediction = predict_model(model, measurements)

    pixel_x = prediction[0] * SCREEN_WIDTH
    pixel_y = prediction[1] * SCREEN_HEIGHT

    return np.array([
        np.clip(pixel_x, 0, SCREEN_WIDTH - 1),
        np.clip(pixel_y, 0, SCREEN_HEIGHT - 1)
    ], dtype=float)


# ==========================================
# XO GAME
# ==========================================

def check_winner(board):

    for a, b, c in WIN_COMBINATIONS:

        if board[a] != "" and board[a] == board[b] == board[c]:
            return board[a], (a, b, c)

    if "" not in board:
        return "DRAW", None

    return None, None


def minimax(board, computer_turn, depth=0, alpha=-float("inf"), beta=float("inf")):

    winner, _ = check_winner(board)

    if winner == "O":
        return 10 - depth

    if winner == "X":
        return depth - 10

    if winner == "DRAW":
        return 0

    if computer_turn:

        best = -float("inf")

        for i in range(9):

            if board[i] == "":
                board[i] = "O"
                score = minimax(board, False, depth + 1, alpha, beta)
                board[i] = ""
                best = max(best, score)
                alpha = max(alpha, best)
                if beta <= alpha:
                    break

        return best

    best = float("inf")

    for i in range(9):

        if board[i] == "":
            board[i] = "X"
            score = minimax(board, True, depth + 1, alpha, beta)
            board[i] = ""
            best = min(best, score)
            beta = min(beta, best)
            if beta <= alpha:
                break

    return best


def find_immediate_move(board, player):

    for index, cell in enumerate(board):
        if cell == "":
            board[index] = player
            winner, _ = check_winner(board)
            board[index] = ""
            if winner == player:
                return index
    return None


def computer_move(board, difficulty="hard", rng=None):

    rng = rng or random.Random()
    available = [index for index, cell in enumerate(board) if cell == ""]
    if not available:
        return None

    winning_move = find_immediate_move(board, "O")
    blocking_move = find_immediate_move(board, "X")

    if winning_move is not None:
        move = winning_move

    elif difficulty == "medium" and blocking_move is not None:
        move = blocking_move

    elif difficulty == "easy" and blocking_move is not None and rng.random() < 0.45:
        move = blocking_move

    elif difficulty == "hard":
        best_score = -float("inf")
        move = None

        for index in available:
            board[index] = "O"
            score = minimax(board, False, 1)
            board[index] = ""

            if score > best_score:
                best_score = score
                move = index

    else:
        move = rng.choice(available)

    board[move] = "O"
    return move



def reset_game():

    return [""] * 9, None, None


def play_move(board, index, difficulty="hard", rng=None):

    if board[index] != "":
        return None, None

    board[index] = "X"

    winner, line = check_winner(board)

    if winner is not None:
        return winner, line

    computer_move(board, difficulty, rng)

    return check_winner(board)


# ==========================================
# BOARD GEOMETRY
# ==========================================

def get_board_geometry():
    return core_get_board_geometry()


def get_hovered_cell(position):
    return core_get_hovered_cell(position)


def get_cell_center(index):
    return core_get_cell_center(index)


# ==========================================
# DRAW GAME
# ==========================================

def draw_game(
    board,
    winner,
    winning_line,
    selected_cell,
    dwell_progress,
    blink_progress,
    paused,
    face_detected,
    tracking_ready,
    blink_closed,
    position,
    voice_hint=None,
    scoreboard=None,
    head_mode=True,
    difficulty=None,
    ui_state=None,
    frame=None,
    landmarks=None,
):

    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        BG_CANVAS,
        dtype=np.uint8
    )

    settings = (ui_state or {}).get("settings", {})
    camera_on = bool(settings.get("show_game_preview", False))
    top_rects = draw_top_bar(
        screen,
        show_camera_toggle=True,
        camera_on=camera_on,
        guide_open=bool((ui_state or {}).get("guide_open")),
        settings_open=bool((ui_state or {}).get("settings_open")),
        right_mode="quit",
    )
    if ui_state is not None:
        ui_state["top_rects"] = top_rects
        ui_state["play_again_rect"] = None
        ui_state["pause_rects"] = {}

    x1, y1, cell_width, cell_height = get_board_geometry()
    board_w = cell_width * 3
    board_h = cell_height * 3
    symbol_size = min(cell_width, cell_height) // 4
    stroke_thick = max(9, min(14, symbol_size // 5))
    active_cell = selected_cell if selected_cell is not None else get_hovered_cell(position)

    # Status strip (between top bar and board)
    if paused:
        message = "Paused"
    elif winner == "X":
        message = "You win!"
    elif winner == "O":
        message = "Computer wins"
    elif winner == "DRAW":
        message = "Draw"
    else:
        message = "Your turn (X)"

    if not face_detected:
        status = "Face not detected — input paused"
        status_color = ACCENT_CRIMSON
    elif not tracking_ready:
        status = "Keep eyes open and face forward while tracking initializes"
        status_color = TEXT_SECONDARY
    elif winner is not None:
        status = "Hold a 1s blink, press R, or click Play again"
        status_color = ACCENT_EMERALD if winner == "X" else TEXT_SECONDARY
    elif blink_closed:
        status = "Hold blink until the bar turns green, then open your eyes"
        status_color = ACCENT_AMBER_ORANGE
    elif selected_cell is not None:
        status = f"Square {selected_cell + 1} locked — blink to play"
        status_color = ACCENT_AMBER
    else:
        status = "Point at a square until its bar fills, then blink to play"
        status_color = TEXT_SECONDARY

    cv2.putText(screen, message, (28, TOP_BAR_HEIGHT + 30), FONT, 0.72, TEXT_PRIMARY, 2, cv2.LINE_AA)
    if voice_hint is not None:
        draw_voice_hint(screen, voice_hint, (28, TOP_BAR_HEIGHT + 54))
    else:
        cv2.putText(screen, status, (28, TOP_BAR_HEIGHT + 54), FONT, 0.43, status_color, 1, cv2.LINE_AA)

    # Unboxed session scoreboard in center of status strip
    sb = scoreboard or DEFAULT_SCOREBOARD
    mode_label = "Head" if head_mode else "Eye"
    diff_label = (difficulty or "hard").capitalize()
    sb_text = f"X {sb.get('wins', 0)}   ·   Draws {sb.get('draws', 0)}   ·   O {sb.get('losses', 0)}   |   {mode_label} / {diff_label}"
    (sb_w, _), _ = cv2.getTextSize(sb_text, FONT, 0.44, 1)
    cv2.putText(
        screen,
        sb_text,
        (max(360, (SCREEN_WIDTH - sb_w) // 2 + 24), TOP_BAR_HEIGHT + 39),
        FONT,
        0.44,
        TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )

    # Right side compact action buttons
    btn_y = TOP_BAR_HEIGHT + 18
    btn_h = 34
    recenter_rect = (SCREEN_WIDTH - 28 - 96, btn_y, 96, btn_h)
    pause_rect = (recenter_rect[0] - 8 - 80, btn_y, 80, btn_h)
    restart_rect = (pause_rect[0] - 8 - 84, btn_y, 84, btn_h)
    draw_button(screen, restart_rect, "Restart", scale=0.43)
    draw_button(screen, pause_rect, "Resume" if paused else "Pause", active=paused, scale=0.43)
    draw_button(screen, recenter_rect, "Re-center", scale=0.43)
    if ui_state is not None:
        ui_state["strip_rects"] = {
            "restart": restart_rect,
            "pause": pause_rect,
            "recenter": recenter_rect,
        }

    # Soft-shadow rounded board surface
    board_rect = (x1, y1, board_w, board_h)
    draw_soft_shadow(screen, board_rect, radius=18, offset_y=8, alpha=0.07)
    draw_rounded_rect(screen, board_rect, 18, fill_color=BG_SURFACE, border_color=BORDER_HAIRLINE, thickness=1)

    # Draw cell highlights & marks
    for i in range(9):
        row = i // 3
        col = i % 3
        left = x1 + col * cell_width
        top = y1 + row * cell_height
        right = left + cell_width
        bottom = top + cell_height
        center_x = left + cell_width // 2
        center_y = top + cell_height // 2

        if i == selected_cell and not paused and winner is None:
            draw_rounded_rect(
                screen,
                (left + 8, top + 8, cell_width - 16, cell_height - 16),
                12,
                fill_color=ACCENT_AMBER_SOFT,
                border_color=(128, 211, 251),
                thickness=2,
            )

        if winning_line is not None and i in winning_line:
            draw_rounded_rect(
                screen,
                (left + 8, top + 8, cell_width - 16, cell_height - 16),
                12,
                fill_color=ACCENT_EMERALD_SOFT,
                border_color=(183, 239, 167),
                thickness=2,
            )

        if board[i] == "X":
            for direction in (-1, 1):
                cv2.line(
                    screen,
                    (center_x - symbol_size, center_y - direction * symbol_size),
                    (center_x + symbol_size, center_y + direction * symbol_size),
                    ACCENT_PRIMARY,
                    stroke_thick,
                    cv2.LINE_AA,
                )

        elif board[i] == "O":
            cv2.circle(
                screen,
                (center_x, center_y),
                symbol_size,
                ACCENT_EMERALD,
                stroke_thick,
                cv2.LINE_AA,
            )

        # In-cell progress bar so the player never has to look away
        if i == active_cell and board[i] == "" and not paused and winner is None:
            closing = blink_progress > 0
            progress = blink_progress if closing else dwell_progress
            bar_color = ACCENT_AMBER
            if closing:
                bar_color = ACCENT_EMERALD if blink_progress >= 1.0 else ACCENT_AMBER_ORANGE
            pad_x = max(28, cell_width // 6)
            bar_y = bottom - 26
            bar_h = 8
            bar_w = cell_width - 2 * pad_x
            draw_rounded_rect(
                screen,
                (left + pad_x, bar_y, bar_w, bar_h),
                4,
                fill_color=BG_SUBTLE,
            )
            if progress > 0.01:
                fill_w = max(8, int(bar_w * min(progress, 1.0)))
                draw_rounded_rect(
                    screen,
                    (left + pad_x, bar_y, fill_w, bar_h),
                    4,
                    fill_color=bar_color,
                )

    # Hairline grid dividers inside rounded board
    for i in (1, 2):
        gx = x1 + i * cell_width
        cv2.line(screen, (gx, y1 + 14), (gx, y1 + board_h - 14), BORDER_STRONG, 2, cv2.LINE_AA)
        gy = y1 + i * cell_height
        cv2.line(screen, (x1 + 14, gy), (x1 + board_w - 14, gy), BORDER_STRONG, 2, cv2.LINE_AA)

    # Crisp gaze cursor ring
    if selected_cell is not None and not paused and winner is None:
        cx, cy = get_cell_center(selected_cell)
        cv2.circle(screen, (cx, cy), 22, ACCENT_AMBER, 3, cv2.LINE_AA)
        cv2.circle(screen, (cx, cy), 6, ACCENT_AMBER, -1, cv2.LINE_AA)
    elif position is not None and not paused:
        px = int(np.clip(position[0], 0, SCREEN_WIDTH - 1))
        py = int(np.clip(position[1], 0, SCREEN_HEIGHT - 1))
        cv2.circle(screen, (px, py), 16, BG_SURFACE, 4, cv2.LINE_AA)
        cv2.circle(screen, (px, py), 16, ACCENT_AMBER, 3, cv2.LINE_AA)
        cv2.circle(screen, (px, py), 4, ACCENT_AMBER, -1, cv2.LINE_AA)

    # Optional corner camera preview during gameplay
    if camera_on:
        draw_corner_camera_preview(screen, frame, landmarks)

    # Non-obscuring end-of-round banner right above the top row of marks
    if winner is not None and not paused:
        bw = min(540, board_w - 16)
        bh = 48
        bx = x1 + (board_w - bw) // 2
        by = max(TOP_BAR_HEIGHT + 12, y1 - 12)
        draw_soft_shadow(screen, (bx, by, bw, bh), radius=12, offset_y=5, alpha=0.10)
        banner_border = (183, 239, 167) if winner == "X" else BORDER_HAIRLINE
        draw_rounded_rect(screen, (bx, by, bw, bh), 12, fill_color=BG_SURFACE, border_color=banner_border, thickness=2)
        title_txt = "You win!" if winner == "X" else ("Computer wins" if winner == "O" else "It's a draw")
        title_col = ACCENT_EMERALD if winner == "X" else TEXT_PRIMARY
        cv2.putText(screen, title_txt, (bx + 20, by + 31), FONT, 0.58, title_col, 2, cv2.LINE_AA)
        cv2.putText(screen, "1s blink or R", (bx + 185, by + 30), FONT, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        pa_rect = (bx + bw - 132, by + 7, 120, 34)
        draw_button(screen, pa_rect, "Play again", variant="primary", scale=0.44)
        if ui_state is not None:
            ui_state["play_again_rect"] = pa_rect

    # Clean pause modal card
    if paused:
        dim = np.full_like(screen, TEXT_PRIMARY)
        cv2.addWeighted(dim, 0.24, screen, 0.76, 0, screen)
        mw, mh = 360, 196
        mx = (SCREEN_WIDTH - mw) // 2
        my = (SCREEN_HEIGHT - mh) // 2
        draw_soft_shadow(screen, (mx, my, mw, mh), radius=16, offset_y=8, alpha=0.14)
        draw_rounded_rect(screen, (mx, my, mw, mh), 16, fill_color=BG_SURFACE, border_color=BORDER_HAIRLINE, thickness=1)
        cv2.putText(screen, "Game paused", (mx + 28, my + 48), FONT, 0.70, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(screen, "Press P to resume or return to start.", (mx + 28, my + 80), FONT, 0.44, TEXT_SECONDARY, 1, cv2.LINE_AA)
        res_rect = (mx + 28, my + 122, 148, 44)
        quit_rect = (mx + 188, my + 122, 144, 44)
        draw_button(screen, res_rect, "Resume", variant="primary", scale=0.49)
        draw_button(screen, quit_rect, "Quit", scale=0.49)
        if ui_state is not None:
            ui_state["pause_rects"] = {"resume": res_rect, "quit": quit_rect}

    # Settings drawer or Controls guide overlay
    if ui_state is not None:
        if ui_state.get("settings_open"):
            ui_state["settings_rects"] = draw_settings_drawer(
                screen,
                settings,
                bool(ui_state.get("saved_available")),
                confirm_score=bool(ui_state.get("confirm_score")),
                confirm_cal=bool(ui_state.get("confirm_cal")),
            )
        elif ui_state.get("guide_open"):
            ui_state["guide_rects"] = draw_controls_guide_modal(screen)

    return screen


DIFFICULTY_OPTIONS = ("easy", "medium", "hard")
DIFFICULTY_DESCRIPTIONS = (
    "Mostly random",
    "Takes wins and blocks",
    "Unbeatable minimax"
)


def get_difficulty_rects():
    total_width = min(980, SCREEN_WIDTH - 96)
    gap = 24
    button_width = (total_width - 2 * gap) // 3
    button_height = 176
    left = (SCREEN_WIDTH - total_width) // 2
    top = SCREEN_HEIGHT // 2 - button_height // 2 + 18
    return [
        (left + index * (button_width + gap), top, button_width, button_height)
        for index in range(3)
    ]


def get_difficulty_option(position):
    if position is None:
        return None
    for index, (x, y, width, height) in enumerate(get_difficulty_rects()):
        if x <= position[0] < x + width and y <= position[1] < y + height:
            return index
    return None


def draw_difficulty_screen(
    candidate,
    progress,
    position=None,
    ui_state=None,
    voice_hint=None,
    frame=None,
    landmarks=None,
):
    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        BG_CANVAS,
        dtype=np.uint8
    )

    settings = (ui_state or {}).get("settings", {})
    camera_on = bool(settings.get("show_game_preview", False))
    top_rects = draw_top_bar(
        screen,
        show_camera_toggle=True,
        camera_on=camera_on,
        guide_open=bool((ui_state or {}).get("guide_open")),
        settings_open=bool((ui_state or {}).get("settings_open")),
        right_mode="quit",
    )
    if ui_state is not None:
        ui_state["top_rects"] = top_rects

    heading = "Choose computer level"
    (hw, _), _ = cv2.getTextSize(heading, FONT, 0.96, 2)
    cv2.putText(
        screen,
        heading,
        ((SCREEN_WIDTH - hw) // 2, SCREEN_HEIGHT // 2 - 156),
        FONT,
        0.96,
        TEXT_PRIMARY,
        2,
        cv2.LINE_AA,
    )
    sub = 'Point at a card until its bar fills, then blink — or click or say "easy", "medium", or "hard".'
    (sw, _), _ = cv2.getTextSize(sub, FONT, 0.48, 1)
    cv2.putText(
        screen,
        sub,
        ((SCREEN_WIDTH - sw) // 2, SCREEN_HEIGHT // 2 - 118),
        FONT,
        0.48,
        TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )

    for index, rect in enumerate(get_difficulty_rects()):
        x, y, width, height = rect
        active = index == candidate
        fill = ACCENT_AMBER_SOFT if active else BG_SURFACE
        border = (128, 211, 251) if active else BORDER_HAIRLINE
        draw_soft_shadow(screen, rect, radius=14, offset_y=6, alpha=0.06)
        draw_rounded_rect(screen, rect, 14, fill_color=fill, border_color=border, thickness=2 if active else 1)

        label = DIFFICULTY_OPTIONS[index].capitalize()
        cv2.putText(screen, label, (x + 28, y + 60), FONT, 0.80, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(screen, DIFFICULTY_DESCRIPTIONS[index], (x + 28, y + 98), FONT, 0.46, TEXT_SECONDARY, 1, cv2.LINE_AA)

        bar_x = x + 28
        bar_y = y + height - 34
        bar_w = width - 56
        draw_rounded_rect(screen, (bar_x, bar_y, bar_w, 8), 4, fill_color=BG_SUBTLE)
        if active and progress > 0.01:
            fill_w = max(8, int(bar_w * np.clip(progress, 0.0, 1.0)))
            fill_col = ACCENT_EMERALD if progress >= 1.0 else ACCENT_AMBER
            draw_rounded_rect(screen, (bar_x, bar_y, fill_w, 8), 4, fill_color=fill_col)

    if voice_hint is not None:
        (vw, _), _ = cv2.getTextSize(voice_hint, FONT, 0.50, 2)
        draw_voice_hint(screen, voice_hint, ((SCREEN_WIDTH - vw) // 2, SCREEN_HEIGHT // 2 + 150))

    if position is not None:
        px = int(np.clip(position[0], 0, SCREEN_WIDTH - 1))
        py = int(np.clip(position[1], 0, SCREEN_HEIGHT - 1))
        cv2.circle(screen, (px, py), 16, BG_SURFACE, 4, cv2.LINE_AA)
        cv2.circle(screen, (px, py), 16, ACCENT_AMBER, 3, cv2.LINE_AA)
        cv2.circle(screen, (px, py), 4, ACCENT_AMBER, -1, cv2.LINE_AA)

    if camera_on:
        draw_corner_camera_preview(screen, frame, landmarks)

    if ui_state is not None:
        if ui_state.get("settings_open"):
            ui_state["settings_rects"] = draw_settings_drawer(
                screen,
                settings,
                bool(ui_state.get("saved_available")),
                confirm_score=bool(ui_state.get("confirm_score")),
                confirm_cal=bool(ui_state.get("confirm_cal")),
            )
        elif ui_state.get("guide_open"):
            ui_state["guide_rects"] = draw_controls_guide_modal(screen)

    return screen


# ==========================================
# MAIN
# ==========================================

def main(seed=None, verbose=False, voice_enabled=True):

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S"
    )
    logger = logging.getLogger("eye_controlled_xo")
    logger.info("Starting personal gaze calibration...")

    try:
        calibration_command = [sys.executable, CALIBRATION_SCRIPT]
        if verbose:
            calibration_command.append("--verbose")
        if not voice_enabled:
            calibration_command.append("--no-voice")
        calibration_result = subprocess.run(
            calibration_command,
            cwd=PROJECT_DIR,
            check=False
        )

    except OSError as error:
        print(f"ERROR: Could not start calibration: {error}")
        return

    head_mode = calibration_result.returncode == HEAD_MODE_EXIT_CODE
    if calibration_result.returncode != 0 and not head_mode:
        print("Calibration did not complete. The game will not start.")
        return

    gaze_bias = np.zeros(2)
    if head_mode:
        # The launch check below records the neutral pose; blinks self-calibrate.
        pose_settings = {"neutral_yaw": 0.0, "neutral_pitch": 0.0}
        gaze_model = None
    else:
        try:
            pose_settings = load_pose_correction()
            saved_bias = np.asarray(pose_settings.get("gaze_bias_px", [0.0, 0.0]), dtype=float)
            if saved_bias.shape == (2,) and np.all(np.isfinite(saved_bias)):
                gaze_bias = saved_bias
            gaze_model = train_calibration()
            yaw_coefficient = pose_settings["yaw_coefficient"]
            pitch_coefficient = pose_settings["pitch_coefficient"]

        except (FileNotFoundError, ValueError, OSError) as error:
            print(f"ERROR: {error}")
            return

    cap = LatestFrameCamera(0, 1280, 720)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    gaze_filter = AdaptiveGazeFilter()
    gaze_buffer = deque()

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=MODEL_FILE
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    settings = load_settings()
    if not voice_enabled:
        settings["voice_enabled"] = False
    scoreboard = load_scoreboard()

    game_ui_state = {
        "quit": False,
        "action": None,
        "settings": settings,
        "settings_open": False,
        "guide_open": False,
        "confirm_score": False,
        "confirm_cal": False,
        "dragging_slider": False,
        "voice_changed": False,
        "reset_score": False,
        "saved_available": Path(CALIBRATION_FILE).exists() and Path(POSE_CORRECTION_FILE).exists(),
        "paused": False,
        "difficulty_active": True,
        "difficulty_click": None,
    }
    cv2.setMouseCallback(
        WINDOW_NAME,
        handle_game_click,
        game_ui_state
    )

    print("\nEYE-CONTROLLED XO")
    print("-----------------")
    print("Player X: You")
    print("Player O: Computer")
    print("Control: " + ("head" if head_mode else "eyes"))
    print("Point at a cell, hold briefly, then blink.")
    print("Mouse movement: DISABLED")
    print("Mouse clicking: DISABLED")
    print("R: Restart | P: Pause | C: Re-center | Q/Escape or click Quit: Quit")

    blink_detector = BlinkDetector(pose_settings)
    ai_rng = random.Random(seed)

    board, winner, winning_line = reset_game()

    paused = False

    neutral_yaw = pose_settings["neutral_yaw"]
    neutral_pitch = pose_settings["neutral_pitch"]
    start_time = time.monotonic()
    # Re-center at launch: the player has moved since the dots were recorded.
    drift_recheck_due = True
    drift_recheck_active = False
    drift_recheck_phase = 0
    drift_recheck_start = None
    drift_recheck_errors = []
    drift_recheck_samples = []
    drift_recheck_targets = [
        (get_cell_center(4)[0], get_cell_center(4)[1]),
        (get_cell_center(8)[0], get_cell_center(8)[1])
    ]
    if head_mode:
        drift_recheck_targets = drift_recheck_targets[:1]
    last_drift_recheck = time.monotonic()

    last_position = None
    frozen_position = None

    selected_cell = None
    candidate_cell = None
    candidate_start = None
    lock_left_at = None
    difficulty = None
    difficulty_candidate = None
    difficulty_candidate_start = None

    last_timestamp_ms = 0

    voice = VoiceCommands(enabled=bool(settings.get("voice_enabled", True)))
    voice_hint = None
    voice_heard_at = 0.0

    try:

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                if time.monotonic() - last_drift_recheck >= 300:
                    drift_recheck_due = True
                    last_drift_recheck = time.monotonic()

                if game_ui_state.get("voice_changed"):
                    game_ui_state["voice_changed"] = False
                    voice.close()
                    voice = VoiceCommands(enabled=bool(settings.get("voice_enabled", True)))

                if game_ui_state.get("reset_score"):
                    game_ui_state["reset_score"] = False
                    scoreboard = dict(DEFAULT_SCOREBOARD)
                    save_scoreboard(scoreboard)

                overlay_open = bool(game_ui_state.get("settings_open") or game_ui_state.get("guide_open"))
                live_dwell_time = float(np.clip(settings.get("dwell_time", DWELL_TIME), 0.35, 1.20))
                sound_enabled = bool(settings.get("sound_enabled", True))
                game_ui_state["paused"] = paused
                game_ui_state["difficulty_active"] = difficulty is None and not overlay_open

                voice_command = voice.poll()
                if voice_command is not None:
                    voice_heard_at = time.monotonic()
                    voice_hint = f"Heard: {voice_command}"
                elif voice_hint is not None and time.monotonic() - voice_heard_at > VOICE_HINT_SECONDS:
                    voice_hint = None

                ret, frame = cap.read()

                if not ret:
                    print("Camera frame unavailable.")
                    break

                frame = cv2.flip(frame, 1)

                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int((time.monotonic() - start_time) * 1000)
                )

                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_detected = False
                blink_event = False
                long_blink_event = False
                blink_closed = False
                blink_ready = blink_detector.baseline is not None
                tracking_ready = False
                selected_cell_before_frame = selected_cell
                blink_was_closed = blink_detector.closed_start is not None

                landmarks = None
                if result.face_landmarks:

                    landmarks = result.face_landmarks[0]

                    blink_event, long_blink_event, blink_closed, _ = (
                        blink_detector.update(landmarks, wink_mode=bool(settings.get("wink_mode", False)))
                    )
                    blink_started = (
                        not blink_was_closed
                        and blink_detector.closed_start is not None
                    )

                    blink_ready = blink_detector.baseline is not None

                    pose = get_head_pose(landmarks, width, height)

                    # Never update gaze while eyes are closed or overlay is open.
                    if not blink_closed and not paused and not overlay_open:

                        measurements = get_gaze_measurements(
                            landmarks, width, height
                        )

                        if measurements is not None and pose is not None:

                            face_detected = True

                            yaw, pitch, roll = pose

                            if head_mode:
                                corrected_position = map_head(pose, neutral_yaw, neutral_pitch)
                            else:
                                corrected_position = map_gaze(measurements, gaze_model)
                                if USE_YAW_COMPENSATION:
                                    corrected_position[0] -= (
                                        yaw_coefficient *
                                        angle_difference(yaw, neutral_yaw)
                                    )
                                corrected_position[1] -= (
                                    pitch_coefficient *
                                    angle_difference(pitch, neutral_pitch)
                                )

                            corrected_position += gaze_bias
                            last_position = gaze_filter.update(
                                corrected_position,
                                time.monotonic()
                            )
                            gaze_buffer.append((time.monotonic(), last_position.copy()))
                            while (
                                gaze_buffer
                                and time.monotonic() - gaze_buffer[0][0]
                                > GAZE_PREBLINK_BUFFER_SECONDS
                            ):
                                gaze_buffer.popleft()

                            if not drift_recheck_active and drift_recheck_due:
                                drift_recheck_active = True
                                drift_recheck_phase = 0
                                drift_recheck_start = time.monotonic()
                                drift_recheck_errors = []
                                drift_recheck_samples = []
                                drift_recheck_due = False

                            if drift_recheck_active:
                                elapsed_recheck = time.monotonic() - drift_recheck_start
                                target = np.asarray(drift_recheck_targets[drift_recheck_phase])
                                if elapsed_recheck >= DRIFT_SETTLE_SECONDS:
                                    drift_recheck_samples.append(
                                        pose[:2] if head_mode else target - last_position
                                    )
                                if (
                                    elapsed_recheck >= DRIFT_SETTLE_SECONDS + DRIFT_RECORD_SECONDS
                                    and len(drift_recheck_samples) >= 10
                                ):
                                    drift_recheck_errors.append(
                                        np.median(np.asarray(drift_recheck_samples), axis=0)
                                    )
                                    drift_recheck_samples = []
                                    drift_recheck_phase += 1
                                    drift_recheck_start = time.monotonic()
                                    if drift_recheck_phase == len(drift_recheck_targets):
                                        drift_recheck_active = False
                                        drift_recheck_phase = 0
                                        if head_mode:
                                            neutral_yaw, neutral_pitch = drift_recheck_errors[0]
                                            gaze_filter.reset()
                                            print(
                                                f"Head centered at yaw {neutral_yaw:.1f}, "
                                                f"pitch {neutral_pitch:.1f}"
                                            )
                                        else:
                                            correction, consistent = assess_drift(
                                                drift_recheck_errors,
                                                get_board_geometry()[3]
                                            )
                                            if consistent:
                                                gaze_bias = gaze_bias + correction
                                                gaze_filter.reset()
                                            print(
                                                f"Drift check {'applied' if consistent else 'ignored'}: "
                                                f"center error ({drift_recheck_errors[0][0]:.0f}, "
                                                f"{drift_recheck_errors[0][1]:.0f}) px, "
                                                f"corner error ({drift_recheck_errors[1][0]:.0f}, "
                                                f"{drift_recheck_errors[1][1]:.0f}) px"
                                            )

                    elif blink_closed:
                        face_detected = True

                    if drift_recheck_active:
                        # Looking at the check target must not play a move.
                        candidate_cell = None
                        candidate_start = None
                        selected_cell = None

                    tracking_ready = (
                        blink_ready
                        and (
                            not USE_YAW_COMPENSATION
                            or neutral_yaw is not None
                        )
                    )

                    # Update the selected cell only while eyes are open.
                    if (
                        blink_started
                        and not paused
                        and not overlay_open
                        and winner is None
                        and selected_cell is None
                        and candidate_cell is not None
                        and candidate_start is not None
                        and time.monotonic() - candidate_start >= live_dwell_time
                    ):

                        preblink_positions = [
                            position
                            for sample_time, position in gaze_buffer
                            if sample_time <= time.monotonic() - 0.05
                        ]
                        preblink_cells = [
                            get_hovered_cell(position)
                            for position in preblink_positions
                        ]
                        stable_cells = [
                            cell for cell in preblink_cells
                            if cell == candidate_cell
                        ]
                        if len(stable_cells) >= 3 and board[candidate_cell] == "":
                            selected_cell = candidate_cell
                            if preblink_positions:
                                frozen_position = np.median(
                                    np.asarray(preblink_positions),
                                    axis=0
                                )

                    # Update the selected cell only while eyes are open.
                    if (
                        face_detected
                        and tracking_ready
                        and not blink_closed
                        and not paused
                        and not overlay_open
                        and difficulty is not None
                        and winner is None
                    ):

                        current_cell = get_dwell_candidate(
                            last_position,
                            candidate_cell,
                            CELL_EDGE_HYSTERESIS
                        )

                        now = time.monotonic()

                        if selected_cell is not None:
                            # Leaving the cell briefly (e.g. as a blink starts) keeps the lock.
                            if current_cell == selected_cell:
                                lock_left_at = None
                            elif lock_left_at is None:
                                lock_left_at = now
                            elif now - lock_left_at >= LOCK_RELEASE_TIME:
                                selected_cell = None
                                candidate_cell = None
                                candidate_start = None
                                lock_left_at = None

                        elif current_cell is None or board[current_cell] != "":

                            candidate_cell = None
                            candidate_start = None
                            selected_cell = None

                        elif current_cell != candidate_cell:

                            candidate_cell = current_cell
                            candidate_start = now
                            selected_cell = None

                        elif candidate_start is not None:

                            if now - candidate_start >= live_dwell_time:
                                if selected_cell != candidate_cell:
                                    selected_cell = candidate_cell
                                    play_chime("lock", sound_enabled)
                                    print(
                                        f"Dwell locked cell "
                                        f"{selected_cell + 1}; "
                                        f"gaze=({last_position[0]:.0f}, "
                                        f"{last_position[1]:.0f})"
                                    )

                    if blink_closed or selected_cell is None:
                        lock_left_at = None

                    # Blink confirms the previously selected cell.
                    if (
                        blink_event
                        and tracking_ready
                        and face_detected
                        and not paused
                        and not overlay_open
                        and difficulty is not None
                        and winner is None
                        and selected_cell_before_frame is not None
                        and board[selected_cell_before_frame] == ""
                    ):

                        winner, winning_line = play_move(
                            board,
                            selected_cell_before_frame,
                            difficulty,
                            ai_rng
                        )

                        print(
                            f"Selected cell: "
                            f"{selected_cell_before_frame + 1}"
                        )

                        if winner == "X":
                            scoreboard["wins"] = scoreboard.get("wins", 0) + 1
                            save_scoreboard(scoreboard)
                            play_chime("win", sound_enabled)
                            print("You win!")

                        elif winner == "O":
                            scoreboard["losses"] = scoreboard.get("losses", 0) + 1
                            save_scoreboard(scoreboard)
                            play_chime("lose", sound_enabled)
                            print("Computer wins!")

                        elif winner == "DRAW":
                            scoreboard["draws"] = scoreboard.get("draws", 0) + 1
                            save_scoreboard(scoreboard)
                            play_chime("draw", sound_enabled)
                            print("Draw!")

                        else:
                            play_chime("move", sound_enabled)

                        selected_cell = None
                        candidate_cell = None
                        candidate_start = None
                        gaze_filter.reset()
                        gaze_buffer.clear()

                    if (
                        long_blink_event
                        and tracking_ready
                        and face_detected
                        and not paused
                        and not overlay_open
                        and winner is not None
                    ):

                        board, winner, winning_line = reset_game()
                        selected_cell = None
                        candidate_cell = None
                        candidate_start = None
                        gaze_filter.reset()
                        gaze_buffer.clear()

                        print("Game restarted with a long blink.")

                else:

                    # Tracking lost: freeze input and discard selection.
                    face_detected = False

                    gaze_filter.reset()
                    gaze_buffer.clear()
                    last_position = None
                    frozen_position = None

                    selected_cell = None
                    candidate_cell = None
                    candidate_start = None
                    gaze_buffer.clear()

                    blink_detector.closed_start = None

                if difficulty is None:
                    if game_ui_state.get("difficulty_click") is not None:
                        clicked_idx = game_ui_state["difficulty_click"]
                        game_ui_state["difficulty_click"] = None
                        difficulty = DIFFICULTY_OPTIONS[clicked_idx]
                        play_chime("lock", sound_enabled)
                        print(f"Computer level: {difficulty} (click)")
                        continue

                    if (
                        face_detected
                        and tracking_ready
                        and not blink_closed
                        and not drift_recheck_active
                        and not overlay_open
                    ):
                        hovered_difficulty = get_difficulty_option(last_position)
                        now = time.monotonic()
                        if hovered_difficulty != difficulty_candidate:
                            difficulty_candidate = hovered_difficulty
                            difficulty_candidate_start = (
                                now if hovered_difficulty is not None else None
                            )

                        if (
                            blink_event
                            and difficulty_candidate is not None
                            and difficulty_candidate_start is not None
                            and now - difficulty_candidate_start >= live_dwell_time
                        ):
                            difficulty = DIFFICULTY_OPTIONS[difficulty_candidate]
                            play_chime("lock", sound_enabled)
                            print(f"Computer level: {difficulty}")

                    difficulty_progress = 0.0
                    if (
                        difficulty_candidate is not None
                        and difficulty_candidate_start is not None
                    ):
                        difficulty_progress = min(
                            1.0,
                            (time.monotonic() - difficulty_candidate_start) / live_dwell_time
                        )

                    screen = draw_difficulty_screen(
                        difficulty_candidate,
                        difficulty_progress,
                        last_position if not overlay_open else None,
                        ui_state=game_ui_state,
                        voice_hint=voice_hint,
                        frame=frame,
                        landmarks=landmarks,
                    )
                    if drift_recheck_active and not overlay_open:
                        drift_progress = min(
                            1.0,
                            max(0.0, (time.monotonic() - drift_recheck_start) / (DRIFT_SETTLE_SECONDS + DRIFT_RECORD_SECONDS)),
                        )
                        draw_drift_target(
                            screen,
                            drift_recheck_targets[drift_recheck_phase],
                            head_mode,
                            progress=drift_progress,
                        )
                    cv2.imshow(WINDOW_NAME, screen)
                    raw_key = cv2.waitKey(1) & 0xFF
                    if raw_key == 27 and overlay_open:
                        game_ui_state["settings_open"] = False
                        game_ui_state["guide_open"] = False
                        game_ui_state["confirm_score"] = False
                        game_ui_state["confirm_cal"] = False
                        continue
                    key = voice_to_key(voice_command, paused, raw_key)
                    if key in (ord("q"), ord("Q"), 27) or game_ui_state["quit"]:
                        break
                    if key in (ord("c"), ord("C")):
                        drift_recheck_due = True
                    if not overlay_open and voice_command in DIFFICULTY_OPTIONS:
                        difficulty = voice_command
                        play_chime("lock", sound_enabled)
                        print(f"Computer level: {difficulty} (voice)")
                    continue

                if blink_closed and frozen_position is None:
                    frozen_position = last_position.copy() if last_position is not None else None

                if not blink_closed:
                    frozen_position = None

                display_position = (
                    frozen_position if blink_closed else last_position
                )

                dwell_progress = 0.0

                if (
                    candidate_cell is not None
                    and candidate_start is not None
                    and winner is None
                ):

                    dwell_progress = min(
                        1.0,
                        (time.monotonic() - candidate_start) / live_dwell_time
                    )

                blink_progress = 0.0
                if blink_detector.closed_start is not None:
                    blink_target = (
                        LONG_BLINK_MIN_DURATION
                        if winner is not None
                        else BLINK_PROGRESS_DURATION
                    )
                    blink_progress = min(
                        1.0,
                        (time.monotonic() - blink_detector.closed_start) / blink_target
                    )

                screen = draw_game(
                    board,
                    winner,
                    winning_line,
                    selected_cell,
                    dwell_progress,
                    blink_progress,
                    paused,
                    face_detected,
                    tracking_ready,
                    blink_closed,
                    display_position if not overlay_open else None,
                    voice_hint,
                    scoreboard=scoreboard,
                    head_mode=head_mode,
                    difficulty=difficulty,
                    ui_state=game_ui_state,
                    frame=frame,
                    landmarks=landmarks,
                )

                if drift_recheck_active and not overlay_open:
                    drift_progress = min(
                        1.0,
                        max(0.0, (time.monotonic() - drift_recheck_start) / (DRIFT_SETTLE_SECONDS + DRIFT_RECORD_SECONDS)),
                    )
                    draw_drift_target(
                        screen,
                        drift_recheck_targets[drift_recheck_phase],
                        head_mode,
                        progress=drift_progress,
                    )

                cv2.imshow(WINDOW_NAME, screen)

                raw_key = cv2.waitKey(1) & 0xFF
                if raw_key == 27 and overlay_open:
                    game_ui_state["settings_open"] = False
                    game_ui_state["guide_open"] = False
                    game_ui_state["confirm_score"] = False
                    game_ui_state["confirm_cal"] = False
                    continue

                ui_action = game_ui_state.get("action")
                game_ui_state["action"] = None
                if ui_action == "restart":
                    raw_key = ord("r")
                elif ui_action == "pause":
                    raw_key = ord("p")
                elif ui_action == "recenter":
                    raw_key = ord("c")

                key = voice_to_key(voice_command, paused, raw_key)

                if key in (ord("q"), ord("Q"), 27) or game_ui_state["quit"]:
                    break

                elif key in (ord("r"), ord("R")):

                    board, winner, winning_line = reset_game()

                    selected_cell = None
                    candidate_cell = None
                    candidate_start = None

                    gaze_filter.reset()

                    print("Game restarted.")

                elif key in (ord("c"), ord("C")):

                    drift_recheck_due = True

                elif key in (ord("p"), ord("P")):

                    paused = not paused

                    selected_cell = None
                    candidate_cell = None
                    candidate_start = None

                    gaze_filter.reset()

                    if not paused:
                        drift_recheck_due = True
                    print("Paused." if paused else "Resumed.")

    finally:

        voice.close()
        cap.release()
        cv2.destroyAllWindows()

    print("\nGame closed. Mouse movement remained disabled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eye-Controlled XO")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--seed", type=int, default=None, help="Seed for deterministic easy/medium choices")
    parser.add_argument("--no-voice", action="store_true", help="Turn off voice commands")
    arguments = parser.parse_args()
    main(seed=arguments.seed, verbose=arguments.verbose, voice_enabled=not arguments.no_voice)
