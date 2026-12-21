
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
    RIGHT_EYE,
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
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (35, 100, 70),
        2,
        cv2.LINE_AA
    )


def draw_game_quit_button(screen):

    x, y, width, height = GAME_QUIT_RECT
    cv2.rectangle(screen, (x, y), (x + width, y + height), (45, 55, 65), -1)
    cv2.rectangle(screen, (x, y), (x + width, y + height), (25, 35, 40), 2)
    cv2.putText(
        screen,
        "QUIT",
        (x + 31, y + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (250, 250, 250),
        1,
        cv2.LINE_AA
    )


def handle_game_click(event, x, y, flags, state):

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    button_x, button_y, button_width, button_height = GAME_QUIT_RECT
    if (
        button_x <= x <= button_x + button_width
        and button_y <= y <= button_y + button_height
    ):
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

    def update(self, landmarks):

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

        if WINK_MODE and np.any(below_threshold):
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


def draw_drift_target(screen, target, head_mode):
    x, y = int(target[0]), int(target[1])
    cv2.rectangle(screen, (0, 0), (SCREEN_WIDTH - 160, 76), (242, 245, 246), -1)
    cv2.circle(screen, (x, y), 24, (0, 125, 245), 4, cv2.LINE_AA)
    cv2.circle(screen, (x, y), 7, (0, 125, 245), -1)
    cv2.putText(
        screen,
        "Face the orange target and hold still, eyes open" if head_mode
        else "Quick check - look at the orange target",
        (40, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (35, 100, 70),
        2,
        cv2.LINE_AA
    )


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
    voice_hint=None
):

    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        (245, 245, 245),
        dtype=np.uint8
    )

    x1, y1, cell_width, cell_height = get_board_geometry()
    symbol_size = min(cell_width, cell_height) // 4
    active_cell = selected_cell if selected_cell is not None else get_hovered_cell(position)

    if paused:
        message = "PAUSED"

    elif winner == "X":
        message = "YOU WIN!"

    elif winner == "O":
        message = "COMPUTER WINS!"

    elif winner == "DRAW":
        message = "DRAW!"

    else:
        message = "YOUR TURN - PLAYER X"

    cv2.putText(
        screen,
        message,
        (x1, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (40, 80, 160),
        2
    )

    if voice_hint is not None:
        draw_voice_hint(screen, voice_hint, (SCREEN_WIDTH - 590, 42))
    else:
        cv2.putText(
            screen,
            "R: Restart   P: Pause   C: Re-center   Q: Quit",
            (SCREEN_WIDTH - 590, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (70, 70, 70),
            1,
            cv2.LINE_AA
        )

    # Draw cells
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

            cv2.rectangle(
                screen,
                (left + 5, top + 5),
                (right - 5, bottom - 5),
                (210, 235, 255),
                -1
            )

        if winning_line is not None and i in winning_line:

            cv2.rectangle(
                screen,
                (left + 5, top + 5),
                (right - 5, bottom - 5),
                (205, 245, 205),
                -1
            )

        if board[i] == "X":

            for direction in (-1, 1):
                cv2.line(
                    screen,
                    (center_x - symbol_size, center_y - direction * symbol_size),
                    (center_x + symbol_size, center_y + direction * symbol_size),
                    (210, 90, 40),
                    10,
                    cv2.LINE_AA
                )

        elif board[i] == "O":

            cv2.circle(
                screen,
                (center_x, center_y),
                symbol_size,
                (50, 150, 60),
                10,
                cv2.LINE_AA
            )

        # Progress inside the cell, so the player need not look away.
        if i == active_cell and board[i] == "" and not paused and winner is None:
            closing = blink_progress > 0
            progress = blink_progress if closing else dwell_progress
            color = (0, 145, 205)
            if closing:
                color = (50, 165, 80) if blink_progress >= 1.0 else (0, 145, 245)
            bar_length = cell_width - 80
            cv2.rectangle(screen, (left + 40, bottom - 28), (right - 40, bottom - 16), (205, 215, 215), -1)
            if progress > 0:
                cv2.rectangle(
                    screen,
                    (left + 40, bottom - 28),
                    (left + 40 + int(bar_length * min(progress, 1.0)), bottom - 16),
                    color,
                    -1
                )

    # Grid
    for i in (1, 2):

        coordinate = x1 + i * cell_width

        cv2.line(
            screen,
            (coordinate, y1),
            (coordinate, y1 + cell_height * 3),
            (40, 40, 40),
            5
        )

        coordinate = y1 + i * cell_height

        cv2.line(
            screen,
            (x1, coordinate),
            (x1 + cell_width * 3, coordinate),
            (40, 40, 40),
            5
        )

    # Snapped cursor
    if selected_cell is not None and not paused:

        cx, cy = get_cell_center(selected_cell)

        cv2.circle(
            screen,
            (cx, cy),
            23,
            (0, 140, 230),
            4,
            cv2.LINE_AA
        )

        cv2.circle(
            screen,
            (cx, cy),
            7,
            (0, 140, 230),
            -1
        )

    elif position is not None and not paused:

        px = int(np.clip(position[0], 0, SCREEN_WIDTH - 1))
        py = int(np.clip(position[1], 0, SCREEN_HEIGHT - 1))

        cv2.circle(
            screen,
            (px, py),
            15,
            (0, 140, 230),
            3
        )

    draw_game_quit_button(screen)

    if not face_detected:
        status = "FACE NOT DETECTED - INPUT PAUSED"

    elif not tracking_ready:
        status = "Keep eyes open and face forward while tracking initializes"

    elif winner is not None:
        status = "Close your eyes for 1 second, then open them to play again"

    elif blink_closed:
        status = "Keep holding until the bar turns green, then open your eyes"

    else:
        status = "Point at a square until its bar fills, then blink slowly to play it"

    cv2.putText(
        screen,
        status,
        (x1, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (70, 70, 70),
        1
    )

    return screen


DIFFICULTY_OPTIONS = ("easy", "medium", "hard")
DIFFICULTY_DESCRIPTIONS = (
    "Mostly random",
    "Takes wins and blocks",
    "Unbeatable minimax"
)


def get_difficulty_rects():
    total_width = min(1050, SCREEN_WIDTH - 100)
    gap = 24
    button_width = (total_width - 2 * gap) // 3
    button_height = 170
    left = (SCREEN_WIDTH - total_width) // 2
    top = SCREEN_HEIGHT // 2 - button_height // 2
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


def draw_difficulty_screen(candidate, progress, position=None):
    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        (242, 245, 246),
        dtype=np.uint8
    )
    cv2.putText(
        screen,
        "CHOOSE COMPUTER LEVEL",
        (SCREEN_WIDTH // 2 - 260, SCREEN_HEIGHT // 2 - 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 45, 50),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        screen,
        "Point at an option until its bar fills, then blink to choose",
        (SCREEN_WIDTH // 2 - 315, SCREEN_HEIGHT // 2 - 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (55, 65, 70),
        1,
        cv2.LINE_AA
    )

    for index, rect in enumerate(get_difficulty_rects()):
        x, y, width, height = rect
        active = index == candidate
        fill = (220, 237, 232) if active else (230, 234, 235)
        border = (45, 135, 95) if active else (100, 115, 120)
        cv2.rectangle(screen, (x, y), (x + width, y + height), fill, -1)
        cv2.rectangle(screen, (x, y), (x + width, y + height), border, 3 if active else 1)
        cv2.putText(
            screen,
            DIFFICULTY_OPTIONS[index].upper(),
            (x + 28, y + 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (35, 55, 60),
            2,
            cv2.LINE_AA
        )
        cv2.putText(
            screen,
            DIFFICULTY_DESCRIPTIONS[index],
            (x + 28, y + 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (65, 75, 80),
            1,
            cv2.LINE_AA
        )
        if active:
            bar_width = int((width - 56) * np.clip(progress, 0.0, 1.0))
            cv2.rectangle(screen, (x + 28, y + 132), (x + width - 28, y + 142), (200, 210, 210), -1)
            if bar_width > 0:
                cv2.rectangle(screen, (x + 28, y + 132), (x + 28 + bar_width, y + 142), (0, 145, 205), -1)

    if position is not None:
        px = int(np.clip(position[0], 0, SCREEN_WIDTH - 1))
        py = int(np.clip(position[1], 0, SCREEN_HEIGHT - 1))
        cv2.circle(screen, (px, py), 18, (0, 140, 230), 4, cv2.LINE_AA)
        cv2.circle(screen, (px, py), 6, (0, 140, 230), -1)

    draw_game_quit_button(screen)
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

    game_ui_state = {"quit": False}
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

    voice = VoiceCommands(enabled=voice_enabled)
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

                if result.face_landmarks:

                    landmarks = result.face_landmarks[0]

                    blink_event, long_blink_event, blink_closed, _ = (
                        blink_detector.update(landmarks)
                    )
                    blink_started = (
                        not blink_was_closed
                        and blink_detector.closed_start is not None
                    )

                    blink_ready = blink_detector.baseline is not None

                    pose = get_head_pose(landmarks, width, height)

                    # Never update gaze while eyes are closed.
                    if not blink_closed and not paused:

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
                        and winner is None
                        and selected_cell is None
                        and candidate_cell is not None
                        and candidate_start is not None
                        and time.monotonic() - candidate_start >= DWELL_TIME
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

                            if now - candidate_start >= DWELL_TIME:
                                if selected_cell != candidate_cell:
                                    selected_cell = candidate_cell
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
                            print("You win!")

                        elif winner == "O":
                            print("Computer wins!")

                        elif winner == "DRAW":
                            print("Draw!")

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
                    if (
                        face_detected
                        and tracking_ready
                        and not blink_closed
                        and not drift_recheck_active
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
                            and now - difficulty_candidate_start >= DWELL_TIME
                        ):
                            difficulty = DIFFICULTY_OPTIONS[difficulty_candidate]
                            print(f"Computer level: {difficulty}")

                    difficulty_progress = 0.0
                    if (
                        difficulty_candidate is not None
                        and difficulty_candidate_start is not None
                    ):
                        difficulty_progress = min(
                            1.0,
                            (time.monotonic() - difficulty_candidate_start) / DWELL_TIME
                        )

                    screen = draw_difficulty_screen(
                        difficulty_candidate,
                        difficulty_progress,
                        last_position
                    )
                    if drift_recheck_active:
                        screen[:] = (242, 245, 246)
                        draw_drift_target(screen, drift_recheck_targets[drift_recheck_phase], head_mode)
                    if difficulty is not None:
                        cv2.putText(
                            screen,
                            f"Selected: {difficulty.upper()}",
                            (SCREEN_WIDTH // 2 - 115, SCREEN_HEIGHT - 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (35, 100, 70),
                            2,
                            cv2.LINE_AA
                        )
                    if voice_hint is not None:
                        draw_voice_hint(screen, voice_hint, (SCREEN_WIDTH // 2 - 80, SCREEN_HEIGHT // 2 + 130))
                    cv2.imshow(WINDOW_NAME, screen)
                    key = voice_to_key(voice_command, paused, cv2.waitKey(1) & 0xFF)
                    if key in (ord("q"), ord("Q"), 27) or game_ui_state["quit"]:
                        break
                    if key in (ord("c"), ord("C")):
                        drift_recheck_due = True
                    if voice_command in DIFFICULTY_OPTIONS:
                        difficulty = voice_command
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
                        (time.monotonic() - candidate_start) / DWELL_TIME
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
                    display_position,
                    voice_hint
                )

                if paused:

                    cv2.putText(
                        screen,
                        "PAUSED",
                        (SCREEN_WIDTH // 2 - 100, SCREEN_HEIGHT // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (30, 30, 180),
                        3
                    )

                if drift_recheck_active:
                    draw_drift_target(screen, drift_recheck_targets[drift_recheck_phase], head_mode)

                cv2.imshow(WINDOW_NAME, screen)

                key = voice_to_key(voice_command, paused, cv2.waitKey(1) & 0xFF)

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
