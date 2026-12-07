
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import json
import argparse
import logging
from pathlib import Path
from camera import LatestFrameCamera
from gaze_config import (
    DEFAULT_YAW_COEFFICIENT,
    EYE_OPEN_RATIO_MIN,
    EYE_OPEN_THRESHOLD_RATIO,
    HEAD_STILL_TOLERANCE,
    MIN_TARGET_SAMPLES,
    OUTLIER_MAD_SCALE,
)
from gaze_model import predict_model, select_gaze_model
from gaze_core import (
    LEFT_EYE,
    LEFT_IRIS,
    LEFT_CORNERS,
    RIGHT_EYE,
    RIGHT_IRIS,
    RIGHT_CORNERS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    angle_difference,
    circular_mean_angle,
    get_eye_ratios as core_get_eye_ratios,
    get_vertical_eye_features,
    get_board_geometry,
    get_eye_measurements as core_get_eye_measurements,
    get_head_pose as core_get_head_pose,
)

# ==========================================
# SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(PROJECT_DIR / "face_landmarker.task")
OUTPUT_FILE = str(PROJECT_DIR / "user_calibration.npy")
POSE_CORRECTION_FILE = str(PROJECT_DIR / "user_pose_correction.json")

SETTLE_SECONDS = 2
RECORD_SECONDS = 4
MIN_SAMPLES = MIN_TARGET_SAMPLES
PREFERRED_TARGET_SAMPLES = 30
RETRY_TARGET_SAMPLES = 20
MIN_ACCEPTABLE_TARGET_SAMPLES = 12
MAX_TARGET_ATTEMPTS = 3
EYE_CHECK_SECONDS = 3
NEUTRAL_SECONDS = 3
POSE_TEST_SECONDS = 7
TRANSITION_SEGMENT_SECONDS = 1.3
TRANSITION_SEGMENTS = 6
MIN_POSE_SAMPLES = 30
MIN_YAW_RANGE = 6.0
MIN_PITCH_RANGE = 5.0
MIN_FRAME_BRIGHTNESS = 48.0
MIN_FACE_WIDTH_RATIO = 0.20
MAX_FACE_WIDTH_RATIO = 0.72

QUIT_BUTTON_RECT = (SCREEN_WIDTH - 145, 22, 115, 48)

def get_board_target_geometry():
    return get_board_geometry()


def build_board_targets():

    x1, y1, board_size, cell_size = get_board_target_geometry()

    columns = 5
    rows = 3
    targets = []
    for row in range(rows):
        for column in range(columns):
            center_x = x1 + (column + 0.5) * board_size / columns
            center_y = y1 + (row + 0.5) * board_size / rows
            targets.append((
                f"Row {row + 1}, point {column + 1}",
                center_x / SCREEN_WIDTH,
                center_y / SCREEN_HEIGHT
            ))

    return targets


TARGETS = build_board_targets()
BOARD_CENTER_TARGET = (TARGETS[7][1], TARGETS[7][2])

# ==========================================
# EYE MEASUREMENTS
# Same method used in gaze_test.py
# ==========================================

def get_eye_measurements(
    landmarks,
    frame_width,
    frame_height
):

    return core_get_eye_measurements(landmarks, frame_width, frame_height)


def get_eye_ratios(landmarks):
    return core_get_eye_ratios(landmarks)


def get_camera_quality_message(frame, landmarks):

    if frame is None:
        return "Camera frame missing. Check that the webcam is connected."

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    if brightness < MIN_FRAME_BRIGHTNESS:
        return "Room is too dark. Add a light in front of your face."

    if landmarks is None:
        return "Face not seen. Center your face in the camera view."

    face_width_ratio = abs(landmarks[454].x - landmarks[234].x)
    if face_width_ratio < MIN_FACE_WIDTH_RATIO:
        return "Face is too far away. Move closer to the webcam."
    if face_width_ratio > MAX_FACE_WIDTH_RATIO:
        return "Face is too close. Move back from the webcam."

    ratios = get_eye_ratios(landmarks)
    if ratios is None or any(ratio <= EYE_OPEN_RATIO_MIN for ratio in ratios):
        return "Eyes or irises not seen clearly. Face the camera and open both eyes."

    if get_eye_measurements(landmarks, frame.shape[1], frame.shape[0]) is None:
        return "Eye landmarks are unclear. Face the camera and adjust the lighting."

    return None


def filter_calibration_outliers(samples):

    values = np.asarray(samples, dtype=float)
    median = np.median(values, axis=0)
    absolute_deviation = np.abs(values - median)
    mad = np.median(absolute_deviation, axis=0)
    scale = np.maximum(1.4826 * mad, 0.001)
    inlier_mask = np.all(
        absolute_deviation <= OUTLIER_MAD_SCALE * scale,
        axis=1
    )
    return values[inlier_mask]


def target_sample_policy(sample_count, attempt):
    if sample_count >= PREFERRED_TARGET_SAMPLES:
        return True, "preferred"
    if attempt == 1 and sample_count >= RETRY_TARGET_SAMPLES:
        return True, "retry-fallback"
    if attempt >= MAX_TARGET_ATTEMPTS:
        if sample_count >= MIN_ACCEPTABLE_TARGET_SAMPLES:
            return True, "minimum-fallback"
        return False, "insufficient"
    return False, "retry"

# ==========================================
# DISPLAY FUNCTIONS
# ==========================================

def draw_text(
    image,
    text,
    x,
    y,
    size=0.7,
    color=(255, 255, 255)
):

    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        2,
        cv2.LINE_AA
    )

def draw_target(screen, target_x, target_y):

    x = int(target_x * SCREEN_WIDTH)
    y = int(target_y * SCREEN_HEIGHT)

    cv2.circle(
        screen,
        (x, y),
        22,
        (55, 85, 25),
        3,
        cv2.LINE_AA
    )

    cv2.line(
        screen,
        (x - 35, y),
        (x + 35, y),
        (55, 85, 25),
        2,
        cv2.LINE_AA
    )

    cv2.line(
        screen,
        (x, y - 35),
        (x, y + 35),
        (55, 85, 25),
        2,
        cv2.LINE_AA
    )

    cv2.circle(
        screen,
        (x, y),
        8,
        (0, 125, 245),
        -1
    )

def draw_quit_button(screen):

    x, y, width, height = QUIT_BUTTON_RECT
    cv2.rectangle(screen, (x, y), (x + width, y + height), (45, 55, 65), -1)
    cv2.rectangle(screen, (x, y), (x + width, y + height), (25, 35, 40), 2)
    draw_text(screen, "QUIT", x + 31, y + 32, 0.58, (250, 250, 250))


def handle_calibration_click(event, x, y, flags, state):

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    quit_x, quit_y, quit_width, quit_height = QUIT_BUTTON_RECT
    if quit_x <= x <= quit_x + quit_width and quit_y <= y <= quit_y + quit_height:
        state["quit"] = True

    start_rect = state.get("start_rect")
    if start_rect is not None:
        start_x, start_y, start_width, start_height = start_rect
        if (
            start_x <= x <= start_x + start_width
            and start_y <= y <= start_y + start_height
        ):
            state["start"] = True
            state["mode"] = "full"

    reuse_rect = state.get("reuse_rect")
    if reuse_rect is not None:
        reuse_x, reuse_y, reuse_width, reuse_height = reuse_rect
        if (
            reuse_x <= x <= reuse_x + reuse_width
            and reuse_y <= y <= reuse_y + reuse_height
        ):
            state["start"] = True
            state["mode"] = "reuse"


def get_head_pose(landmarks, frame_width, frame_height):
    pose = core_get_head_pose(landmarks, frame_width, frame_height)
    return None if pose is None else pose[:2]


def draw_camera_preview(screen, frame, landmarks, origin, size):

    x, y = origin
    preview_width, preview_height = size

    if frame is None:
        preview = np.zeros(
            (preview_height, preview_width, 3),
            dtype=np.uint8
        )
        draw_text(preview, "Camera unavailable", 20, preview_height // 2)
    else:
        preview = cv2.resize(frame, size)

        if landmarks:
            frame_height, frame_width = frame.shape[:2]
            scale_x = preview_width / frame_width
            scale_y = preview_height / frame_height

            for eye_indices, iris_indices in (
                (LEFT_EYE, LEFT_IRIS),
                (RIGHT_EYE, RIGHT_IRIS)
            ):
                eye_points = np.array([
                    (
                        int(landmarks[index].x * preview_width),
                        int(landmarks[index].y * preview_height)
                    )
                    for index in eye_indices
                ], dtype=np.int32)
                cv2.polylines(
                    preview,
                    [eye_points],
                    True,
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA
                )

                iris_center = np.mean([
                    [landmarks[index].x, landmarks[index].y]
                    for index in iris_indices
                ], axis=0)
                center = (
                    int(iris_center[0] * preview_width),
                    int(iris_center[1] * preview_height)
                )
                cv2.circle(preview, center, 8, (40, 255, 80), 2)
                cv2.circle(preview, center, 3, (40, 255, 80), -1)

    screen[y:y + preview_height, x:x + preview_width] = preview
    cv2.rectangle(
        screen,
        (x, y),
        (x + preview_width, y + preview_height),
        (40, 50, 60),
        2
    )


def draw_welcome_screen(
    frame,
    landmarks,
    status,
    button_rect,
    ready,
    reuse_rect=None,
    reuse_available=False
):

    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        (242, 245, 246),
        dtype=np.uint8
    )
    x, y, width, height = button_rect

    draw_text(screen, "EYE-CONTROLLED XO", 70, 120, 1.15, (30, 45, 50))
    draw_text(screen, "Welcome", 70, 205, 0.9, (40, 90, 110))
    draw_text(screen, "Calibrate your eyes before the game starts.", 70, 270, 0.66, (45, 55, 60))
    draw_text(screen, "Follow the gaze grid and movement target", 70, 315, 0.62, (45, 55, 60))
    draw_text(screen, "while you slowly turn and tilt your head.", 70, 355, 0.62, (45, 55, 60))

    button_color = (45, 125, 95) if ready else (135, 145, 145)
    cv2.rectangle(screen, (x, y), (x + width, y + height), button_color, -1)
    cv2.rectangle(screen, (x, y), (x + width, y + height), (30, 90, 70), 2)
    button_label = "FULL RECALIBRATION" if ready else "CENTER FACE TO START"
    draw_text(screen, button_label, x + 25, y + height // 2 + 10, 0.65)
    if reuse_rect is not None:
        rx, ry, rw, rh = reuse_rect
        reuse_color = (45, 125, 95) if ready and reuse_available else (135, 145, 145)
        cv2.rectangle(screen, (rx, ry), (rx + rw, ry + rh), reuse_color, -1)
        cv2.rectangle(screen, (rx, ry), (rx + rw, ry + rh), (30, 90, 70), 2)
        reuse_label = "REUSE + VERIFY" if reuse_available else "NO SAVED PROFILE"
        draw_text(screen, reuse_label, rx + 25, ry + rh // 2 + 10, 0.62)
    draw_text(screen, "Click an option or press SPACE for full calibration", x, y + height + 42, 0.48, (65, 75, 80))
    draw_text(screen, status, 70, SCREEN_HEIGHT - 95, 0.6, (35, 100, 70))

    preview_size = (min(620, SCREEN_WIDTH // 3), min(350, SCREEN_HEIGHT // 3))
    preview_origin = (SCREEN_WIDTH - preview_size[0] - 70, SCREEN_HEIGHT // 2 - preview_size[1] // 2)
    draw_camera_preview(screen, frame, landmarks, preview_origin, preview_size)
    draw_text(screen, "Eye contours + iris/pupil centers", preview_origin[0], preview_origin[1] - 18, 0.5, (45, 55, 60))
    draw_quit_button(screen)
    return screen


def draw_stage_screen(
    title,
    instruction,
    status,
    progress,
    frame,
    landmarks,
    target=None
):

    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        (242, 245, 246),
        dtype=np.uint8
    )

    draw_text(screen, title, 50, 55, 0.8, (30, 45, 50))
    draw_text(screen, instruction, 50, 100, 0.58, (45, 55, 60))
    draw_text(screen, status, 50, 145, 0.56, (35, 100, 70))

    if target is not None:
        draw_target(screen, target[0], target[1])

    bar_left = 50
    bar_top = SCREEN_HEIGHT - 65
    bar_width = int((SCREEN_WIDTH - 100) * np.clip(progress, 0.0, 1.0))
    cv2.rectangle(
        screen,
        (bar_left, bar_top),
        (SCREEN_WIDTH - 50, bar_top + 12),
        (205, 215, 215),
        1
    )
    if bar_width > 0:
        cv2.rectangle(
            screen,
            (bar_left, bar_top),
            (bar_left + bar_width, bar_top + 12),
            (45, 145, 105),
            -1
        )

    preview_size = (min(420, SCREEN_WIDTH // 3), min(236, SCREEN_HEIGHT // 3))
    if target is not None:
        preview_x = 25 if target[0] >= 0.5 else SCREEN_WIDTH - preview_size[0] - 25
        preview_y = 175 if target[1] >= 0.5 else SCREEN_HEIGHT - preview_size[1] - 105
    else:
        preview_x = SCREEN_WIDTH - preview_size[0] - 35
        preview_y = 175

    draw_camera_preview(
        screen,
        frame,
        landmarks,
        (preview_x, preview_y),
        preview_size
    )
    draw_quit_button(screen)
    return screen


def read_camera_result(cap, landmarker, previous_timestamp_ms):

    success, frame = cap.read()
    if not success:
        return None, None, previous_timestamp_ms

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )
    timestamp_ms = max(
        previous_timestamp_ms + 1,
        int(time.monotonic() * 1000)
    )
    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    landmarks = result.face_landmarks[0] if result.face_landmarks else None
    return frame, landmarks, timestamp_ms


def wait_for_start(cap, landmarker, window_name, ui_state):

    button_rect = ui_state["start_rect"]
    reuse_rect = ui_state.get("reuse_rect")
    reuse_available = ui_state.get("reuse_available", False)

    timestamp_ms = 0
    while True:
        frame, landmarks, timestamp_ms = read_camera_result(
            cap,
            landmarker,
            timestamp_ms
        )

        measurements = None
        if frame is not None and landmarks is not None:
            frame_height, frame_width = frame.shape[:2]
            measurements = get_eye_measurements(
                landmarks,
                frame_width,
                frame_height
            )

        quality_message = get_camera_quality_message(frame, landmarks)
        ready = measurements is not None and quality_message is None
        status = quality_message or "Eyes and irises detected. Ready to calibrate."

        screen = draw_welcome_screen(
            frame,
            landmarks,
            status,
            button_rect,
            ready,
            reuse_rect,
            reuse_available
        )
        cv2.imshow(window_name, screen)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
            return None

        if key in (ord(" "), ord("f"), ord("F")):
            ui_state["start"] = False
            ui_state["mode"] = "full"
            if ready:
                return timestamp_ms, "full"
            print("Start is available when both eyes and irises are visible.")

        if key in (ord("v"), ord("V")) and reuse_available:
            ui_state["start"] = True
            ui_state["mode"] = "reuse"

        if ui_state["start"]:
            ui_state["start"] = False
            if ready:
                return timestamp_ms, ui_state.get("mode", "full")
            print("Start is available when both eyes and irises are visible.")


def run_eye_check_stage(cap, landmarker, window_name, timestamp_ms, ui_state):

    start_time = time.monotonic()
    valid_samples = 0
    open_ratio_samples = [[], []]
    timeout = EYE_CHECK_SECONDS + 12

    while True:
        elapsed = time.monotonic() - start_time
        if elapsed >= timeout:
            print("Eye check timed out: both irises were not stable enough.")
            return None

        frame, landmarks, timestamp_ms = read_camera_result(
            cap,
            landmarker,
            timestamp_ms
        )

        measurements = None
        quality_message = get_camera_quality_message(frame, landmarks)
        if frame is not None and landmarks is not None:
            frame_height, frame_width = frame.shape[:2]
            measurements = get_eye_measurements(
                landmarks,
                frame_width,
                frame_height
            )
            ratios = get_eye_ratios(landmarks)
            if (
                measurements is not None
                and ratios is not None
                and all(ratio > EYE_OPEN_RATIO_MIN for ratio in ratios)
            ):
                valid_samples += 1
                open_ratio_samples[0].append(ratios[0])
                open_ratio_samples[1].append(ratios[1])

        if quality_message is not None:
            status = quality_message
        else:
            status = f"Open-eye samples: {valid_samples}"

        progress = min(1.0, elapsed / EYE_CHECK_SECONDS)
        screen = draw_stage_screen(
            "STEP 1 OF 6  |  EYE AND IRIS CHECK",
            "Look at the center mark. Keep both eyes open and your head still.",
            status,
            progress,
            frame,
            landmarks,
            BOARD_CENTER_TARGET
        )
        cv2.imshow(window_name, screen)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
            return None

        if elapsed >= EYE_CHECK_SECONDS and valid_samples >= MIN_SAMPLES:
            eye_baselines = tuple(
                float(np.median(samples))
                for samples in open_ratio_samples
            )
            eye_close_thresholds = tuple(
                baseline * EYE_OPEN_THRESHOLD_RATIO
                for baseline in eye_baselines
            )
            return timestamp_ms, eye_baselines, eye_close_thresholds


def collect_neutral_pose(cap, landmarker, window_name, timestamp_ms, ui_state):

    start_time = time.monotonic()
    pose_samples = []
    timeout = NEUTRAL_SECONDS + 12

    while True:
        elapsed = time.monotonic() - start_time
        if elapsed >= timeout:
            print("Neutral head pose timed out.")
            return None, None, None

        frame, landmarks, timestamp_ms = read_camera_result(
            cap,
            landmarker,
            timestamp_ms
        )

        pose = None
        quality_message = get_camera_quality_message(frame, landmarks)
        if frame is not None and landmarks is not None:
            frame_height, frame_width = frame.shape[:2]
            pose = get_head_pose(landmarks, frame_width, frame_height)
            if pose is not None and quality_message is None:
                pose_samples.append(pose)

        if quality_message is not None:
            status = quality_message
        elif pose is None:
            status = "Face pose unavailable. Keep your full face visible."
        else:
            status = f"Neutral pose samples: {len(pose_samples)}"

        screen = draw_stage_screen(
            "STEP 2 OF 6  |  NEUTRAL HEAD POSE",
            "Look at the center mark. Face forward and sit comfortably.",
            status,
            min(1.0, elapsed / NEUTRAL_SECONDS),
            frame,
            landmarks,
            BOARD_CENTER_TARGET
        )
        cv2.imshow(window_name, screen)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
            return None, None, None

        if elapsed >= NEUTRAL_SECONDS and len(pose_samples) >= MIN_POSE_SAMPLES:
            samples = np.asarray(pose_samples)
            return (
                timestamp_ms,
                circular_mean_angle(samples[:, 0]),
                circular_mean_angle(samples[:, 1])
            )


def collect_transition_test(
    cap,
    landmarker,
    window_name,
    timestamp_ms,
    gaze_coefficients,
    eye_close_thresholds,
    ui_state
):

    left_target = TARGETS[5][1:]
    right_target = TARGETS[9][1:]
    target_sequence = [left_target, right_target] * (TRANSITION_SEGMENTS // 2)
    response_times = []
    valid_samples = 0
    _, _, _, cell_size = get_board_target_geometry()
    tolerance = cell_size * 0.32

    for segment_index, target in enumerate(target_sequence):
        segment_start = time.monotonic()
        settled_frames = 0
        response_time = None

        while time.monotonic() - segment_start < TRANSITION_SEGMENT_SECONDS:
            elapsed = time.monotonic() - segment_start
            frame, landmarks, timestamp_ms = read_camera_result(
                cap,
                landmarker,
                timestamp_ms
            )

            pointer = None
            quality_message = get_camera_quality_message(frame, landmarks)
            if frame is not None and landmarks is not None and quality_message is None:
                frame_height, frame_width = frame.shape[:2]
                measurements = get_eye_measurements(
                    landmarks,
                    frame_width,
                    frame_height
                )
                ratios = get_eye_ratios(landmarks)
                if (
                    measurements is not None
                    and ratios is not None
                    and all(
                        ratios[index] >= eye_close_thresholds[index]
                        for index in range(2)
                    )
                ):
                    feature = np.array([1.0, *measurements[2]])
                    prediction = feature @ gaze_coefficients
                    pointer = np.array([
                        prediction[0] * SCREEN_WIDTH,
                        prediction[1] * SCREEN_HEIGHT
                    ])
                    valid_samples += 1

            if pointer is not None:
                target_pixels = np.array([
                    target[0] * SCREEN_WIDTH,
                    target[1] * SCREEN_HEIGHT
                ])
                if np.linalg.norm(pointer - target_pixels) <= tolerance:
                    settled_frames += 1
                    if settled_frames >= 4 and response_time is None:
                        response_time = elapsed
                        response_times.append(response_time)
                else:
                    settled_frames = 0

            if quality_message is not None:
                status = quality_message
            elif response_time is not None:
                status = f"Target response: {response_time * 1000:.0f} ms"
            else:
                status = f"Following transition {segment_index + 1}/{TRANSITION_SEGMENTS}"

            progress = (
                segment_index + elapsed / TRANSITION_SEGMENT_SECONDS
            ) / TRANSITION_SEGMENTS
            screen = draw_stage_screen(
                "STEP 4 OF 6  |  EYE MOVEMENT RESPONSE",
                "Follow the target as it switches between left and right points. Keep your head still.",
                status,
                progress,
                frame,
                landmarks,
                target
            )
            cv2.imshow(window_name, screen)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
                return None, valid_samples, response_times, timestamp_ms, True

    median_response = (
        float(np.median(response_times))
        if response_times
        else None
    )
    return median_response, valid_samples, response_times, timestamp_ms, False


def collect_pose_correction(
    cap,
    landmarker,
    window_name,
    timestamp_ms,
    gaze_coefficients,
    movement,
    ui_state
):

    if movement == "yaw":
        title = "STEP 5 OF 6  |  HEAD LEFT AND RIGHT"
        instruction = "Keep eyes on center. Slowly turn your head left and right."
        pose_column = 0
        gaze_column = 2
        minimum_range = MIN_YAW_RANGE
    else:
        title = "STEP 6 OF 6  |  HEAD UP AND DOWN"
        instruction = "Keep eyes on center. Slowly tilt your head up and down."
        pose_column = 1
        gaze_column = 3
        minimum_range = MIN_PITCH_RANGE

    last_range = 0.0
    for attempt in range(3):
        start_time = time.monotonic()
        samples = []

        while time.monotonic() - start_time < POSE_TEST_SECONDS:
            elapsed = time.monotonic() - start_time
            frame, landmarks, timestamp_ms = read_camera_result(
                cap,
                landmarker,
                timestamp_ms
            )

            pose = None
            quality_message = get_camera_quality_message(frame, landmarks)
            if frame is not None and landmarks is not None:
                frame_height, frame_width = frame.shape[:2]
                measurements = get_eye_measurements(
                    landmarks,
                    frame_width,
                    frame_height
                )
                pose = get_head_pose(landmarks, frame_width, frame_height)

                if (
                    measurements is not None
                    and pose is not None
                    and quality_message is None
                ):
                    feature = np.array([1.0, *measurements[2]])
                    gaze = feature @ gaze_coefficients
                    samples.append([
                        pose[0],
                        pose[1],
                        gaze[0] * SCREEN_WIDTH,
                        gaze[1] * SCREEN_HEIGHT
                    ])

            if quality_message is not None:
                status = quality_message
            elif pose is None:
                status = "Face pose unavailable. Keep your face visible."
            else:
                status = f"Tracking head movement: {len(samples)} samples"

            screen = draw_stage_screen(
                title,
                instruction,
                status,
                elapsed / POSE_TEST_SECONDS,
                frame,
                landmarks,
                BOARD_CENTER_TARGET
            )
            cv2.imshow(window_name, screen)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
                return None, None, timestamp_ms, True

        if len(samples) >= MIN_POSE_SAMPLES:
            samples = np.asarray(samples)
            slope, last_range = estimate_pose_slope(
                samples[:, pose_column],
                samples[:, gaze_column],
                minimum_range
            )
            if slope is not None:
                return slope, last_range, timestamp_ms, False

        print(
            f"Not enough {movement} movement detected "
            f"(range {last_range:.1f} degrees). "
            "Please repeat with a slightly wider, comfortable movement."
        )

    return None, last_range, timestamp_ms, False


def estimate_pose_slope(pose_values, gaze_values, minimum_range):

    poses = np.asarray(pose_values, dtype=float)
    gaze = np.asarray(gaze_values, dtype=float)

    if len(poses) < MIN_POSE_SAMPLES or len(gaze) != len(poses):
        return None, 0.0

    pose_delta = angle_difference(poses, circular_mean_angle(poses))
    pose_range = float(np.ptp(pose_delta))
    if pose_range < minimum_range:
        return None, pose_range

    design = np.column_stack((np.ones(len(poses)), pose_delta))
    slope = float(np.linalg.lstsq(design, gaze, rcond=None)[0][1])
    if not np.isfinite(slope) or abs(slope) > 80:
        return None, pose_range

    return slope, pose_range


def assess_verification(errors, cell_size):
    errors = np.asarray(errors, dtype=float)
    if errors.shape != (2, 2) or not np.all(np.isfinite(errors)):
        return False, np.zeros(2), float("inf")
    bias = np.mean(errors, axis=0)
    spread = float(np.max(np.linalg.norm(errors - bias, axis=1)))
    acceptable = (
        np.linalg.norm(bias) <= cell_size * 0.60
        and spread <= cell_size * 0.30
    )
    return acceptable, bias, spread


def verify_saved_calibration(cap, landmarker, window_name, timestamp_ms, ui_state):

    try:
        calibration = np.load(OUTPUT_FILE, allow_pickle=False)
        with open(POSE_CORRECTION_FILE, "r", encoding="utf-8") as profile_file:
            pose_profile = json.load(profile_file)
        if calibration.shape not in ((len(TARGETS), 16), (len(TARGETS), 20)):
            raise ValueError("Saved profile uses an older calibration format.")

        neutral_yaw = float(pose_profile["neutral_yaw"])
        neutral_pitch = float(pose_profile["neutral_pitch"])
        measurements = calibration[:, 2:4]
        targets = calibration[:, :2]
        pose_offsets = np.column_stack((
            angle_difference(calibration[:, 14], neutral_yaw),
            angle_difference(calibration[:, 15], neutral_pitch)
        ))
        extra_features = calibration[:, 16:20] if calibration.shape[1] == 20 else None
        model, _ = select_gaze_model(
            measurements,
            targets,
            pose_offsets,
            (SCREEN_WIDTH, SCREEN_HEIGHT),
            get_board_target_geometry()[3],
            extra_features
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Saved profile cannot be reused: {error}")
        return False, timestamp_ms, False

    eye_thresholds = np.asarray(
        pose_profile.get("eye_close_threshold", [0.11, 0.11]),
        dtype=float
    )
    if eye_thresholds.shape != (2,):
        return False, timestamp_ms, False

    target_indices = (7, 14)
    target_errors = []
    target_names = ("center", "opposite corner")
    settle_seconds = 1.0
    record_seconds = 2.5

    for target_index, target_name in zip(target_indices, target_names):
        target = TARGETS[target_index]
        target_pixels = np.array([
            target[1] * SCREEN_WIDTH,
            target[2] * SCREEN_HEIGHT
        ])
        start_time = time.monotonic()
        errors = []

        while time.monotonic() - start_time < settle_seconds + record_seconds:
            elapsed = time.monotonic() - start_time
            frame, landmarks, timestamp_ms = read_camera_result(
                cap,
                landmarker,
                timestamp_ms
            )
            quality_message = get_camera_quality_message(frame, landmarks)
            measurements = None
            pose = None

            if frame is not None and landmarks is not None and quality_message is None:
                frame_height, frame_width = frame.shape[:2]
                eye_data = get_eye_measurements(landmarks, frame_width, frame_height)
                ratios = get_eye_ratios(landmarks)
                pose = get_head_pose(landmarks, frame_width, frame_height)
                if (
                    eye_data is not None
                    and ratios is not None
                    and np.all(np.asarray(ratios) >= eye_thresholds)
                    and pose is not None
                ):
                    measurements = eye_data[2]
                    if elapsed >= settle_seconds:
                        pose_offsets = np.array([
                            angle_difference(pose[0], neutral_yaw),
                            angle_difference(pose[1], neutral_pitch)
                        ])
                        live_extra = get_vertical_eye_features(landmarks)
                        prediction = predict_model(model, measurements, pose_offsets, live_extra)
                        pixel_position = prediction * np.array([
                            SCREEN_WIDTH,
                            SCREEN_HEIGHT
                        ])
                        errors.append(target_pixels - pixel_position)

            if quality_message is not None:
                status = quality_message
            elif elapsed < settle_seconds:
                status = f"Hold at {target_name}; settling"
            else:
                status = f"Checking saved gaze fit: {len(errors)} samples"

            screen = draw_stage_screen(
                "SAVED PROFILE VERIFICATION",
                f"Look at the board {target_name}, then keep your head still.",
                status,
                min(1.0, elapsed / (settle_seconds + record_seconds)),
                frame,
                landmarks,
                target[1:]
            )
            cv2.imshow(window_name, screen)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
                return False, timestamp_ms, True

        if len(errors) < MIN_SAMPLES:
            print(f"Saved profile verification failed at {target_name}: too few samples.")
            return False, timestamp_ms, False
        target_errors.append(np.median(np.asarray(errors), axis=0))

    _, _, _, cell_size = get_board_target_geometry()
    valid, bias, spread = assess_verification(target_errors, cell_size)
    if not valid:
        print(
            f"Saved profile verification failed: bias={np.linalg.norm(bias):.0f}px, "
            f"inconsistency={spread:.0f}px. Starting full calibration."
        )
        return False, timestamp_ms, False

    pose_profile["gaze_bias_px"] = bias.tolist()
    with open(POSE_CORRECTION_FILE, "w", encoding="utf-8") as profile_file:
        json.dump(pose_profile, profile_file, indent=2)
    print(
        f"Saved profile verified. Bias updated by "
        f"({bias[0]:.0f}, {bias[1]:.0f}) px."
    )
    return True, timestamp_ms, False

# ==========================================
# MAIN CALIBRATION
# ==========================================

def main():

    if not os.path.exists(MODEL_PATH):

        print("ERROR: face_landmarker.task not found.")
        return False

    print("Loading MediaPipe model...")

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=RunningMode.VIDEO,
        num_faces=1
    )

    cap = LatestFrameCamera(0, 1280, 720)

    if not cap.isOpened():

        print("ERROR: Could not open webcam.")
        return False

    window_name = "Eye-Controlled XO Calibration"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.setWindowProperty(
        window_name,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    ui_state = {
        "start_rect": (70, SCREEN_HEIGHT - 245, 330, 68),
        "reuse_rect": (420, SCREEN_HEIGHT - 245, 330, 68),
        "reuse_available": os.path.exists(OUTPUT_FILE) and os.path.exists(POSE_CORRECTION_FILE),
        "mode": "full",
        "start": False,
        "quit": False
    }
    cv2.setMouseCallback(
        window_name,
        handle_calibration_click,
        ui_state
    )

    print("Calibration window ready. Press SPACE to start or Q to quit.")

    calibration_data = []
    pose_correction = None

    timestamp_ms = 0

    try:

        with FaceLandmarker.create_from_options(options) as landmarker:

            start_result = wait_for_start(
                cap,
                landmarker,
                window_name,
                ui_state
            )
            if start_result is None:
                print("Calibration cancelled before start.")
                return False

            timestamp_ms, start_mode = start_result

            if start_mode == "reuse":
                verified, timestamp_ms, cancelled = verify_saved_calibration(
                    cap,
                    landmarker,
                    window_name,
                    timestamp_ms,
                    ui_state
                )
                if cancelled:
                    print("Profile verification cancelled.")
                    return False
                if verified:
                    print("Reusing the verified personal calibration.")
                    return True
                print("Falling back to full recalibration.")

            eye_check_result = run_eye_check_stage(
                cap,
                landmarker,
                window_name,
                timestamp_ms,
                ui_state
            )
            if eye_check_result is None:
                print("Eye and iris check did not complete.")
                return False
            timestamp_ms, eye_open_baselines, eye_close_thresholds = eye_check_result

            timestamp_ms, neutral_yaw, neutral_pitch = collect_neutral_pose(
                cap,
                landmarker,
                window_name,
                timestamp_ms,
                ui_state
            )
            if timestamp_ms is None:
                print("Neutral head pose stage did not complete.")
                return False

            # ==================================
            # DENSE BOARD-CENTER GAZE TARGETS
            # ==================================

            target_index = 0
            target_attempts = {}

            while target_index < len(TARGETS):

                name, target_x, target_y = TARGETS[target_index]
                attempt = target_attempts.get(target_index, 0) + 1
                target_attempts[target_index] = attempt

                print()
                print("======================================")
                print(f"TARGET {target_index + 1}/{len(TARGETS)}: {name}")
                print("======================================")

                samples = []

                target_start = time.monotonic()

                total_duration = (
                    SETTLE_SECONDS + RECORD_SECONDS
                )

                while True:

                    elapsed = time.monotonic() - target_start

                    if elapsed >= total_duration:
                        break

                    frame, face, timestamp_ms = read_camera_result(
                        cap,
                        landmarker,
                        timestamp_ms
                    )

                    measurements = None
                    ratios = None
                    pose = None
                    quality_message = get_camera_quality_message(frame, face)
                    if frame is not None and face is not None:
                        frame_height, frame_width = frame.shape[:2]
                        measurements = get_eye_measurements(
                            face,
                            frame_width,
                            frame_height
                        )
                        ratios = get_eye_ratios(face)
                        pose = get_head_pose(face, frame_width, frame_height)

                    if elapsed < SETTLE_SECONDS:
                        status = f"Get ready: {SETTLE_SECONDS - elapsed:.1f}s"
                        progress = 0.0
                    else:
                        recording_elapsed = elapsed - SETTLE_SECONDS
                        progress = recording_elapsed / RECORD_SECONDS

                        if quality_message is not None:
                            status = quality_message
                        elif measurements is None:
                            status = f"Face/eyes not tracked | valid: {len(samples)}"
                        elif ratios is None or any(
                            ratios[index] < eye_close_thresholds[index]
                            for index in range(2)
                        ):
                            status = f"Blink ignored | valid: {len(samples)}"
                        elif pose is None or (
                            abs(angle_difference(pose[0], neutral_yaw)) > HEAD_STILL_TOLERANCE
                            or abs(angle_difference(pose[1], neutral_pitch)) > HEAD_STILL_TOLERANCE
                        ):
                            status = f"Keep head still | valid: {len(samples)}"
                        else:
                            status = f"Recording stable frames | valid: {len(samples)}"
                            left, right, average = measurements
                            vertical_features = get_vertical_eye_features(face)
                            if vertical_features is None:
                                continue
                            samples.append([
                                left[0],
                                left[1],
                                right[0],
                                right[1],
                                average[0],
                                average[1],
                                pose[0],
                                pose[1],
                                *vertical_features
                            ])

                    if attempt > 1:
                        status = f"Attempt {attempt}/{MAX_TARGET_ATTEMPTS}: {status}"

                    screen = draw_stage_screen(
                        f"STEP 3 OF 6  |  TARGET {target_index + 1}/{len(TARGETS)}: {name.upper()}",
                        "Look at the target using only your eyes. Keep your head facing forward.",
                        status,
                        progress,
                        frame,
                        face,
                        (target_x, target_y)
                    )

                    cv2.imshow(window_name, screen)

                    key = cv2.waitKey(1) & 0xFF

                    if key in (ord("q"), ord("Q"), 27) or ui_state["quit"]:
                        print("Calibration cancelled.")
                        return False

                # ==================================
                # CHECK SAMPLES
                # ==================================

                accepted, quality = target_sample_policy(len(samples), attempt)
                if not accepted:
                    message = (
                        f"Only {len(samples)} valid samples on attempt {attempt}/{MAX_TARGET_ATTEMPTS}."
                    )
                    if attempt >= MAX_TARGET_ATTEMPTS:
                        print(message + " Calibration stopped: not enough stable samples.")
                        return False
                    print(message + " Repeating this target.")
                    continue

                if quality != "preferred":
                    print(f"Target accepted with {quality}: {len(samples)} samples.")

                samples = np.array(samples)
                samples = filter_calibration_outliers(samples)

                accepted, quality = target_sample_policy(len(samples), attempt)
                if not accepted:
                    message = (
                        f"Only {len(samples)} stable inlier samples on attempt {attempt}/{MAX_TARGET_ATTEMPTS}."
                    )
                    if attempt >= MAX_TARGET_ATTEMPTS:
                        print(message + " Calibration stopped: not enough stable samples.")
                        return False
                    print(message + " Repeating this target.")
                    continue

                if quality != "preferred":
                    print(f"Target accepted with {quality}: {len(samples)} stable samples.")

                # Columns:
                # 0 left X
                # 1 left Y
                # 2 right X
                # 3 right Y
                # 4 average X
                # 5 average Y

                left_x_mean = np.median(samples[:, 0])
                left_y_mean = np.median(samples[:, 1])

                right_x_mean = np.median(samples[:, 2])
                right_y_mean = np.median(samples[:, 3])

                average_x_mean = np.median(samples[:, 4])
                average_y_mean = np.median(samples[:, 5])
                average_yaw = circular_mean_angle(samples[:, 6])
                average_pitch = circular_mean_angle(samples[:, 7])

                average_x_std = np.std(samples[:, 4])
                average_y_std = np.std(samples[:, 5])

                left_x_std = np.std(samples[:, 0])
                left_y_std = np.std(samples[:, 1])

                right_x_std = np.std(samples[:, 2])
                right_y_std = np.std(samples[:, 3])
                extra_features = np.median(samples[:, 8:12], axis=0)

                # Calibration row format:
                # target_x, target_y,
                # average_x, average_y,
                # left_x, left_y,
                # right_x, right_y,
                # average_std_x, average_std_y,
                # left_std_x, left_std_y,
                # right_std_x, right_std_y, yaw, pitch

                calibration_data.append([
                    target_x,
                    target_y,
                    average_x_mean,
                    average_y_mean,
                    left_x_mean,
                    left_y_mean,
                    right_x_mean,
                    right_y_mean,
                    average_x_std,
                    average_y_std,
                    left_x_std,
                    left_y_std,
                    right_x_std,
                    right_y_std,
                    average_yaw,
                    average_pitch,
                    *extra_features
                ])

                print(f"Collected {len(samples)} samples.")

                print(
                    f"Average X: {average_x_mean:.5f} | "
                    f"Average Y: {average_y_mean:.5f}"
                )

                print(
                    f"Variation X: {average_x_std:.5f} | "
                    f"Variation Y: {average_y_std:.5f}"
                )

                target_index += 1

            calibration_array = np.asarray(calibration_data, dtype=np.float64)
            gaze_features = np.column_stack((
                np.ones(len(calibration_array)),
                calibration_array[:, 2:4]
            ))
            gaze_coefficients, _, gaze_rank, _ = np.linalg.lstsq(
                gaze_features,
                calibration_array[:, :2],
                rcond=None
            )
            if gaze_rank < 3:
                print("Gaze targets did not produce a stable mapping.")
                return False

            (
                transition_response,
                transition_sample_count,
                transition_responses,
                timestamp_ms,
                cancelled
            ) = collect_transition_test(
                cap,
                landmarker,
                window_name,
                timestamp_ms,
                gaze_coefficients,
                eye_close_thresholds,
                ui_state
            )
            if cancelled:
                print("Calibration cancelled during the gaze movement test.")
                return False
            if transition_response is None:
                print("Movement response was not measurable; continuing with adaptive filtering.")
            else:
                print(
                    f"Median gaze transition response: "
                    f"{transition_response * 1000:.0f} ms "
                    f"({len(transition_responses)}/{TRANSITION_SEGMENTS} switches)."
                )

            yaw_coefficient, yaw_range, timestamp_ms, cancelled = (
                collect_pose_correction(
                    cap,
                    landmarker,
                    window_name,
                    timestamp_ms,
                    gaze_coefficients,
                    "yaw",
                    ui_state
                )
            )
            if cancelled:
                print("Calibration cancelled during yaw refinement.")
                return False
            if yaw_coefficient is None:
                yaw_coefficient = DEFAULT_YAW_COEFFICIENT
                print(
                    f"Using default yaw correction "
                    f"({yaw_coefficient:.3f} px/degree)."
                )
            else:
                print(
                    f"Personal yaw correction: "
                    f"{yaw_coefficient:.3f} px/degree "
                    f"over {yaw_range:.1f} degrees."
                )

            pitch_coefficient, pitch_range, timestamp_ms, cancelled = (
                collect_pose_correction(
                    cap,
                    landmarker,
                    window_name,
                    timestamp_ms,
                    gaze_coefficients,
                    "pitch",
                    ui_state
                )
            )
            if cancelled:
                print("Calibration cancelled during pitch refinement.")
                return False
            if pitch_coefficient is None:
                pitch_coefficient = 0.0
                print("No pitch correction applied; movement range was insufficient.")
            else:
                print(
                    f"Personal pitch correction: "
                    f"{pitch_coefficient:.3f} px/degree "
                    f"over {pitch_range:.1f} degrees."
                )

            pose_correction = {
                "yaw_coefficient": float(yaw_coefficient),
                "pitch_coefficient": float(pitch_coefficient),
                "neutral_yaw": float(neutral_yaw),
                "neutral_pitch": float(neutral_pitch),
                "yaw_range": float(yaw_range),
                "pitch_range": float(pitch_range),
                "eye_open_baseline": [float(value) for value in eye_open_baselines],
                "eye_close_threshold": [float(value) for value in eye_close_thresholds],
                "eye_reopen_threshold": [
                    float(value * (0.78 / EYE_OPEN_THRESHOLD_RATIO))
                    for value in eye_close_thresholds
                ],
                "transition_response_seconds": (
                    float(transition_response)
                    if transition_response is not None
                    else None
                ),
                "transition_response_samples": [
                    float(value) for value in transition_responses
                ],
                "transition_eye_samples": int(transition_sample_count)
            }

    finally:

        cap.release()
        cv2.destroyAllWindows()

    # ==========================================
    # SAVE CALIBRATION
    # ==========================================

    calibration_data = np.array(
        calibration_data,
        dtype=np.float64
    )

    if len(calibration_data) != len(TARGETS):

        print("Calibration incomplete. No new file saved.")
        return False

    np.save(
        OUTPUT_FILE,
        calibration_data
    )

    with open(POSE_CORRECTION_FILE, "w", encoding="utf-8") as correction_file:
        json.dump(pose_correction, correction_file, indent=2)

    print()
    print("======================================")
    print("CALIBRATION COMPLETED")
    print("======================================")

    print("Saved to:", OUTPUT_FILE)
    print("Saved head refinement to:", POSE_CORRECTION_FILE)
    print("Data shape:", calibration_data.shape)

    print()
    print("Calibration measurements:")

    for row in calibration_data:

        print(
            f"Target ({row[0]:.2f}, {row[1]:.2f}) | "
            f"Eye ({row[2]:.5f}, {row[3]:.5f}) | "
            f"STD ({row[8]:.5f}, {row[9]:.5f})"
        )

    return True

if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)