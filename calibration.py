
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import json
import sys
from pathlib import Path
from camera import LatestFrameCamera
from voice import VoiceCommands
from gaze_config import (
    DEFAULT_YAW_COEFFICIENT,
    EYE_OPEN_RATIO_MIN,
    EYE_OPEN_THRESHOLD_RATIO,
    HEAD_MODE_EXIT_CODE,
    HEAD_STILL_TOLERANCE,
    MAX_FACE_WIDTH_RATIO,
    MIN_FACE_WIDTH_RATIO,
    MIN_FRAME_BRIGHTNESS,
    MIN_TARGET_SAMPLES,
    OUTLIER_MAD_SCALE,
)
from gaze_model import predict_model, select_gaze_model
from gaze_core import (
    LEFT_EYE,
    LEFT_IRIS,
    RIGHT_EYE,
    RIGHT_IRIS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    angle_difference,
    circular_mean_angle,
    get_eye_ratios as core_get_eye_ratios,
    get_board_geometry,
    get_eye_measurements as core_get_eye_measurements,
    get_head_pose as core_get_head_pose,
)
from ui_style import (
    ACCENT_AMBER,
    ACCENT_AMBER_SOFT,
    ACCENT_CRIMSON,
    ACCENT_EMERALD,
    ACCENT_PRIMARY,
    BG_CANVAS,
    BG_SUBTLE,
    BG_SURFACE,
    BORDER_HAIRLINE,
    EYE_CONTOUR_COLOR,
    FONT,
    IRIS_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TOP_BAR_HEIGHT,
    clear_saved_calibration,
    draw_button,
    draw_controls_guide_modal,
    draw_guidance_badge,
    draw_radial_target,
    draw_readiness_row,
    draw_rounded_rect,
    draw_settings_drawer,
    draw_soft_shadow,
    draw_stepper,
    draw_top_bar,
    load_settings,
    point_in_rect,
    save_scoreboard,
    save_settings,
    DEFAULT_SCOREBOARD,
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
MAX_REALIGN_SECONDS = 20
EYE_CHECK_SECONDS = 3
NEUTRAL_SECONDS = 3
POSE_TEST_SECONDS = 7
MIN_POSE_SAMPLES = 30
MIN_YAW_RANGE = 6.0
MIN_PITCH_RANGE = 5.0

QUIT_BUTTON_RECT = (SCREEN_WIDTH - 145, 22, 115, 48)

def get_board_target_geometry():
    return get_board_geometry()


def build_board_targets():

    x1, y1, cell_width, cell_height = get_board_target_geometry()

    # One target per XO cell, in the same order as the board cells.
    return [
        (
            f"Row {row + 1}, point {column + 1}",
            (x1 + (column + 0.5) * cell_width) / SCREEN_WIDTH,
            (y1 + (row + 0.5) * cell_height) / SCREEN_HEIGHT
        )
        for row in range(3)
        for column in range(3)
    ]


TARGETS = build_board_targets()
BOARD_CENTER_TARGET = (TARGETS[4][1], TARGETS[4][2])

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


def get_camera_readiness(frame, landmarks):

    if frame is None:
        return {
            "lighting_ok": False,
            "distance_ok": False,
            "eyes_ok": False,
            "ready": False,
            "message": "Camera frame missing. Check that the webcam is connected.",
        }

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    lighting_ok = brightness >= MIN_FRAME_BRIGHTNESS

    if landmarks is None:
        return {
            "lighting_ok": lighting_ok,
            "distance_ok": False,
            "eyes_ok": False,
            "ready": False,
            "message": (
                "Room is too dark. Add a light in front of your face."
                if not lighting_ok
                else "Face not seen. Center your face in the camera view."
            ),
        }

    face_width_ratio = abs(landmarks[454].x - landmarks[234].x)
    distance_ok = MIN_FACE_WIDTH_RATIO <= face_width_ratio <= MAX_FACE_WIDTH_RATIO

    ratios = get_eye_ratios(landmarks)
    eyes_open = ratios is not None and all(ratio > EYE_OPEN_RATIO_MIN for ratio in ratios)
    measurements_ok = get_eye_measurements(landmarks, frame.shape[1], frame.shape[0]) is not None
    eyes_ok = eyes_open and measurements_ok

    if not lighting_ok:
        message = "Room is too dark. Add a light in front of your face."
    elif face_width_ratio < MIN_FACE_WIDTH_RATIO:
        message = "Face is too far away. Move closer to the webcam."
    elif face_width_ratio > MAX_FACE_WIDTH_RATIO:
        message = "Face is too close. Move back from the webcam."
    elif not eyes_open:
        message = "Eyes or irises not seen clearly. Face the camera and open both eyes."
    elif not measurements_ok:
        message = "Eye landmarks are unclear. Face the camera and adjust the lighting."
    else:
        message = None

    return {
        "lighting_ok": lighting_ok,
        "distance_ok": distance_ok,
        "eyes_ok": eyes_ok,
        "ready": lighting_ok and distance_ok and eyes_ok,
        "message": message,
    }


def get_camera_quality_message(frame, landmarks):

    return get_camera_readiness(frame, landmarks)["message"]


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


def get_head_guidance(pose, neutral_yaw, neutral_pitch):
    """Return how to get back to the neutral pose, or None when within tolerance."""
    yaw_offset = float(angle_difference(pose[0], neutral_yaw))
    pitch_offset = float(angle_difference(pose[1], neutral_pitch))
    if max(abs(yaw_offset), abs(pitch_offset)) <= HEAD_STILL_TOLERANCE:
        return None
    # The camera frame is mirrored, so positive yaw is the player's own left.
    if abs(yaw_offset) >= abs(pitch_offset):
        action = "Turn head right" if yaw_offset > 0 else "Turn head left"
        return f"{action} | {abs(yaw_offset):.0f} deg off"
    action = "Lift chin" if pitch_offset > 0 else "Lower chin"
    return f"{action} | {abs(pitch_offset):.0f} deg off"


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


def _update_dwell_from_x(x, rect, settings):
    rx, _, rw, _ = rect
    ratio = float(np.clip((x - rx) / max(rw, 1), 0.0, 1.0))
    value = round((0.35 + ratio * (1.20 - 0.35)) / 0.05) * 0.05
    settings["dwell_time"] = float(np.clip(value, 0.35, 1.20))
    save_settings(settings)


def handle_calibration_click(event, x, y, flags, state):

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

    # Handle Settings drawer interactions first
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
            save_scoreboard(dict(DEFAULT_SCOREBOARD))
            state["confirm_score"] = False
            return
        if point_in_rect(x, y, s_rects.get("reset_score_cancel")):
            state["confirm_score"] = False
            return
        if point_in_rect(x, y, s_rects.get("clear_cal")) and state.get("reuse_available"):
            state["confirm_cal"] = True
            return
        if point_in_rect(x, y, s_rects.get("clear_cal_confirm")):
            clear_saved_calibration()
            state["reuse_available"] = False
            state["confirm_cal"] = False
            return
        if point_in_rect(x, y, s_rects.get("clear_cal_cancel")):
            state["confirm_cal"] = False
            return
        # Clicking outside the drawer closes it
        if x < SCREEN_WIDTH - min(400, SCREEN_WIDTH - 32):
            state["settings_open"] = False
            state["confirm_score"] = False
            state["confirm_cal"] = False
        return

    # Handle Controls Guide modal
    if state.get("guide_open"):
        g_rects = state.get("guide_rects") or {}
        if point_in_rect(x, y, g_rects.get("close")):
            state["guide_open"] = False
            return
        return

    # Top bar buttons
    top_rects = state.get("top_rects") or {}
    if state.get("welcome_active"):
        if point_in_rect(x, y, top_rects.get("guide")):
            state["guide_open"] = True
            state["settings_open"] = False
            return
        if point_in_rect(x, y, top_rects.get("settings")):
            state["settings_open"] = True
            state["guide_open"] = False
            return
    if point_in_rect(x, y, top_rects.get("right")):
        if state.get("top_right_mode") == "voice":
            state["settings"]["voice_enabled"] = not state["settings"]["voice_enabled"]
            save_settings(state["settings"])
            state["voice_changed"] = True
        else:
            state["quit"] = True
        return

    # Calibration summary buttons
    if state.get("summary_active"):
        if point_in_rect(x, y, state.get("summary_continue_rect")):
            state["summary_choice"] = "continue"
        elif point_in_rect(x, y, state.get("summary_retry_rect")):
            state["summary_choice"] = "retry"
        return

    # Welcome screen launch buttons
    if point_in_rect(x, y, state.get("head_rect")):
        state["start"] = True
        state["mode"] = "head"
        return
    if point_in_rect(x, y, state.get("start_rect")):
        state["start"] = True
        state["mode"] = "full"
        return
    if point_in_rect(x, y, state.get("reuse_rect")):
        state["start"] = True
        state["mode"] = "reuse"
        return


def get_head_pose(landmarks, frame_width, frame_height):
    pose = core_get_head_pose(landmarks, frame_width, frame_height)
    return None if pose is None else pose[:2]


def draw_camera_preview(screen, frame, landmarks, origin, size):

    x, y = origin
    preview_width, preview_height = size

    if frame is None:
        preview = np.full(
            (preview_height, preview_width, 3),
            (42, 23, 15),
            dtype=np.uint8
        )
        msg = "Camera unavailable"
        (tw, th), _ = cv2.getTextSize(msg, FONT, 0.55, 1)
        cv2.putText(
            preview,
            msg,
            ((preview_width - tw) // 2, (preview_height + th) // 2),
            FONT,
            0.55,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
    else:
        preview = cv2.resize(frame, size)

        if landmarks:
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
                    EYE_CONTOUR_COLOR,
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
                cv2.circle(preview, center, 8, IRIS_COLOR, 2, cv2.LINE_AA)
                cv2.circle(preview, center, 3, IRIS_COLOR, -1, cv2.LINE_AA)

    radius = max(10, min(16, preview_width // 40))
    draw_soft_shadow(screen, (x, y, preview_width, preview_height), radius=radius, offset_y=5, alpha=0.07)

    # Mask the 4 corners so no square pixels poke outside the rounded border.
    mask = np.zeros((preview_height, preview_width), dtype=np.uint8)
    draw_rounded_rect(mask, (0, 0, preview_width, preview_height), radius, fill_color=255)
    roi = screen[y:y + preview_height, x:x + preview_width]
    roi[mask > 0] = preview[mask > 0]

    draw_rounded_rect(screen, (x, y, preview_width, preview_height), radius, border_color=BORDER_HAIRLINE, thickness=2)


def get_welcome_layout(screen_width=SCREEN_WIDTH, screen_height=SCREEN_HEIGHT):
    scale = float(np.clip(min(screen_width / 1280.0, screen_height / 720.0), 1.0, 2.0))
    side_margin = int(screen_width * 0.065)
    gap = max(48, int(screen_width * 0.045))
    avail_w = screen_width - 2 * side_margin - gap
    left_w = int(avail_w * 0.48)
    right_w = avail_w - left_w

    left_x = side_margin
    preview_x = left_x + left_w + gap
    preview_w = right_w
    avail_h = screen_height - TOP_BAR_HEIGHT
    preview_h = min(int(preview_w * 0.625), int(avail_h * 0.64))

    center_y = TOP_BAR_HEIGHT + avail_h // 2

    # Right column height: preview + gap + readiness row + status line
    readiness_gap = int(18 * scale)
    readiness_h = int(52 * scale)
    right_total_h = preview_h + readiness_gap + readiness_h
    preview_y = max(TOP_BAR_HEIGHT + 24, center_y - right_total_h // 2)

    # Left column metrics scaled proportionally
    eyebrow_to_h1 = int(42 * scale)
    h1_to_h2 = int(48 * scale)
    h2_to_sub1 = int(40 * scale)
    sub1_to_sub2 = int(28 * scale)
    sub2_to_head = int(38 * scale)
    head_h = int(96 * scale)
    row_gap = int(16 * scale)
    sec_h = int(84 * scale)
    sec_gap = int(16 * scale)
    hint_gap = int(32 * scale)

    left_total_h = (
        eyebrow_to_h1 + h1_to_h2 + h2_to_sub1 + sub1_to_sub2
        + sub2_to_head + head_h + row_gap + sec_h + hint_gap
    )
    eyebrow_y = max(TOP_BAR_HEIGHT + 36, center_y - left_total_h // 2)
    h1_y = eyebrow_y + eyebrow_to_h1
    h2_y = h1_y + h1_to_h2
    sub1_y = h2_y + h2_to_sub1
    sub2_y = sub1_y + sub1_to_sub2
    head_y = sub2_y + sub2_to_head
    sec_y = head_y + head_h + row_gap
    half_w = (left_w - sec_gap) // 2

    return {
        "scale": scale,
        "left_x": left_x,
        "left_w": left_w,
        "eyebrow_y": eyebrow_y,
        "h1_y": h1_y,
        "h2_y": h2_y,
        "sub1_y": sub1_y,
        "sub2_y": sub2_y,
        "hint_y": sec_y + sec_h + hint_gap,
        "head_rect": (left_x, head_y, left_w, head_h),
        "start_rect": (left_x, sec_y, half_w, sec_h),
        "reuse_rect": (left_x + half_w + sec_gap, sec_y, left_w - half_w - sec_gap, sec_h),
        "preview_origin": (preview_x, preview_y),
        "preview_size": (preview_w, preview_h),
        "readiness_y": preview_y + preview_h + readiness_gap,
        "status_y": preview_y + preview_h + readiness_gap + int(56 * max(1.0, scale * 0.90)),
    }


def draw_welcome_screen(
    frame,
    landmarks,
    status,
    button_rect,
    ready,
    reuse_rect=None,
    reuse_available=False,
    head_rect=None,
    readiness=None,
    ui_state=None,
):

    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        BG_CANVAS,
        dtype=np.uint8
    )

    settings = (ui_state or {}).get("settings", load_settings())
    top_rects = draw_top_bar(
        screen,
        show_camera_toggle=False,
        guide_open=bool((ui_state or {}).get("guide_open")),
        settings_open=bool((ui_state or {}).get("settings_open")),
        right_mode="voice",
        voice_enabled=bool(settings.get("voice_enabled", True)),
    )
    if ui_state is not None:
        ui_state["top_rects"] = top_rects
        ui_state["top_right_mode"] = "voice"

    layout = get_welcome_layout(SCREEN_WIDTH, SCREEN_HEIGHT)
    scale = layout["scale"]
    left_x = layout["left_x"]
    head_rect = head_rect if head_rect is not None else layout["head_rect"]
    button_rect = button_rect if button_rect is not None else layout["start_rect"]
    reuse_rect = reuse_rect if reuse_rect is not None else layout["reuse_rect"]

    bold_t = 2 if scale < 1.35 else 3
    ui_t = 1 if scale < 1.35 else 2

    # Left column: product intro + mode cards
    cv2.putText(
        screen,
        "Hands-free webcam Tic-Tac-Toe  /  Local tracking",
        (left_x, layout["eyebrow_y"]),
        FONT,
        0.48 * max(1.0, scale * 0.90),
        TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        screen,
        "Aim with your head or eyes,",
        (left_x, layout["h1_y"]),
        FONT,
        1.10 * max(1.0, scale * 0.92),
        TEXT_PRIMARY,
        bold_t,
        cv2.LINE_AA,
    )
    cv2.putText(
        screen,
        "blink to play.",
        (left_x, layout["h2_y"]),
        FONT,
        1.10 * max(1.0, scale * 0.92),
        TEXT_PRIMARY,
        bold_t,
        cv2.LINE_AA,
    )
    cv2.putText(
        screen,
        "Head mode skips calibration. Eye mode runs a 5-step",
        (left_x, layout["sub1_y"]),
        FONT,
        0.50 * max(1.0, scale * 0.90),
        TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        screen,
        "iris calibration (~75s) and saves your profile locally.",
        (left_x, layout["sub2_y"]),
        FONT,
        0.50 * max(1.0, scale * 0.90),
        TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )

    pad_x = int(20 * scale)
    card_radius = int(12 * max(1.0, scale * 0.9))

    if head_rect is not None:
        hx, hy, hw, hh = head_rect
        fill = ACCENT_PRIMARY if ready else BG_SUBTLE
        border = ACCENT_PRIMARY if ready else BORDER_HAIRLINE
        fg = (255, 255, 255) if ready else TEXT_MUTED
        sub_fg = (242, 236, 224) if ready else TEXT_MUTED
        draw_rounded_rect(screen, (hx, hy, hw, hh), card_radius, fill_color=fill, border_color=border, thickness=1 if ready else 2)
        head_label = "Head mode (Recommended)" if ready else "Center face to start"
        title_scale = 0.68 * max(1.0, scale * 0.90)
        desc_scale = 0.46 * max(1.0, scale * 0.88)
        hint_scale = 0.45 * max(1.0, scale * 0.88)
        cv2.putText(screen, head_label, (hx + pad_x, hy + int(hh * 0.44)), FONT, title_scale, fg, 2, cv2.LINE_AA)
        cv2.putText(screen, "Turn your head to aim  /  No calibration", (hx + pad_x, hy + int(hh * 0.74)), FONT, desc_scale, sub_fg, 1, cv2.LINE_AA)
        key_txt = "Press H"
        (kw, kh), _ = cv2.getTextSize(key_txt, FONT, hint_scale, 1)
        cv2.putText(screen, key_txt, (hx + hw - pad_x - kw, hy + (hh + kh) // 2), FONT, hint_scale, sub_fg, 1, cv2.LINE_AA)

    x, y, width, height = button_rect
    fill = BG_SURFACE if ready else BG_SUBTLE
    border = BORDER_HAIRLINE
    fg = TEXT_PRIMARY if ready else TEXT_MUTED
    sub_fg = TEXT_SECONDARY if ready else TEXT_MUTED
    sec_title_scale = 0.60 * max(1.0, scale * 0.90)
    sec_desc_scale = 0.40 * max(1.0, scale * 0.90)
    sec_key_scale = 0.42 * max(1.0, scale * 0.88)
    draw_rounded_rect(screen, (x, y, width, height), card_radius, fill_color=fill, border_color=border, thickness=1 if ready else 2)
    cv2.putText(screen, "Eye mode", (x + pad_x, y + int(height * 0.43)), FONT, sec_title_scale, fg, ui_t, cv2.LINE_AA)
    cv2.putText(screen, "5-step calibration (~75s)", (x + pad_x, y + int(height * 0.74)), FONT, sec_desc_scale, sub_fg, 1, cv2.LINE_AA)
    (sp_w, _), _ = cv2.getTextSize("Space", FONT, sec_key_scale, 1)
    cv2.putText(screen, "Space", (x + width - pad_x - sp_w, y + int(height * 0.43)), FONT, sec_key_scale, sub_fg, 1, cv2.LINE_AA)

    if reuse_rect is not None:
        rx, ry, rw, rh = reuse_rect
        r_active = ready and reuse_available
        r_fill = BG_SURFACE if r_active else BG_SUBTLE
        r_fg = TEXT_PRIMARY if r_active else TEXT_MUTED
        r_sub = TEXT_SECONDARY if r_active else TEXT_MUTED
        draw_rounded_rect(screen, (rx, ry, rw, rh), card_radius, fill_color=r_fill, border_color=BORDER_HAIRLINE, thickness=1 if r_active else 2)
        cv2.putText(screen, "Reuse profile", (rx + pad_x, ry + int(rh * 0.43)), FONT, sec_title_scale, r_fg, ui_t, cv2.LINE_AA)
        cv2.putText(
            screen,
            "Quick 2-point check" if reuse_available else "No saved profile",
            (rx + pad_x, ry + int(rh * 0.74)),
            FONT,
            sec_desc_scale,
            r_sub,
            1,
            cv2.LINE_AA,
        )
        if reuse_available:
            (vw, _), _ = cv2.getTextSize("V", FONT, sec_key_scale, 1)
            cv2.putText(screen, "V", (rx + rw - pad_x - vw, ry + int(rh * 0.43)), FONT, sec_key_scale, r_sub, 1, cv2.LINE_AA)

    cv2.putText(
        screen,
        'Click a mode, press its key, or say "head" / "eyes".',
        (left_x, layout["hint_y"]),
        FONT,
        0.46 * max(1.0, scale * 0.88),
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    # Right column: live camera preview + readiness checklist
    preview_x, preview_y = layout["preview_origin"]
    preview_w, preview_h = layout["preview_size"]
    draw_camera_preview(screen, frame, landmarks, (preview_x, preview_y), (preview_w, preview_h))

    if readiness is None:
        readiness = {
            "lighting_ok": ready,
            "distance_ok": ready,
            "eyes_ok": ready,
        }
    draw_readiness_row(screen, (preview_x, layout["readiness_y"]), preview_w, readiness, scale=scale)
    status_color = ACCENT_EMERALD if ready else TEXT_SECONDARY
    cv2.putText(
        screen,
        status,
        (preview_x, layout["status_y"]),
        FONT,
        0.46 * max(1.0, scale * 0.88),
        status_color,
        1,
        cv2.LINE_AA,
    )

    if ui_state is not None:
        if ui_state.get("settings_open"):
            ui_state["settings_rects"] = draw_settings_drawer(
                screen,
                settings,
                reuse_available,
                confirm_score=bool(ui_state.get("confirm_score")),
                confirm_cal=bool(ui_state.get("confirm_cal")),
            )
        elif ui_state.get("guide_open"):
            ui_state["guide_rects"] = draw_controls_guide_modal(screen)

    return screen


def _infer_step_number(title):
    for number in range(1, 6):
        if title.startswith(f"STEP {number}"):
            return number
    return 0


def draw_stage_screen(
    title,
    instruction,
    status,
    progress,
    frame,
    landmarks,
    target=None,
    guidance=None,
    ui_state=None,
):

    screen = np.full(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        BG_CANVAS,
        dtype=np.uint8
    )

    top_rects = draw_top_bar(
        screen,
        show_camera_toggle=False,
        right_mode="quit",
    )
    if ui_state is not None:
        ui_state["top_rects"] = top_rects
        ui_state["top_right_mode"] = "quit"

    step_num = _infer_step_number(title)
    draw_stepper(screen, step_num)

    # Centered clean title / instruction / status
    meta_y = TOP_BAR_HEIGHT + (68 if step_num > 0 else 44)
    (tw, _), _ = cv2.getTextSize(title, FONT, 0.72, 2)
    cv2.putText(screen, title, ((SCREEN_WIDTH - tw) // 2, meta_y), FONT, 0.72, TEXT_PRIMARY, 2, cv2.LINE_AA)

    (iw, _), _ = cv2.getTextSize(instruction, FONT, 0.50, 1)
    cv2.putText(screen, instruction, ((SCREEN_WIDTH - iw) // 2, meta_y + 30), FONT, 0.50, TEXT_SECONDARY, 1, cv2.LINE_AA)

    warn = any(word in status.lower() for word in ("dark", "far", "close", "not seen", "not tracked", "ignored", "turn ", "lift ", "lower ", "unavailable"))
    (sw, _), _ = cv2.getTextSize(status, FONT, 0.46, 1)
    cv2.putText(
        screen,
        status,
        ((SCREEN_WIDTH - sw) // 2, meta_y + 56),
        FONT,
        0.46,
        ACCENT_AMBER if warn else ACCENT_EMERALD,
        1,
        cv2.LINE_AA,
    )

    if target is not None:
        tx = int(target[0] * SCREEN_WIDTH)
        ty = int(target[1] * SCREEN_HEIGHT)
        draw_radial_target(screen, tx, ty, progress=progress, warn=warn)
        if guidance is not None:
            draw_guidance_badge(screen, guidance, tx, ty, target[1])

    preview_w = min(340, SCREEN_WIDTH // 4)
    preview_h = int(preview_w * 0.5625)
    if target is not None:
        preview_x = 28 if target[0] >= 0.5 else SCREEN_WIDTH - preview_w - 28
        preview_y = TOP_BAR_HEIGHT + 52 if target[1] >= 0.5 else SCREEN_HEIGHT - preview_h - 28
    else:
        preview_x = SCREEN_WIDTH - preview_w - 28
        preview_y = SCREEN_HEIGHT - preview_h - 28

    draw_camera_preview(
        screen,
        frame,
        landmarks,
        (preview_x, preview_y),
        (preview_w, preview_h)
    )
    return screen


def show_calibration_summary(window_name, ui_state, model, target_count):
    cell_error_pct = float(model["loo_cell_error"] * 100.0)
    rmse_x = int(round(float(model["loo_rmse_px"][0])))
    rmse_y = int(round(float(model["loo_rmse_px"][1])))
    warn = cell_error_pct > 45.0

    cw, ch = 540, 320
    cx = (SCREEN_WIDTH - cw) // 2
    cy = (SCREEN_HEIGHT - ch) // 2 + 12
    continue_rect = (cx + 32, cy + ch - 76, 280, 46)
    retry_rect = (cx + 328, cy + ch - 76, 180, 46)

    ui_state["summary_active"] = True
    ui_state["summary_choice"] = None
    ui_state["summary_continue_rect"] = continue_rect
    ui_state["summary_retry_rect"] = retry_rect

    try:
        while True:
            screen = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), BG_CANVAS, dtype=np.uint8)
            ui_state["top_rects"] = draw_top_bar(screen, show_camera_toggle=False, right_mode="quit")
            ui_state["top_right_mode"] = "quit"

            draw_soft_shadow(screen, (cx, cy, cw, ch), radius=16, offset_y=6, alpha=0.07)
            draw_rounded_rect(screen, (cx, cy, cw, ch), 16, fill_color=BG_SURFACE, border_color=BORDER_HAIRLINE, thickness=1)

            cv2.putText(screen, "Eye calibration saved", (cx + 32, cy + 48), FONT, 0.78, TEXT_PRIMARY, 2, cv2.LINE_AA)
            lead = (
                "Error is high relative to a square. Check lighting or recalibrate."
                if warn
                else "Saved locally for reuse next time you launch Eye mode."
            )
            cv2.putText(screen, lead, (cx + 32, cy + 82), FONT, 0.44, TEXT_SECONDARY, 1, cv2.LINE_AA)

            cv2.line(screen, (cx + 32, cy + 108), (cx + cw - 32, cy + 108), BORDER_HAIRLINE, 1)
            cols = (
                ("Est. cell error", f"{cell_error_pct:.1f}%", ACCENT_AMBER if warn else ACCENT_EMERALD),
                ("RMSE X / Y", f"{rmse_x}/{rmse_y}px", TEXT_PRIMARY),
                ("Targets", str(target_count), TEXT_PRIMARY),
            )
            for idx, (label, val, col) in enumerate(cols):
                mx = cx + 32 + idx * 165
                cv2.putText(screen, label, (mx, cy + 146), FONT, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
                cv2.putText(screen, val, (mx, cy + 184), FONT, 0.78, col, 2, cv2.LINE_AA)
            cv2.line(screen, (cx + 32, cy + 214), (cx + cw - 32, cy + 214), BORDER_HAIRLINE, 1)

            draw_button(screen, continue_rect, "Continue to difficulty", variant="primary", scale=0.49)
            draw_button(screen, retry_rect, "Recalibrate", scale=0.49)

            cv2.imshow(window_name, screen)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or ui_state.get("quit"):
                return "quit"
            if key in (13, ord(" ")) or ui_state.get("summary_choice") == "continue":
                return "continue"
            if key in (ord("r"), ord("R")) or ui_state.get("summary_choice") == "retry":
                return "retry"
    finally:
        ui_state["summary_active"] = False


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


def wait_for_start(cap, landmarker, window_name, ui_state, voice):

    button_rect = ui_state["start_rect"]
    reuse_rect = ui_state.get("reuse_rect")
    reuse_available = ui_state.get("reuse_available", False)
    ui_state["welcome_active"] = True

    timestamp_ms = 0
    try:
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

        readiness = get_camera_readiness(frame, landmarks)
        ready = readiness["ready"]
        status = readiness["message"] or "Eyes and irises detected. Ready to start."
        reuse_available = ui_state.get("reuse_available", False)

        if ui_state.get("voice_changed"):
            ui_state["voice_changed"] = False
            voice.close()
            voice = VoiceCommands(enabled=bool(ui_state["settings"].get("voice_enabled", True)))

        screen = draw_welcome_screen(
            frame,
            landmarks,
            status,
            button_rect,
            ready,
            reuse_rect,
            reuse_available,
            ui_state.get("head_rect"),
            readiness=readiness,
            ui_state=ui_state,
        )
        cv2.imshow(window_name, screen)
        key = cv2.waitKey(1) & 0xFF
        command = voice.poll()

        if key == 27 and (ui_state.get("settings_open") or ui_state.get("guide_open")):
            ui_state["settings_open"] = False
            ui_state["guide_open"] = False
            ui_state["confirm_score"] = False
            ui_state["confirm_cal"] = False
            continue

        if key in (ord("q"), ord("Q"), 27) or ui_state["quit"] or command == "quit":
            return None

        if ui_state.get("settings_open") or ui_state.get("guide_open"):
            ui_state["start"] = False
            continue

        if key in (ord(" "), ord("f"), ord("F")) or command == "eyes":
            ui_state["start"] = False
            ui_state["mode"] = "full"
            if ready:
                return timestamp_ms, "full"
            print("Start is available when both eyes and irises are visible.")

        if key in (ord("h"), ord("H")) or command == "head":
            ui_state["start"] = True
            ui_state["mode"] = "head"

        if key in (ord("v"), ord("V")) and reuse_available:
            ui_state["start"] = True
            ui_state["mode"] = "reuse"

        if ui_state["start"]:
            ui_state["start"] = False
            if ready:
                return timestamp_ms, ui_state.get("mode", "full")
            print("Start is available when both eyes and irises are visible.")
    finally:
        ui_state["welcome_active"] = False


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
            "STEP 1 OF 5  |  EYE AND IRIS CHECK",
            "Look at the center mark. Keep both eyes open and your head still.",
            status,
            progress,
            frame,
            landmarks,
            BOARD_CENTER_TARGET,
            ui_state=ui_state,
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
            "STEP 2 OF 5  |  NEUTRAL HEAD POSE",
            "Look at the center mark. Face forward and sit comfortably.",
            status,
            min(1.0, elapsed / NEUTRAL_SECONDS),
            frame,
            landmarks,
            BOARD_CENTER_TARGET,
            ui_state=ui_state,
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


def collect_pose_correction(
    cap,
    landmarker,
    window_name,
    timestamp_ms,
    gaze_model,
    movement,
    ui_state
):

    if movement == "yaw":
        title = "STEP 4 OF 5  |  HEAD LEFT AND RIGHT"
        instruction = "Keep eyes on center. Slowly turn your head left and right."
        pose_column = 0
        gaze_column = 2
        minimum_range = MIN_YAW_RANGE
    else:
        title = "STEP 5 OF 5  |  HEAD UP AND DOWN"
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
                    gaze = predict_model(
                        gaze_model,
                        measurements[2]
                    )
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
                BOARD_CENTER_TARGET,
                ui_state=ui_state,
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


def fit_gaze_model(calibration):
    """Fit the same model the game uses."""
    model, _ = select_gaze_model(
        calibration[:, 2:4],
        calibration[:, :2],
        (SCREEN_WIDTH, SCREEN_HEIGHT),
        get_board_target_geometry()[3]
    )
    return model


def verify_saved_calibration(cap, landmarker, window_name, timestamp_ms, ui_state):

    try:
        calibration = np.load(OUTPUT_FILE, allow_pickle=False)
        with open(POSE_CORRECTION_FILE, "r", encoding="utf-8") as profile_file:
            pose_profile = json.load(profile_file)
        if calibration.shape != (len(TARGETS), 16):
            raise ValueError("Saved profile uses an older calibration format.")
        if not np.allclose(calibration[:, :2], [target[1:] for target in TARGETS]):
            raise ValueError("Saved profile was made for a different board layout.")

        neutral_yaw = float(pose_profile["neutral_yaw"])
        neutral_pitch = float(pose_profile["neutral_pitch"])
        head_coefficients = np.array([
            float(pose_profile["yaw_coefficient"]),
            float(pose_profile["pitch_coefficient"])
        ])
        model = fit_gaze_model(calibration)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Saved profile cannot be reused: {error}")
        return False, timestamp_ms, False

    eye_thresholds = np.asarray(
        pose_profile.get("eye_close_threshold", [0.11, 0.11]),
        dtype=float
    )
    if eye_thresholds.shape != (2,):
        return False, timestamp_ms, False

    target_indices = (4, 8)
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
                        prediction = predict_model(model, measurements)
                        pixel_position = prediction * np.array([
                            SCREEN_WIDTH,
                            SCREEN_HEIGHT
                        ]) - head_coefficients * pose_offsets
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
                target[1:],
                ui_state=ui_state,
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

    layout = get_welcome_layout(SCREEN_WIDTH, SCREEN_HEIGHT)
    saved_settings = load_settings()
    if "--no-voice" in sys.argv:
        saved_settings["voice_enabled"] = False
    ui_state = {
        "head_rect": layout["head_rect"],
        "start_rect": layout["start_rect"],
        "reuse_rect": layout["reuse_rect"],
        "reuse_available": os.path.exists(OUTPUT_FILE) and os.path.exists(POSE_CORRECTION_FILE),
        "mode": "full",
        "start": False,
        "quit": False,
        "settings": saved_settings,
        "settings_open": False,
        "guide_open": False,
        "confirm_score": False,
        "confirm_cal": False,
        "dragging_slider": False,
        "voice_changed": False,
    }
    cv2.setMouseCallback(
        window_name,
        handle_calibration_click,
        ui_state
    )

    print("Start screen ready. H: head mode, SPACE: eye mode, Q: quit.")

    calibration_data = []
    pose_correction = None

    timestamp_ms = 0

    try:

        with FaceLandmarker.create_from_options(options) as landmarker:

            # Voice is only used on the start screen; the game listens again itself.
            voice = VoiceCommands(enabled=bool(saved_settings.get("voice_enabled", True)) and "--no-voice" not in sys.argv)
            try:
                start_result = wait_for_start(
                    cap,
                    landmarker,
                    window_name,
                    ui_state,
                    voice
                )
            finally:
                voice.close()
            if start_result is None:
                print("Calibration cancelled before start.")
                return False

            timestamp_ms, start_mode = start_result

            if start_mode == "head":
                print("Head mode selected.")
                return "head"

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
                rejections = {}

                target_start = time.monotonic()
                realign_deadline = target_start + MAX_REALIGN_SECONDS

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

                    guidance = None
                    if pose is not None:
                        guidance = get_head_guidance(pose, neutral_yaw, neutral_pitch)

                    if elapsed < SETTLE_SECONDS:
                        status = f"Get ready: {SETTLE_SECONDS - elapsed:.1f}s"
                        progress = 0.0
                        if guidance is not None and time.monotonic() < realign_deadline:
                            # Wait for the head to return instead of wasting an attempt.
                            target_start = time.monotonic()
                            status = guidance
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
                        elif pose is None or guidance is not None:
                            status = f"{guidance or 'Head pose unavailable'} | valid: {len(samples)}"
                        else:
                            status = f"Recording stable frames | valid: {len(samples)}"
                            left, right, average = measurements
                            samples.append([
                                left[0],
                                left[1],
                                right[0],
                                right[1],
                                average[0],
                                average[1],
                                pose[0],
                                pose[1]
                            ])

                        if not status.startswith("Recording"):
                            reason = status.split(" | ")[0]
                            rejections[reason] = rejections.get(reason, 0) + 1

                    if attempt > 1:
                        status = f"Attempt {attempt}/{MAX_TARGET_ATTEMPTS}: {status}"

                    screen = draw_stage_screen(
                        f"STEP 3 OF 5  |  TARGET {target_index + 1}/{len(TARGETS)}: {name}",
                        "Look at the target using only your eyes. Keep your head facing forward.",
                        status,
                        progress,
                        frame,
                        face,
                        (target_x, target_y),
                        guidance=guidance.split(" | ")[0] if guidance is not None else None,
                        ui_state=ui_state,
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
                        f" Rejected frames: {rejections}."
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
                    average_pitch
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
            _, _, gaze_rank, _ = np.linalg.lstsq(
                gaze_features,
                calibration_array[:, :2],
                rcond=None
            )
            if gaze_rank < 3:
                print("Gaze targets did not produce a stable mapping.")
                return False
            gaze_model = fit_gaze_model(calibration_array)

            yaw_coefficient, yaw_range, timestamp_ms, cancelled = (
                collect_pose_correction(
                    cap,
                    landmarker,
                    window_name,
                    timestamp_ms,
                    gaze_model,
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
                    gaze_model,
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
                ]
            }

            cap.release()
            # Keep the fullscreen window and mouse callback alive for the summary card.
            calibration_array = np.array(
                calibration_data,
                dtype=np.float64
            )
            if len(calibration_array) != len(TARGETS):
                print("Calibration incomplete. No new file saved.")
                return False

            np.save(
                OUTPUT_FILE,
                calibration_array
            )

            with open(POSE_CORRECTION_FILE, "w", encoding="utf-8") as correction_file:
                json.dump(pose_correction, correction_file, indent=2)

            print()
            print("======================================")
            print("CALIBRATION COMPLETED")
            print("======================================")

            print("Saved to:", OUTPUT_FILE)
            print("Saved head refinement to:", POSE_CORRECTION_FILE)
            print("Data shape:", calibration_array.shape)

            print()
            print("Calibration measurements:")

            for row in calibration_array:
                print(
                    f"Target ({row[0]:.2f}, {row[1]:.2f}) | "
                    f"Eye ({row[2]:.5f}, {row[3]:.5f}) | "
                    f"STD ({row[8]:.5f}, {row[9]:.5f})"
                )

            summary_choice = show_calibration_summary(
                window_name,
                ui_state,
                fit_gaze_model(calibration_array),
                len(calibration_array),
            )

    finally:

        cap.release()
        cv2.destroyAllWindows()

    if summary_choice == "quit":
        return False
    if summary_choice == "retry":
        return main()

    return True

if __name__ == "__main__":
    outcome = main()
    if outcome == "head":
        raise SystemExit(HEAD_MODE_EXIT_CODE)
    raise SystemExit(0 if outcome else 1)
