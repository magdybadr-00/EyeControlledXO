"""Shared clean light studio UI helpers, theme tokens, and local preferences
for Eye-Controlled XO (pure OpenCV + NumPy, no extra dependencies).
"""

import json
import threading
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = PROJECT_DIR / "user_settings.json"
SCOREBOARD_FILE = PROJECT_DIR / "user_scoreboard.json"
CALIBRATION_FILE = PROJECT_DIR / "user_calibration.npy"
POSE_CORRECTION_FILE = PROJECT_DIR / "user_pose_correction.json"

# ==========================================
# CLEAN LIGHT STUDIO PALETTE (OpenCV BGR)
# ==========================================
BG_CANVAS = (250, 248, 246)          # #F6F8FA
BG_SURFACE = (255, 255, 255)         # #FFFFFF
BG_SUBTLE = (246, 242, 238)          # #EEF2F6
BORDER_HAIRLINE = (234, 227, 220)    # #DCE3EA
BORDER_STRONG = (216, 205, 195)      # #C3CDD8

TEXT_PRIMARY = (42, 32, 22)          # #16202A
TEXT_SECONDARY = (115, 98, 82)       # #526273
TEXT_MUTED = (141, 124, 108)         # #6C7C8D

ACCENT_PRIMARY = (235, 99, 37)       # #2563EB (cobalt blue — Player X & primary CTA)
ACCENT_PRIMARY_HOVER = (216, 78, 29) # #1D4ED8
ACCENT_PRIMARY_SOFT = (255, 246, 239)# #EFF6FF

ACCENT_EMERALD = (105, 150, 5)       # #059669 (emerald — Player O, ready, confirm)
ACCENT_EMERALD_SOFT = (245, 253, 236)# #ECFDF5

ACCENT_AMBER = (6, 119, 217)         # #D97706 (amber — dwell, cursor, target dot)
ACCENT_AMBER_ORANGE = (12, 88, 234)  # #EA580C (bright orange — blink hold)
ACCENT_AMBER_SOFT = (235, 251, 255)  # #FFFBEB

ACCENT_CRIMSON = (43, 54, 194)       # #C2362B (muted crimson — warnings, reset)
ACCENT_CRIMSON_SOFT = (242, 242, 254)# #FEF2F2

EYE_CONTOUR_COLOR = (0, 210, 255)    # Bright cyan-gold outline
IRIS_COLOR = (80, 255, 60)           # Bright green iris center

TOP_BAR_HEIGHT = 60
STATUS_STRIP_HEIGHT = 72
FONT = cv2.FONT_HERSHEY_SIMPLEX

CALIBRATION_STEPS = (
    "Eye check",
    "Neutral pose",
    "9 gaze dots",
    "Head left/right",
    "Head up/down",
)

DEFAULT_SETTINGS = {
    "dwell_time": 0.55,
    "wink_mode": False,
    "sound_enabled": True,
    "show_game_preview": False,
    "voice_enabled": True,
}

DEFAULT_SCOREBOARD = {"wins": 0, "draws": 0, "losses": 0}


# ==========================================
# SETTINGS & SCOREBOARD PERSISTENCE
# ==========================================
def load_settings():
    settings = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw, dict):
            dwell = float(raw.get("dwell_time", settings["dwell_time"]))
            if np.isfinite(dwell):
                settings["dwell_time"] = float(np.clip(dwell, 0.35, 1.20))
            for key in ("wink_mode", "sound_enabled", "show_game_preview", "voice_enabled"):
                if isinstance(raw.get(key), bool):
                    settings[key] = raw[key]
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return settings


def save_settings(settings):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
    except OSError:
        pass


def load_scoreboard():
    board = dict(DEFAULT_SCOREBOARD)
    try:
        with open(SCOREBOARD_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw, dict):
            for key in ("wins", "draws", "losses"):
                value = raw.get(key, 0)
                if isinstance(value, (int, float)) and value >= 0:
                    board[key] = int(value)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return board


def save_scoreboard(scoreboard):
    try:
        with open(SCOREBOARD_FILE, "w", encoding="utf-8") as handle:
            json.dump(scoreboard, handle, indent=2)
    except OSError:
        pass


def clear_saved_calibration():
    for path in (CALIBRATION_FILE, POSE_CORRECTION_FILE):
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass


# ==========================================
# GENTLE AUDIO CHIMES (WINDOWS WINSOUND)
# ==========================================
def play_chime(kind, enabled=True):
    if not enabled or sys.platform != "win32":
        return

    patterns = {
        "lock": [(520, 70)],
        "move": [(620, 65), (780, 75)],
        "win": [(523, 95), (659, 95), (784, 150)],
        "draw": [(440, 100), (440, 120)],
        "lose": [(440, 110), (349, 170)],
    }
    notes = patterns.get(kind)
    if not notes:
        return

    def _run():
        try:
            import winsound
            for freq, duration_ms in notes:
                winsound.Beep(int(freq), int(duration_ms))
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


# ==========================================
# GEOMETRY & PRIMITIVES
# ==========================================
def point_in_rect(x, y, rect):
    if rect is None:
        return False
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def draw_rounded_rect(image, rect, radius, fill_color=None, border_color=None, thickness=1):
    x, y, w, h = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    if w <= 0 or h <= 0:
        return
    r = max(0, min(int(radius), w // 2, h // 2))
    x2, y2 = x + w, y + h

    if fill_color is not None:
        if r == 0:
            cv2.rectangle(image, (x, y), (x2, y2), fill_color, -1)
        else:
            cv2.rectangle(image, (x + r, y), (x2 - r, y2), fill_color, -1)
            cv2.rectangle(image, (x, y + r), (x2, y2 - r), fill_color, -1)
            for cx, cy in (
                (x + r, y + r),
                (x2 - r, y + r),
                (x + r, y2 - r),
                (x2 - r, y2 - r),
            ):
                cv2.circle(image, (cx, cy), r, fill_color, -1, cv2.LINE_AA)

    if border_color is not None and thickness > 0:
        t = int(thickness)
        if r == 0:
            cv2.rectangle(image, (x, y), (x2, y2), border_color, t, cv2.LINE_AA)
        else:
            cv2.line(image, (x + r, y), (x2 - r, y), border_color, t, cv2.LINE_AA)
            cv2.line(image, (x + r, y2), (x2 - r, y2), border_color, t, cv2.LINE_AA)
            cv2.line(image, (x, y + r), (x, y2 - r), border_color, t, cv2.LINE_AA)
            cv2.line(image, (x2, y + r), (x2, y2 - r), border_color, t, cv2.LINE_AA)
            cv2.ellipse(image, (x + r, y + r), (r, r), 180, 0, 90, border_color, t, cv2.LINE_AA)
            cv2.ellipse(image, (x2 - r, y + r), (r, r), 270, 0, 90, border_color, t, cv2.LINE_AA)
            cv2.ellipse(image, (x2 - r, y2 - r), (r, r), 0, 0, 90, border_color, t, cv2.LINE_AA)
            cv2.ellipse(image, (x + r, y2 - r), (r, r), 90, 0, 90, border_color, t, cv2.LINE_AA)


def draw_soft_shadow(image, rect, radius=16, offset_y=6, alpha=0.06):
    h_img, w_img = image.shape[:2]
    x, y, w, h = rect
    pad = 8
    x1 = max(0, x - pad)
    y1 = max(0, y + offset_y - pad // 2)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + offset_y + pad)
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    overlay = roi.copy()
    draw_rounded_rect(overlay, (x - x1, y + offset_y - y1, w, h), radius, fill_color=(42, 32, 22))
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def put_text_centered(image, text, rect, scale=0.52, color=TEXT_PRIMARY, thickness=1):
    x, y, w, h = rect
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    tx = int(x + (w - tw) / 2)
    ty = int(y + (h + th) / 2)
    cv2.putText(image, text, (tx, ty), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_button(image, rect, label, variant="secondary", enabled=True, active=False, scale=0.52):
    if not enabled:
        fill = BG_SUBTLE
        border = BORDER_HAIRLINE
        text_color = TEXT_MUTED
    elif variant == "primary":
        fill = ACCENT_PRIMARY
        border = ACCENT_PRIMARY
        text_color = (255, 255, 255)
    elif variant == "danger":
        fill = ACCENT_CRIMSON_SOFT
        border = (198, 201, 240)
        text_color = ACCENT_CRIMSON
    elif active:
        fill = ACCENT_PRIMARY_SOFT
        border = (254, 219, 191)
        text_color = ACCENT_PRIMARY
    else:
        fill = BG_SURFACE
        border = BORDER_HAIRLINE
        text_color = TEXT_PRIMARY

    draw_rounded_rect(image, rect, 8, fill_color=fill, border_color=border, thickness=1)
    thickness = 2 if variant == "primary" and enabled else 1
    put_text_centered(image, label, rect, scale=scale, color=text_color, thickness=thickness)


def draw_check_icon(image, center, ok=True, radius=8):
    cx, cy = int(center[0]), int(center[1])
    if ok:
        cv2.circle(image, (cx, cy), radius, ACCENT_EMERALD, -1, cv2.LINE_AA)
        pts = np.array([
            (cx - radius // 2 + 1, cy),
            (cx - 1, cy + radius // 2 - 1),
            (cx + radius // 2, cy - radius // 2 + 1),
        ], dtype=np.int32)
        cv2.polylines(image, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.circle(image, (cx, cy), radius, BORDER_STRONG, 1, cv2.LINE_AA)
        cv2.line(image, (cx, cy - 4), (cx, cy + 1), TEXT_MUTED, 2, cv2.LINE_AA)
        cv2.circle(image, (cx, cy + 4), 1, TEXT_MUTED, -1, cv2.LINE_AA)


# ==========================================
# TOP BAR (3 ZONES, 1 ROW, SINGLE-LINE)
# ==========================================
def get_top_bar_rects(screen_width, show_camera_toggle=False, right_mode="quit"):
    y = 12
    h = 36
    # Right primary/contextual button
    right_w = 112 if right_mode == "voice" else 88
    right_rect = (screen_width - 28 - right_w, y, right_w, h)

    # Center utility links
    guide_rect = (screen_width // 2 - (142 if show_camera_toggle else 86), y, 78, h)
    settings_rect = (guide_rect[0] + guide_rect[2] + 16, y, 88, h)
    camera_rect = (
        (settings_rect[0] + settings_rect[2] + 16, y, 88, h)
        if show_camera_toggle
        else None
    )
    return {
        "guide": guide_rect,
        "settings": settings_rect,
        "camera": camera_rect,
        "right": right_rect,
    }


def draw_top_bar(
    screen,
    show_camera_toggle=False,
    camera_on=False,
    guide_open=False,
    settings_open=False,
    right_mode="quit",
    voice_enabled=True,
):
    screen_width = screen.shape[1]
    cv2.rectangle(screen, (0, 0), (screen_width, TOP_BAR_HEIGHT), BG_SURFACE, -1)
    cv2.line(screen, (0, TOP_BAR_HEIGHT), (screen_width, TOP_BAR_HEIGHT), BORDER_HAIRLINE, 1)

    # Zone 1: Brand wordmark
    cv2.putText(
        screen,
        "Eye-Controlled XO",
        (28, 37),
        FONT,
        0.64,
        TEXT_PRIMARY,
        2,
        cv2.LINE_AA,
    )

    rects = get_top_bar_rects(screen_width, show_camera_toggle, right_mode)

    # Zone 2: Clean single-line utility links
    for key, label, is_active in (
        ("guide", "Guide", guide_open),
        ("settings", "Settings", settings_open),
    ):
        rect = rects[key]
        color = ACCENT_PRIMARY if is_active else TEXT_SECONDARY
        put_text_centered(screen, label, rect, scale=0.49, color=color, thickness=1)

    if rects["camera"] is not None:
        cam_color = ACCENT_PRIMARY if camera_on else TEXT_SECONDARY
        put_text_centered(
            screen,
            "Camera",
            rects["camera"],
            scale=0.49,
            color=cam_color,
            thickness=2 if camera_on else 1,
        )

    # Zone 3: Single contextual button
    if right_mode == "voice":
        draw_button(
            screen,
            rects["right"],
            "Voice On" if voice_enabled else "Voice Off",
            active=voice_enabled,
            scale=0.46,
        )
    else:
        draw_button(screen, rects["right"], "Quit", variant="secondary", scale=0.48)

    return rects


# ==========================================
# CALIBRATION STEPPER, RADIAL TARGET, READINESS
# ==========================================
def draw_stepper(screen, current_step):
    if current_step <= 0:
        return
    screen_width = screen.shape[1]
    labels = [f"{idx + 1}. {name}" for idx, name in enumerate(CALIBRATION_STEPS)]
    widths = [cv2.getTextSize(label, FONT, 0.44, 1)[0][0] for label in labels]
    sep_w = 26
    total_w = sum(widths) + sep_w * (len(labels) - 1)
    x = (screen_width - total_w) // 2
    y = TOP_BAR_HEIGHT + 28

    for idx, (label, tw) in enumerate(zip(labels, widths)):
        step_num = idx + 1
        if step_num < current_step:
            color = ACCENT_EMERALD
            thick = 1
        elif step_num == current_step:
            color = TEXT_PRIMARY
            thick = 2
        else:
            color = TEXT_MUTED
            thick = 1
        cv2.putText(screen, label, (x, y), FONT, 0.44, color, thick, cv2.LINE_AA)
        x += tw
        if idx < len(labels) - 1:
            cv2.putText(screen, "/", (x + 9, y), FONT, 0.44, BORDER_STRONG, 1, cv2.LINE_AA)
            x += sep_w


def draw_radial_target(screen, cx, cy, progress=0.0, warn=False):
    cx, cy = int(cx), int(cy)
    radius = 32
    cv2.circle(screen, (cx, cy), radius, BG_SURFACE, -1, cv2.LINE_AA)
    cv2.circle(screen, (cx, cy), radius, BORDER_HAIRLINE, 5, cv2.LINE_AA)
    clamped = float(np.clip(progress, 0.0, 1.0))
    if clamped > 0.01:
        color = ACCENT_AMBER if warn else ACCENT_EMERALD
        cv2.ellipse(
            screen,
            (cx, cy),
            (radius, radius),
            -90,
            0,
            360.0 * clamped,
            color,
            5,
            cv2.LINE_AA,
        )
    cv2.line(screen, (cx - 18, cy), (cx + 18, cy), BORDER_STRONG, 1, cv2.LINE_AA)
    cv2.line(screen, (cx, cy - 18), (cx, cy + 18), BORDER_STRONG, 1, cv2.LINE_AA)
    cv2.circle(screen, (cx, cy), 8, ACCENT_AMBER, -1, cv2.LINE_AA)


def draw_guidance_badge(screen, text, cx, cy, target_y_norm):
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.52, 2)
    bw = tw + 26
    bh = 34
    bx = int(np.clip(cx - bw // 2, 16, screen.shape[1] - bw - 16))
    by = int(cy + 48) if target_y_norm < 0.7 else int(cy - 84)
    draw_rounded_rect(screen, (bx, by, bw, bh), 8, fill_color=ACCENT_CRIMSON_SOFT, border_color=(198, 201, 240), thickness=1)
    cv2.putText(screen, text, (bx + 13, by + 23), FONT, 0.52, ACCENT_CRIMSON, 2, cv2.LINE_AA)


def draw_readiness_row(screen, origin, width, readiness, scale=1.0):
    x, y = origin
    cv2.line(screen, (x, y), (x + width, y), BORDER_HAIRLINE, 1)
    col_w = width // 3
    items = (
        ("Lighting", readiness.get("lighting_ok", False)),
        ("Distance", readiness.get("distance_ok", False)),
        ("Eyes visible", readiness.get("eyes_ok", False)),
    )
    radius = max(8, int(round(8 * scale)))
    font_scale = 0.46 * max(1.0, scale * 0.90)
    iy = y + int(28 * max(1.0, scale * 0.90))
    for idx, (label, ok) in enumerate(items):
        ix = x + idx * col_w
        draw_check_icon(screen, (ix + radius + 1, iy - max(4, radius // 2)), ok=ok, radius=radius)
        color = ACCENT_EMERALD if ok else TEXT_MUTED
        cv2.putText(screen, label, (ix + radius * 2 + 10, iy), FONT, font_scale, color, 1 if scale < 1.35 else 2, cv2.LINE_AA)


# ==========================================
# SETTINGS DRAWER & CONTROLS GUIDE MODAL
# ==========================================
def draw_switch(screen, rect, is_on):
    x, y, w, h = rect
    fill = ACCENT_PRIMARY if is_on else BG_SUBTLE
    border = ACCENT_PRIMARY if is_on else BORDER_STRONG
    draw_rounded_rect(screen, rect, h // 2, fill_color=fill, border_color=border, thickness=1)
    knob_r = h // 2 - 3
    knob_x = x + w - knob_r - 3 if is_on else x + knob_r + 3
    cv2.circle(screen, (knob_x, y + h // 2), knob_r, BG_SURFACE, -1, cv2.LINE_AA)


def draw_settings_drawer(screen, settings, saved_available, confirm_score=False, confirm_cal=False):
    h, w = screen.shape[:2]
    # Dim background slightly
    dim = np.full_like(screen, TEXT_PRIMARY)
    cv2.addWeighted(dim, 0.24, screen, 0.76, 0, screen)

    dw = min(400, w - 32)
    dx = w - dw
    cv2.rectangle(screen, (dx, 0), (w, h), BG_SURFACE, -1)
    cv2.line(screen, (dx, 0), (dx, h), BORDER_HAIRLINE, 1)

    cv2.putText(screen, "Settings", (dx + 24, 38), FONT, 0.65, TEXT_PRIMARY, 2, cv2.LINE_AA)
    close_rect = (w - 60, 14, 36, 36)
    draw_button(screen, close_rect, "X", scale=0.48)
    cv2.line(screen, (dx, 62), (w, 62), BORDER_HAIRLINE, 1)

    rects = {"close": close_rect}
    y = 96

    # Dwell time slider
    cv2.putText(screen, "Dwell time", (dx + 24, y), FONT, 0.50, TEXT_PRIMARY, 2, cv2.LINE_AA)
    val_text = f"{settings['dwell_time']:.2f}s"
    cv2.putText(screen, val_text, (w - 86, y), FONT, 0.50, TEXT_PRIMARY, 2, cv2.LINE_AA)
    cv2.putText(screen, "Hold gaze on a square to lock it", (dx + 24, y + 22), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)

    slider_rect = (dx + 24, y + 42, dw - 48, 22)
    track_y = slider_rect[1] + 11
    cv2.line(screen, (slider_rect[0], track_y), (slider_rect[0] + slider_rect[2], track_y), BORDER_HAIRLINE, 4)
    ratio = float(np.clip((settings["dwell_time"] - 0.35) / (1.20 - 0.35), 0.0, 1.0))
    knob_x = int(slider_rect[0] + ratio * slider_rect[2])
    cv2.line(screen, (slider_rect[0], track_y), (knob_x, track_y), ACCENT_PRIMARY, 4)
    cv2.circle(screen, (knob_x, track_y), 9, ACCENT_PRIMARY, -1, cv2.LINE_AA)
    cv2.circle(screen, (knob_x, track_y), 4, BG_SURFACE, -1, cv2.LINE_AA)
    rects["dwell_slider"] = slider_rect
    y += 90

    cv2.line(screen, (dx + 24, y), (w - 24, y), BORDER_HAIRLINE, 1)
    y += 28

    toggles = [
        ("wink_mode", "Wink selection mode", "Allow single-eye wink to select"),
        ("sound_enabled", "Sound cues", "Gentle chimes for moves & results"),
        ("voice_enabled", "Voice commands", "Listen for offline Vosk commands"),
        ("show_game_preview", "Corner camera preview", "Show live eye preview in game"),
    ]
    for key, title, desc in toggles:
        cv2.putText(screen, title, (dx + 24, y), FONT, 0.49, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(screen, desc, (dx + 24, y + 20), FONT, 0.41, TEXT_SECONDARY, 1, cv2.LINE_AA)
        sw_rect = (w - 68, y - 10, 44, 24)
        draw_switch(screen, sw_rect, bool(settings[key]))
        rects[key] = sw_rect
        y += 58

    cv2.line(screen, (dx + 24, y), (w - 24, y), BORDER_HAIRLINE, 1)
    y += 30
    cv2.putText(screen, "Reset data", (dx + 24, y), FONT, 0.50, TEXT_PRIMARY, 2, cv2.LINE_AA)
    cv2.putText(screen, "Saved locally on this computer.", (dx + 24, y + 20), FONT, 0.41, TEXT_SECONDARY, 1, cv2.LINE_AA)
    y += 40

    # Scoreboard reset
    cv2.putText(screen, "Scoreboard counts", (dx + 24, y + 23), FONT, 0.44, TEXT_SECONDARY, 1, cv2.LINE_AA)
    if confirm_score:
        r_confirm = (w - 196, y, 96, 36)
        r_cancel = (w - 92, y, 68, 36)
        draw_button(screen, r_confirm, "Confirm", variant="danger", scale=0.43)
        draw_button(screen, r_cancel, "Cancel", scale=0.43)
        rects["reset_score_confirm"] = r_confirm
        rects["reset_score_cancel"] = r_cancel
    else:
        r_btn = (w - 156, y, 132, 36)
        draw_button(screen, r_btn, "Reset scores", scale=0.44)
        rects["reset_score"] = r_btn
    y += 52

    # Calibration reset
    cv2.putText(screen, "Saved eye profile", (dx + 24, y + 23), FONT, 0.44, TEXT_SECONDARY, 1, cv2.LINE_AA)
    if confirm_cal:
        r_confirm = (w - 196, y, 96, 36)
        r_cancel = (w - 92, y, 68, 36)
        draw_button(screen, r_confirm, "Clear", variant="danger", scale=0.43)
        draw_button(screen, r_cancel, "Cancel", scale=0.43)
        rects["clear_cal_confirm"] = r_confirm
        rects["clear_cal_cancel"] = r_cancel
    else:
        r_btn = (w - 156, y, 132, 36)
        draw_button(screen, r_btn, "Clear profile", variant="danger", enabled=saved_available, scale=0.44)
        rects["clear_cal"] = r_btn

    return rects


def draw_controls_guide_modal(screen):
    h, w = screen.shape[:2]
    dim = np.full_like(screen, TEXT_PRIMARY)
    cv2.addWeighted(dim, 0.26, screen, 0.74, 0, screen)

    mw = min(680, w - 64)
    mh = min(560, h - 64)
    mx = (w - mw) // 2
    my = (h - mh) // 2
    draw_soft_shadow(screen, (mx, my, mw, mh), radius=16, offset_y=8, alpha=0.14)
    draw_rounded_rect(screen, (mx, my, mw, mh), 16, fill_color=BG_SURFACE, border_color=BORDER_HAIRLINE, thickness=1)

    cv2.putText(screen, "Controls & Voice Commands", (mx + 24, my + 38), FONT, 0.65, TEXT_PRIMARY, 2, cv2.LINE_AA)
    close_rect = (mx + mw - 60, my + 14, 36, 36)
    draw_button(screen, close_rect, "X", scale=0.48)
    cv2.line(screen, (mx, my + 62), (mx + mw, my + 62), BORDER_HAIRLINE, 1)

    y = my + 94
    cv2.putText(screen, "Blink & Keyboard Controls", (mx + 24, y), FONT, 0.52, TEXT_PRIMARY, 2, cv2.LINE_AA)
    y += 14
    kb_rows = (
        ("Short blink (0.18-0.65s)", "Confirm the locked square or difficulty card"),
        ("Long blink (1.0s+)", "Restart immediately after a win or draw"),
        ("H / Space / V", "Head mode, Eye mode, or reuse saved profile"),
        ("R / P / C", "Restart round / Pause / Re-center pointer"),
        ("Q / Esc", "Close overlay or return to start screen"),
    )
    for left, right in kb_rows:
        y += 28
        cv2.putText(screen, left, (mx + 28, y), FONT, 0.43, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(screen, right, (mx + 260, y), FONT, 0.43, TEXT_SECONDARY, 1, cv2.LINE_AA)
        cv2.line(screen, (mx + 24, y + 10), (mx + mw - 24, y + 10), BORDER_HAIRLINE, 1)

    y += 40
    cv2.putText(screen, "Voice Commands (offline Vosk)", (mx + 24, y), FONT, 0.52, TEXT_PRIMARY, 2, cv2.LINE_AA)
    y += 14
    voice_rows = (
        ('"head" / "eyes"', "Start screen — choose Head or Eye mode"),
        ('"easy" / "medium" / "hard"', "Difficulty screen — pick computer level"),
        ('"restart" / "play again"', "Game — start a fresh round"),
        ('"pause" / "resume"', "Game — toggle paused state"),
        ('"center" / "quit"', "Re-center pointer or return to start"),
    )
    for left, right in voice_rows:
        y += 28
        cv2.putText(screen, left, (mx + 28, y), FONT, 0.43, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(screen, right, (mx + 260, y), FONT, 0.43, TEXT_SECONDARY, 1, cv2.LINE_AA)
        cv2.line(screen, (mx + 24, y + 10), (mx + mw - 24, y + 10), BORDER_HAIRLINE, 1)

    return {"close": close_rect}
