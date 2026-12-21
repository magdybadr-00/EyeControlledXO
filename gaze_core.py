import ctypes
import sys

import cv2
import numpy as np

from gaze_config import FILTER_BETA, FILTER_DERIVATIVE_CUTOFF, FILTER_MIN_CUTOFF


LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_CORNERS = [362, 263]
RIGHT_CORNERS = [33, 133]
POSE_INDICES = [1, 152, 33, 263, 61, 291]

# MediaPipe canonical face proportions (cm), relative to the nose tip.
# Camera axes: X right, Y down, Z away from the camera. The nose is closest, so
# every other point needs a positive Z; otherwise the model is a mirrored head.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, 8.277, 3.211),
    (-4.446, -3.791, 4.302),
    (4.446, -3.791, 4.302),
    (-2.456, 3.216, 3.192),
    (2.456, 3.216, 3.192)
], dtype=np.float64)


def get_screen_size():
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            pass
        width = int(user32.GetSystemMetrics(0))
        height = int(user32.GetSystemMetrics(1))
        if width > 0 and height > 0:
            return width, height
    return 1280, 720


SCREEN_WIDTH, SCREEN_HEIGHT = get_screen_size()


def wrap_angle(angle):
    """Wrap scalar or array angle differences to [-180, 180)."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def angle_difference(angle, reference):
    return wrap_angle(np.asarray(angle, dtype=float) - float(reference))


def circular_mean_angle(values):
    radians = np.deg2rad(np.asarray(values, dtype=float))
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))))


def average_landmarks(landmarks, indices):
    return np.mean([
        [landmarks[index].x, landmarks[index].y]
        for index in indices
    ], axis=0)


def measure_eye(landmarks, eye_indices, iris_indices, corner_indices):
    eye_points = np.array([
        [landmarks[index].x, landmarks[index].y]
        for index in eye_indices
    ])
    iris_center = average_landmarks(landmarks, iris_indices)
    eye_width = float(np.ptp(eye_points[:, 0]))
    if eye_width <= 1e-6:
        return None

    eye_x = (iris_center[0] - np.min(eye_points[:, 0])) / eye_width
    corners = np.array([
        [landmarks[index].x, landmarks[index].y]
        for index in corner_indices
    ])
    corner_width = abs(corners[1, 0] - corners[0, 0])
    if corner_width <= 1e-6:
        return None
    eye_y = (iris_center[1] - np.mean(corners[:, 1])) / corner_width
    return float(eye_x), float(eye_y)


def get_eye_measurements(landmarks, frame_width, frame_height):
    left = measure_eye(landmarks, LEFT_EYE, LEFT_IRIS, LEFT_CORNERS)
    right = measure_eye(landmarks, RIGHT_EYE, RIGHT_IRIS, RIGHT_CORNERS)
    if left is None or right is None:
        return None
    average = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)
    return left, right, average


def get_gaze_measurements(landmarks, frame_width, frame_height):
    measurements = get_eye_measurements(landmarks, frame_width, frame_height)
    if measurements is None:
        return None
    return np.asarray(measurements[2], dtype=float)


def calculate_eye_ratio(landmarks, eye_indices):
    points = np.array([
        [landmarks[index].x, landmarks[index].y]
        for index in eye_indices
    ])
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    if horizontal <= 1e-8:
        return None
    return float((vertical_1 + vertical_2) / (2 * horizontal))


def get_eye_ratios(landmarks):
    left_ratio = calculate_eye_ratio(landmarks, LEFT_EYE)
    right_ratio = calculate_eye_ratio(landmarks, RIGHT_EYE)
    if left_ratio is None or right_ratio is None:
        return None
    return float(left_ratio), float(right_ratio)


def get_head_pose(landmarks, frame_width, frame_height):
    image_points = np.array([
        (landmarks[index].x * frame_width, landmarks[index].y * frame_height)
        for index in POSE_INDICES
    ], dtype=np.float64)
    focal_length = frame_width
    camera_matrix = np.array([
        [focal_length, 0, frame_width / 2],
        [0, focal_length, frame_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)
    # Start from a forward-facing head so the solver cannot settle behind the camera.
    image_width = max(float(np.ptp(image_points[:, 0])), 1.0)
    initial_depth = float(np.ptp(MODEL_POINTS[:, 0])) * focal_length / image_width
    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        np.zeros((4, 1)),
        rvec=np.zeros((3, 1)),
        tvec=np.array([[0.0], [0.0], [initial_depth]]),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    pitch, yaw, roll = cv2.RQDecomp3x3(rotation_matrix)[0]
    return float(yaw), float(pitch), float(roll)


def get_board_geometry():
    """Return left, top, cell width and cell height of a balanced studio board."""
    top = max(132, int(SCREEN_HEIGHT * 0.165))
    bottom_margin = 24
    side_margin = max(24, int(SCREEN_WIDTH * 0.04))
    avail_height = max(240, SCREEN_HEIGHT - top - bottom_margin)
    avail_width = max(240, SCREEN_WIDTH - side_margin * 2)
    max_board_width = min(avail_width, max(int(avail_height * 1.48), 540))
    cell_width = max_board_width // 3
    cell_height = avail_height // 3
    return (SCREEN_WIDTH - cell_width * 3) // 2, top, cell_width, cell_height


def get_cell_center(index):
    x1, y1, cell_width, cell_height = get_board_geometry()
    row, column = divmod(index, 3)
    return (
        x1 + column * cell_width + cell_width // 2,
        y1 + row * cell_height + cell_height // 2
    )


def get_hovered_cell(position):
    if position is None:
        return None
    x1, y1, cell_width, cell_height = get_board_geometry()
    x, y = int(position[0]), int(position[1])
    if not (x1 <= x < x1 + cell_width * 3 and y1 <= y < y1 + cell_height * 3):
        return None
    column = (x - x1) // cell_width
    row = (y - y1) // cell_height
    return int(row * 3 + column)


def get_dwell_candidate(position, current_candidate, margin_ratio):
    hovered = get_hovered_cell(position)
    if current_candidate is None or hovered == current_candidate:
        return hovered

    x1, y1, cell_width, cell_height = get_board_geometry()
    row, column = divmod(current_candidate, 3)
    margin_x = cell_width * margin_ratio
    margin_y = cell_height * margin_ratio
    left = x1 + column * cell_width - margin_x
    right = x1 + (column + 1) * cell_width + margin_x
    top = y1 + row * cell_height - margin_y
    bottom = y1 + (row + 1) * cell_height + margin_y
    if left <= position[0] < right and top <= position[1] < bottom:
        return current_candidate
    return hovered


class AdaptiveGazeFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous_raw = None
        self.previous_filtered = None
        self.filtered_derivative = None
        self.previous_time = None

    @staticmethod
    def smoothing_alpha(cutoff, elapsed):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / elapsed)

    def update(self, position, now):
        position = np.asarray(position, dtype=float)
        if self.previous_raw is None:
            self.previous_raw = position.copy()
            self.previous_filtered = position.copy()
            self.filtered_derivative = np.zeros_like(position)
            self.previous_time = now
            return position.copy()

        elapsed = max(now - self.previous_time, 1e-3)
        derivative = (position - self.previous_raw) / elapsed
        derivative_alpha = self.smoothing_alpha(FILTER_DERIVATIVE_CUTOFF, elapsed)
        self.filtered_derivative += derivative_alpha * (derivative - self.filtered_derivative)
        cutoff = FILTER_MIN_CUTOFF + FILTER_BETA * np.abs(self.filtered_derivative)
        alpha = np.asarray([self.smoothing_alpha(value, elapsed) for value in cutoff])
        self.previous_filtered += alpha * (position - self.previous_filtered)
        self.previous_raw = position.copy()
        self.previous_time = now
        return self.previous_filtered.copy()
