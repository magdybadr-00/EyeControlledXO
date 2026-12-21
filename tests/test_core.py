from types import SimpleNamespace

import cv2
import numpy as np

import calibration
import main
from gaze_config import CELL_EDGE_HYSTERESIS
from gaze_core import (
    MODEL_POINTS,
    POSE_INDICES,
    AdaptiveGazeFilter,
    angle_difference,
    get_board_geometry,
    get_cell_center,
    get_dwell_candidate,
    get_head_pose,
    wrap_angle,
)


def make_landmarks():
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    left = [(0.25, 0.5), (0.29, 0.48), (0.41, 0.48), (0.45, 0.5), (0.41, 0.52), (0.29, 0.52)]
    right = [(0.55, 0.5), (0.59, 0.48), (0.71, 0.48), (0.75, 0.5), (0.71, 0.52), (0.59, 0.52)]
    for indices, points in ((calibration.LEFT_EYE, left), (calibration.RIGHT_EYE, right)):
        for index, (x, y) in zip(indices, points):
            landmarks[index] = SimpleNamespace(x=x, y=y)
    for indices, center_x in ((calibration.LEFT_IRIS, 0.35), (calibration.RIGHT_IRIS, 0.65)):
        for offset, index in enumerate(indices):
            landmarks[index] = SimpleNamespace(x=center_x + (offset - 1.5) * 0.004, y=0.5)
    landmarks[234] = SimpleNamespace(x=0.3, y=0.5)
    landmarks[454] = SimpleNamespace(x=0.7, y=0.5)
    return landmarks


def test_wrap_angle_and_still_pose_range_at_boundary():
    assert angle_difference(-179, 179) == 2
    assert np.allclose(wrap_angle([181, -181]), [-179, 179])
    slope, measured_range = calibration.estimate_pose_slope(
        np.tile([179, -179, 178.5, -178.5, 179.5, -179.5], 5),
        np.linspace(300, 360, 30),
        calibration.MIN_PITCH_RANGE,
    )
    assert slope is None
    assert measured_range < calibration.MIN_PITCH_RANGE


def test_neutral_pose_solver_uses_image_space_model():
    width, height = 1280, 720
    focal = width
    camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=float)
    image_points, _ = cv2.projectPoints(
        MODEL_POINTS,
        np.zeros((3, 1)),
        np.array([[0.0], [0.0], [1000.0]]),
        camera,
        np.zeros((4, 1)),
    )
    landmarks = make_landmarks()
    for index, point in zip(POSE_INDICES, image_points.reshape(-1, 2)):
        landmarks[index] = SimpleNamespace(x=point[0] / width, y=point[1] / height)
    pose = get_head_pose(landmarks, width, height)
    assert pose is not None
    assert abs(pose[0]) < 1 and abs(pose[1]) < 1


def test_head_pose_tracks_small_turns_without_exaggeration():
    width, height = 1280, 720
    camera = np.array([[1000, 0, width / 2], [0, 1000, height / 2], [0, 0, 1]], dtype=float)
    # Slightly different proportions from MODEL_POINTS, like a real player's face.
    face = np.array([
        (0.0, 0.0, 0.0),
        (0.0, 7.8, 3.7),
        (-4.7, -3.6, 4.9),
        (4.7, -3.6, 4.9),
        (-2.6, 3.0, 3.7),
        (2.6, 3.0, 3.7),
    ])
    for yaw in (-10, -3, 0, 3, 10):
        image_points, _ = cv2.projectPoints(
            face,
            np.array([[0.0], [np.deg2rad(yaw)], [0.0]]),
            np.array([[0.0], [0.0], [45.0]]),
            camera,
            np.zeros((4, 1)),
        )
        landmarks = make_landmarks()
        for index, point in zip(POSE_INDICES, image_points.reshape(-1, 2)):
            landmarks[index] = SimpleNamespace(x=point[0] / width, y=point[1] / height)
        pose = get_head_pose(landmarks, width, height)
        assert pose is not None
        assert abs(pose[0] - yaw) < 1.5
        assert abs(pose[2]) < 5


def test_head_guidance_points_back_to_neutral():
    assert calibration.get_head_guidance((3, -3, 0), 0, 0) is None
    assert calibration.get_head_guidance((12, 0, 0), 0, 0).startswith("Turn head right")
    assert calibration.get_head_guidance((-12, 0, 0), 0, 0).startswith("Turn head left")
    assert calibration.get_head_guidance((0, 12, 0), 0, 0).startswith("Lift chin")
    assert calibration.get_head_guidance((0, -12, 0), 0, 0).startswith("Lower chin")


def test_dense_targets_match_game_bounds_and_cell_centers():
    x1, y1, cell_width, cell_height = get_board_geometry()
    assert y1 + cell_height * 3 <= main.SCREEN_HEIGHT
    assert len(calibration.TARGETS) == 9
    for index, (_, tx, ty) in enumerate(calibration.TARGETS):
        position = (tx * main.SCREEN_WIDTH, ty * main.SCREEN_HEIGHT)
        assert main.get_hovered_cell(position) == index
    assert calibration.TARGETS[4][1:] == calibration.BOARD_CENTER_TARGET
    assert get_cell_center(4)[0] == x1 + cell_width + cell_width // 2


def test_head_pointer_reaches_every_cell_in_the_natural_direction():
    yaw, pitch = main.HEAD_YAW_PER_CELL, main.HEAD_PITCH_PER_CELL
    for index in range(9):
        row, column = divmod(index, 3)
        # Positive yaw is the player's left, positive pitch is chin down.
        pose = (5 - (column - 1) * yaw, -3 + (row - 1) * pitch, 0)
        assert main.get_hovered_cell(main.map_head(pose, 5, -3)) == index


def test_calibration_target_retry_policy_never_repeats_forever():
    assert calibration.target_sample_policy(30, 1) == (True, "preferred")
    assert calibration.target_sample_policy(22, 1) == (True, "retry-fallback")
    assert calibration.target_sample_policy(12, 3) == (True, "minimum-fallback")
    assert calibration.target_sample_policy(8, 3) == (False, "insufficient")


def test_dwell_hysteresis_retains_candidate_until_margin_crossed():
    x1, _, cell, _ = get_board_geometry()
    y = get_cell_center(4)[1]
    near = (x1 + 2 * cell - int(cell * CELL_EDGE_HYSTERESIS / 2), y)
    beyond = (x1 + 2 * cell + int(cell * CELL_EDGE_HYSTERESIS * 1.5), y)
    assert get_dwell_candidate(near, 4, CELL_EDGE_HYSTERESIS) == 4
    assert get_dwell_candidate(beyond, 4, CELL_EDGE_HYSTERESIS) == 5


def test_adaptive_filter_smooths_stationary_noise_and_tracks_saccade():
    rng = np.random.default_rng(42)
    gaze_filter = AdaptiveGazeFilter()
    raw, filtered = [], []
    for index in range(300):
        sample = np.array([900.0, 500.0]) + rng.normal(0, 6, 2)
        raw.append(sample)
        filtered.append(gaze_filter.update(sample, index / 30))
    assert np.std(filtered, axis=0).mean() < np.std(raw, axis=0).mean() * 0.75

    gaze_filter.reset()
    for index in range(3):
        gaze_filter.update(np.array([500.0, 500.0]), index / 30)
    response = [
        gaze_filter.update(np.array([1300.0, 500.0]), (2 + index) / 30)
        for index in range(1, 7)
    ]
    assert response[3][0] - 500 > 400


def test_camera_quality_warnings():
    landmarks = make_landmarks()
    bright = np.full((480, 640, 3), 200, dtype=np.uint8)
    dark = np.zeros_like(bright)
    assert calibration.get_camera_quality_message(dark, landmarks).startswith("Room is too dark")
    assert calibration.get_camera_quality_message(bright, None).startswith("Face not seen")

    far = list(landmarks)
    far[234] = SimpleNamespace(x=0.46, y=0.5)
    far[454] = SimpleNamespace(x=0.54, y=0.5)
    assert "too far" in calibration.get_camera_quality_message(bright, far)

    close = list(landmarks)
    close[234] = SimpleNamespace(x=0.05, y=0.5)
    close[454] = SimpleNamespace(x=0.95, y=0.5)
    assert "too close" in calibration.get_camera_quality_message(bright, close)


def test_drift_correction_moves_gaze_onto_target():
    targets = np.array([[640.0, 375.0], [812.0, 547.0]])
    measured = targets + np.array([[60.0, -30.0], [50.0, -40.0]])
    correction, consistent = main.assess_drift(targets - measured, 172)
    assert consistent
    assert np.all(np.abs(measured + correction - targets) <= 5)
    assert not main.assess_drift([[150, 0], [-150, 0]], 172)[1]


def test_drift_bias_median_is_additive_and_finite():
    first_errors = np.array([[8.0, 4.0], [12.0, 6.0]])
    median_bias = np.median(first_errors, axis=0)
    gaze_bias = np.array([0.0, 0.0])
    gaze_bias += median_bias
    assert np.allclose(gaze_bias, [10.0, 5.0])
    assert np.all(np.isfinite(gaze_bias))
