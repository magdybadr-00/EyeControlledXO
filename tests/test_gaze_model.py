import numpy as np

import calibration
import main
from gaze_model import predict_model, select_gaze_model


def test_leave_one_out_model_never_worse_than_affine_baseline():
    rng = np.random.default_rng(12)
    measurements = rng.normal(size=(15, 2))
    pose_offsets = rng.normal(scale=0.5, size=(15, 2))
    targets = np.column_stack((
        0.5 + 0.15 * measurements[:, 0] + 0.001 * pose_offsets[:, 0],
        0.5 + 0.20 * measurements[:, 1]
    ))
    model, baseline_error = select_gaze_model(
        measurements,
        targets,
        pose_offsets,
        (1920, 1080),
        180
    )
    assert model["loo_cell_error"] <= baseline_error + 1e-10
    assert predict_model(model, measurements[0], pose_offsets[0]).shape == (2,)


def test_training_loader_accepts_16_column_15_target_data(monkeypatch):
    rows = len(calibration.TARGETS)
    data = np.zeros((rows, 16), dtype=float)
    data[:, :2] = np.asarray([[x, y] for _, x, y in calibration.TARGETS])
    data[:, 2:4] = data[:, :2]
    data[:, 14:16] = 0.0
    data[:, 8:10] = 0.001
    monkeypatch.setattr(main.np, "load", lambda *args, **kwargs: data)
    settings = {"neutral_yaw": 0.0, "neutral_pitch": 0.0}
    model = main.train_calibration(settings)
    assert model["kind"] in ("affine", "affine_pose", "quadratic", "quadratic_pose")


def test_profile_verification_accepts_consistent_bias_and_rejects_disagreement():
    import calibration
    ok, bias, spread = calibration.assess_verification([[10, 5], [12, 7]], 180)
    assert ok
    assert np.allclose(bias, [11, 6])

    ok, bias, spread = calibration.assess_verification([[100, 0], [-100, 0]], 180)
    assert not ok
