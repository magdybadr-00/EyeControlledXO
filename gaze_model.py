import numpy as np


def make_features(measurements, pose_offsets, kind, extra_features=None):
    measurements = np.asarray(measurements, dtype=float)
    x = measurements[:, 0]
    y = measurements[:, 1]
    columns = [x, y]

    if "quadratic" in kind:
        columns.extend((x * x, x * y, y * y))

    if "pose" in kind:
        pose_offsets = np.asarray(pose_offsets, dtype=float)
        columns.extend((pose_offsets[:, 0], pose_offsets[:, 1]))

    if extra_features is not None:
        extra_features = np.asarray(extra_features, dtype=float)
        if extra_features.ndim == 1:
            extra_features = extra_features.reshape(1, -1)
        columns.extend(extra_features[:, index] for index in range(extra_features.shape[1]))

    return np.column_stack(columns)


def fit_ridge(features, targets, alpha):
    mean = np.mean(features, axis=0)
    scale = np.std(features, axis=0)
    scale[scale < 1e-8] = 1.0
    normalized = (features - mean) / scale
    design = np.column_stack((np.ones(len(features)), normalized))
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ targets
    )
    return {
        "kind": None,
        "alpha": float(alpha),
        "mean": mean,
        "scale": scale,
        "coefficients": coefficients
    }


def predict_model(model, measurements, pose_offsets=None, extra_features=None):
    feature = make_features(
        np.asarray(measurements, dtype=float).reshape(1, -1),
        np.asarray(pose_offsets if pose_offsets is not None else [[0.0, 0.0]], dtype=float).reshape(1, -1),
        model["kind"],
        extra_features
    )
    normalized = (feature - model["mean"]) / model["scale"]
    design = np.column_stack((np.ones(len(feature)), normalized))
    return (design @ model["coefficients"])[0]


def leave_one_out_predictions(features, targets, alpha):
    predictions = np.empty_like(targets, dtype=float)
    for index in range(len(features)):
        keep = np.arange(len(features)) != index
        model = fit_ridge(features[keep], targets[keep], alpha)
        normalized = (features[index:index + 1] - model["mean"]) / model["scale"]
        design = np.column_stack((np.ones(1), normalized))
        predictions[index] = (design @ model["coefficients"])[0]
    return predictions


def evaluate_prediction(predictions, targets, screen_size, cell_size):
    scale = np.asarray(screen_size, dtype=float)
    pixel_errors = (predictions - targets) * scale
    coordinate_rmse = np.sqrt(np.mean(pixel_errors ** 2, axis=0))
    mean_distance = float(np.mean(np.linalg.norm(pixel_errors, axis=1)))
    cell_error = float(np.mean(np.linalg.norm(pixel_errors, axis=1)) / cell_size)
    return coordinate_rmse, mean_distance, cell_error


def select_gaze_model(measurements, targets, pose_offsets, screen_size, cell_size, extra_features=None):
    measurements = np.asarray(measurements, dtype=float)
    targets = np.asarray(targets, dtype=float)
    pose_offsets = np.asarray(pose_offsets, dtype=float)

    candidates = [("affine", 0.0)]
    for kind in ("affine", "affine_pose", "quadratic", "quadratic_pose"):
        for alpha in (0.001, 0.01, 0.1, 1.0, 10.0):
            candidates.append((kind, alpha))

    best = None
    baseline_error = None
    for kind, alpha in candidates:
        features = make_features(measurements, pose_offsets, kind, extra_features)
        predictions = leave_one_out_predictions(features, targets, alpha)
        rmse, distance, cell_error = evaluate_prediction(
            predictions,
            targets,
            screen_size,
            cell_size
        )
        if kind == "affine" and alpha == 0.0:
            baseline_error = cell_error
        if best is None or cell_error < best["loo_cell_error"] - 1e-10:
            best = {
                "kind": kind,
                "alpha": alpha,
                "loo_rmse_px": rmse,
                "loo_mean_distance_px": distance,
                "loo_cell_error": cell_error
            }

    if best["loo_cell_error"] > baseline_error + 1e-10:
        best["kind"] = "affine"
        best["alpha"] = 0.0
        features = make_features(measurements, pose_offsets, "affine", extra_features)
        predictions = leave_one_out_predictions(features, targets, 0.0)
        rmse, distance, cell_error = evaluate_prediction(
            predictions,
            targets,
            screen_size,
            cell_size
        )
        best.update({
            "loo_rmse_px": rmse,
            "loo_mean_distance_px": distance,
            "loo_cell_error": cell_error
        })

    final_features = make_features(measurements, pose_offsets, best["kind"], extra_features)
    model = fit_ridge(final_features, targets, best["alpha"])
    model.update(best)
    return model, baseline_error
