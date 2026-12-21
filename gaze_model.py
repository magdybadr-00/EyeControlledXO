import numpy as np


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
        "alpha": float(alpha),
        "mean": mean,
        "scale": scale,
        "coefficients": coefficients
    }


def predict_model(model, measurements):
    normalized = (np.asarray(measurements, dtype=float) - model["mean"]) / model["scale"]
    return np.concatenate(([1.0], normalized)) @ model["coefficients"]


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


def select_gaze_model(measurements, targets, screen_size, cell_size):
    """Fit a linear gaze model, choosing the ridge strength by leave-one-out error."""
    measurements = np.asarray(measurements, dtype=float)
    targets = np.asarray(targets, dtype=float)

    best = None
    baseline_error = None
    for alpha in (0.0, 0.001, 0.01, 0.1, 1.0, 10.0):
        predictions = leave_one_out_predictions(measurements, targets, alpha)
        rmse, distance, cell_error = evaluate_prediction(
            predictions,
            targets,
            screen_size,
            cell_size
        )
        if baseline_error is None:
            baseline_error = cell_error
        if best is None or cell_error < best["loo_cell_error"] - 1e-10:
            best = {
                "alpha": alpha,
                "loo_rmse_px": rmse,
                "loo_mean_distance_px": distance,
                "loo_cell_error": cell_error
            }

    model = fit_ridge(measurements, targets, best["alpha"])
    model.update(best)
    return model, baseline_error
