"""Lag-aware evaluation metrics for one-step PTA forecasting."""

from typing import Dict, List, Tuple

import numpy as np


def compute_dtw_distance(s1: np.ndarray, s2: np.ndarray) -> Tuple[float, List[Tuple[int, int]]]:
    """Compute DTW distance and the optimal warping path."""
    n, m = len(s1), len(s2)
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float((s1[i - 1] - s2[j - 1]) ** 2)
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i - 1, j],
                dtw_matrix[i, j - 1],
                dtw_matrix[i - 1, j - 1],
            )

    path: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((max(i - 1, 0), max(j - 1, 0)))
        if i == 0:
            j -= 1
            continue
        if j == 0:
            i -= 1
            continue

        steps = [
            dtw_matrix[i - 1, j - 1],
            dtw_matrix[i - 1, j],
            dtw_matrix[i, j - 1],
        ]
        best = int(np.argmin(steps))
        if best == 0:
            i -= 1
            j -= 1
        elif best == 1:
            i -= 1
        else:
            j -= 1

    path.reverse()
    return float(np.sqrt(dtw_matrix[n, m])), path


def summarize_path_time_distortion(path: List[Tuple[int, int]], sequence_length: int) -> Dict[str, float]:
    """Report DTW path distortion in normalized and day-based scales."""
    if not path:
        return {
            "raw_tdi": 0.0,
            "normalized_tdi": 0.0,
            "average_time_offset": 0.0,
            "average_absolute_time_offset": 0.0,
            "rms_time_offset": 0.0,
        }

    offsets = np.array([i - j for i, j in path], dtype=np.float64)
    squared_offsets = offsets ** 2
    raw_tdi = float(np.mean(squared_offsets))
    normalized_tdi = float(raw_tdi / (sequence_length ** 2))

    return {
        "raw_tdi": raw_tdi,
        "normalized_tdi": normalized_tdi,
        "average_time_offset": float(np.mean(offsets)),
        "average_absolute_time_offset": float(np.mean(np.abs(offsets))),
        "rms_time_offset": float(np.sqrt(raw_tdi)),
    }


def compute_tdi_correct(pred: np.ndarray, actual: np.ndarray) -> Tuple[float, float]:
    """Return normalized TDI and mean signed time offset."""
    _, path = compute_dtw_distance(pred, actual)
    metrics = summarize_path_time_distortion(path, sequence_length=len(pred))
    return metrics["normalized_tdi"], metrics["average_time_offset"]


def compute_dtw_normalized(pred: np.ndarray, actual: np.ndarray) -> float:
    """Compute DTW distance after z-normalization."""
    pred_norm = (pred - pred.mean()) / (pred.std() + 1e-8)
    actual_norm = (actual - actual.mean()) / (actual.std() + 1e-8)
    dtw_norm, _ = compute_dtw_distance(pred_norm, actual_norm)
    return dtw_norm


def compute_direction_metrics(pred: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
    """Evaluate direction agreement and inflection-point matching."""
    pred_diff = np.diff(pred)
    actual_diff = np.diff(actual)

    pred_dir = np.where(pred_diff > 0.001, 1, np.where(pred_diff < -0.001, -1, 0))
    actual_dir = np.where(actual_diff > 0.001, 1, np.where(actual_diff < -0.001, -1, 0))

    direction_accuracy = float(np.mean(pred_dir == actual_dir))

    non_flat_mask = actual_dir != 0
    if np.any(non_flat_mask):
        direction_accuracy_no_flat = float(np.mean(pred_dir[non_flat_mask] == actual_dir[non_flat_mask]))
    else:
        direction_accuracy_no_flat = 0.0

    pred_inflection = np.where(np.diff(pred_dir) != 0)[0]
    actual_inflection = np.where(np.diff(actual_dir) != 0)[0]

    if len(actual_inflection) > 0:
        matched = sum(1 for ai in actual_inflection if any(abs(pi - ai) <= 1 for pi in pred_inflection))
        inflection_match = matched / len(actual_inflection)
    else:
        inflection_match = 0.0

    return {
        "direction_accuracy": direction_accuracy,
        "direction_accuracy_no_flat": direction_accuracy_no_flat,
        "inflection_match": float(inflection_match),
        "num_inflections": float(len(actual_inflection)),
    }


def compute_phase_error(pred: np.ndarray, actual: np.ndarray) -> Dict:
    """Measure whether the forecast is leading, synchronized, or lagging."""
    n = len(pred)
    original_mae = float(np.mean(np.abs(pred - actual)))
    original_rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))

    phase_results = []
    max_offset = min(5, max(n - 1, 0))
    for offset in range(-max_offset, max_offset + 1):
        if offset == 0:
            mae = original_mae
            rmse = original_rmse
        elif offset > 0:
            mae = float(np.mean(np.abs(pred[offset:] - actual[: n - offset])))
            rmse = float(np.sqrt(np.mean((pred[offset:] - actual[: n - offset]) ** 2)))
        else:
            mae = float(np.mean(np.abs(pred[: n + offset] - actual[-offset:])))
            rmse = float(np.sqrt(np.mean((pred[: n + offset] - actual[-offset:]) ** 2)))

        phase_results.append(
            {
                "offset": offset,
                "mae": mae,
                "rmse": rmse,
                "sample_count": n - abs(offset),
            }
        )

    best = min(phase_results, key=lambda item: item["mae"])
    best_offset = int(best["offset"])

    if best_offset < 0:
        phase_direction = "leading"
    elif best_offset > 0:
        phase_direction = "lagging"
    else:
        phase_direction = "synchronized"

    offset_minus1 = next((row for row in phase_results if row["offset"] == -1), None)
    offset_plus1 = next((row for row in phase_results if row["offset"] == 1), None)

    return {
        "phase_mae_1day": {
            "leading_1d": offset_minus1["mae"] if offset_minus1 else original_mae,
            "original": original_mae,
            "lagging_1d": offset_plus1["mae"] if offset_plus1 else original_mae,
        },
        "best_phase_offset": best_offset,
        "phase_direction": phase_direction,
        "best_offset_mae": float(best["mae"]),
        "original_mae": original_mae,
    }


def evaluate_lag_metrics(pred_series: np.ndarray, actual_series: np.ndarray, max_lag: int = 10) -> Dict:
    """Compute aggregate lag-aware metrics for a forecast series."""
    del max_lag

    n = min(len(pred_series), len(actual_series))
    pred = pred_series[:n]
    actual = actual_series[:n]

    mae = float(np.mean(np.abs(pred - actual)))
    rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
    mape = float(np.mean(np.abs(pred - actual) / actual) * 100)
    pred_std = float(np.std(pred))
    actual_std = float(np.std(actual))
    if pred_std == 0.0 or actual_std == 0.0:
        corr = 1.0 if np.allclose(pred, actual) else 0.0
    else:
        corr = float(np.corrcoef(pred, actual)[0, 1])

    dtw_raw, path = compute_dtw_distance(pred, actual)
    dtw_norm = compute_dtw_normalized(pred, actual)
    path_metrics = summarize_path_time_distortion(path, sequence_length=n)

    direction_metrics = compute_direction_metrics(pred, actual)
    phase_metrics = compute_phase_error(pred, actual)

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "correlation": corr,
        "dtw": dtw_raw,
        "dtw_normalized": dtw_norm,
        "tdi": path_metrics["normalized_tdi"],
        "tdi_normalized": path_metrics["normalized_tdi"],
        "tdi_raw": path_metrics["raw_tdi"],
        "avg_time_offset": path_metrics["average_time_offset"],
        "avg_abs_time_offset": path_metrics["average_absolute_time_offset"],
        "rms_time_offset": path_metrics["rms_time_offset"],
        "dtw_path": path,
        "direction_accuracy": direction_metrics["direction_accuracy"],
        "direction_accuracy_no_flat": direction_metrics["direction_accuracy_no_flat"],
        "inflection_match_rate": direction_metrics["inflection_match"],
        "num_inflections": int(direction_metrics["num_inflections"]),
        "best_phase_offset": phase_metrics["best_phase_offset"],
        "phase_direction": phase_metrics["phase_direction"],
        "phase_mae_leading_1d": phase_metrics["phase_mae_1day"]["leading_1d"],
        "phase_mae_original": phase_metrics["phase_mae_1day"]["original"],
        "phase_mae_lagging_1d": phase_metrics["phase_mae_1day"]["lagging_1d"],
    }


def print_lag_metrics_report(metrics: Dict):
    """Print a compact lag-aware evaluation report."""
    print("=" * 70)
    print("Lag-Aware Metrics")
    print("=" * 70)

    print("\n1. Basic Accuracy")
    print("-" * 50)
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"Correlation: {metrics['correlation']:.4f}")

    print("\n2. Shape Similarity")
    print("-" * 50)
    print(f"DTW: {metrics['dtw']:.2f}")
    print(f"Normalized DTW: {metrics['dtw_normalized']:.4f}")

    print("\n3. Time Distortion")
    print("-" * 50)
    print(f"TDI (normalized): {metrics['tdi_normalized']:.4f}")
    print(f"TDI (raw day^2): {metrics['tdi_raw']:.4f}")
    print(f"Average offset: {metrics['avg_time_offset']:.2f} days")
    print(f"Average absolute offset: {metrics['avg_abs_time_offset']:.2f} days")
    print(f"RMS offset: {metrics['rms_time_offset']:.2f} days")

    print("\n4. Direction Quality")
    print("-" * 50)
    print(f"Direction accuracy: {metrics['direction_accuracy']:.2%}")
    print(f"Direction accuracy (no flat): {metrics['direction_accuracy_no_flat']:.2%}")
    print(f"Inflection match rate: {metrics['inflection_match_rate']:.2%}")
    print(f"Inflection count: {metrics['num_inflections']}")

    print("\n5. Phase Analysis")
    print("-" * 50)
    print(f"Best phase offset: {metrics['best_phase_offset']} days ({metrics['phase_direction']})")
    print(f"MAE with 1-day lead alignment: {metrics['phase_mae_leading_1d']:.2f}")
    print(f"Original MAE: {metrics['phase_mae_original']:.2f}")
    print(f"MAE with 1-day lag alignment: {metrics['phase_mae_lagging_1d']:.2f}")

    if metrics["phase_direction"] == "leading":
        print("\nWarning: forecast appears to lead the target timeline.")
    elif metrics["phase_direction"] == "lagging":
        print("\nWarning: forecast appears to lag the target timeline.")

    if metrics["direction_accuracy_no_flat"] < 0.6:
        print("Warning: directional skill is still weak for trading decisions.")


if __name__ == "__main__":
    np.random.seed(42)
    actual = np.array([5800, 5850, 5900, 5850, 5800, 5750, 5700, 5750, 5800, 5850, 5900, 5950, 6000, 5950, 5900])
    pred_leading = np.array([5850, 5900, 5850, 5800, 5750, 5700, 5750, 5800, 5850, 5900, 5950, 6000, 5950, 5900, 5850])
    pred_perfect = actual.copy()

    print("Scenario 1: leading forecast")
    print_lag_metrics_report(evaluate_lag_metrics(pred_leading, actual))

    print("\nScenario 2: perfect forecast")
    print_lag_metrics_report(evaluate_lag_metrics(pred_perfect, actual))
