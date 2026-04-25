import numpy as np
import pytest

from src.training.lag_metrics import evaluate_lag_metrics, summarize_path_time_distortion


def test_summarize_path_time_distortion_reports_normalized_and_raw_scales():
    path = [(0, 1), (1, 2), (2, 3)]

    metrics = summarize_path_time_distortion(path, sequence_length=4)

    assert metrics["raw_tdi"] == pytest.approx(1.0)
    assert metrics["normalized_tdi"] == pytest.approx(1.0 / 16.0)
    assert metrics["average_time_offset"] == pytest.approx(-1.0)
    assert metrics["average_absolute_time_offset"] == pytest.approx(1.0)
    assert metrics["rms_time_offset"] == pytest.approx(1.0)


def test_evaluate_lag_metrics_returns_finite_correlation_for_constant_predictions():
    actual = np.array([100.0, 101.0, 102.0, 103.0], dtype=np.float64)
    pred = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)

    metrics = evaluate_lag_metrics(pred, actual)

    assert np.isfinite(metrics["correlation"])
