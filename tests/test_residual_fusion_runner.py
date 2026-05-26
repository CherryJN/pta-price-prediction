import copy

import pandas as pd
import pytest

from scripts.run_residual_fusion_experiment import build_residual_fusion_config, prediction_frame_from_residual_outputs


def test_build_residual_fusion_config_disables_derivative_loss():
    config = {
        "model": {"lambda_derivative": 8.0},
        "training": {"adaptive_derivative": {"enabled": True, "base_weight": 8.0, "low_weight": 8.0, "high_weight": 8.0}},
    }
    original = copy.deepcopy(config)

    result = build_residual_fusion_config(config)

    assert config == original
    assert result["model"]["lambda_derivative"] == 0.0
    assert result["training"]["adaptive_derivative"]["enabled"] is False
    assert result["training"]["adaptive_derivative"]["base_weight"] == 0.0


def test_prediction_frame_from_residual_outputs_records_components():
    dates = pd.date_range("2026-01-01", periods=2)

    frame = prediction_frame_from_residual_outputs(
        dates=dates,
        ridge_price=[100.0, 102.0],
        predicted_price=[101.0, 103.0],
        actual_price=[101.5, 102.5],
    )

    assert frame["date"].tolist() == list(dates)
    assert frame["ridge_price"].tolist() == pytest.approx([100.0, 102.0])
    assert frame["residual_price"].tolist() == pytest.approx([1.0, 1.0])
    assert frame["predicted_price"].tolist() == pytest.approx([101.0, 103.0])
