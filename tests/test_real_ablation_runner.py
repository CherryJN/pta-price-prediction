import copy

import pandas as pd
import pytest

from scripts.run_real_ablation_experiments import (
    build_ablation_variant_configs,
    prediction_frame_from_outputs,
)


def test_build_ablation_variant_configs_changes_only_declared_model_settings():
    config = {
        "model": {
            "num_models": 20,
            "feature_subset_size": 30,
            "lambda_price": 0.5,
            "lambda_return": 30.0,
            "lambda_class": 0.3,
            "lambda_derivative": 8.0,
            "lambda_direction": 0.05,
            "target_mode": "delta",
        },
        "training": {"adaptive_derivative": {"enabled": True, "base_weight": 5.0}},
        "feature_selection": {"rf": {"enabled": True, "max_features": 30}},
    }
    original = copy.deepcopy(config)

    variants = build_ablation_variant_configs(config, epochs=3, num_models=4)

    assert config == original
    assert variants["full_lstm_forest"]["model"]["num_models"] == 4
    assert variants["full_lstm_forest"]["training"]["epochs"] == 3
    assert variants["no_rf_selection"]["feature_selection"]["rf"]["enabled"] is False
    assert variants["no_derivative_loss"]["model"]["lambda_derivative"] == 0.0
    assert variants["no_derivative_loss"]["training"]["adaptive_derivative"]["enabled"] is False
    assert variants["single_task"]["model"]["lambda_class"] == 0.0
    assert variants["single_task"]["model"]["lambda_direction"] == 0.0
    assert variants["single_lstm"]["model"]["num_models"] == 1


def test_prediction_frame_from_outputs_preserves_dates_and_actuals():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")

    frame = prediction_frame_from_outputs(
        variant="demo",
        dates=dates,
        predicted=[101.0, 102.0, 103.0],
        actual=[100.0, 102.5, 103.5],
    )

    assert frame["variant"].tolist() == ["demo", "demo", "demo"]
    assert frame["date"].tolist() == list(dates)
    assert frame["predicted_price"].tolist() == pytest.approx([101.0, 102.0, 103.0])
    assert frame["actual_price"].tolist() == pytest.approx([100.0, 102.5, 103.5])
