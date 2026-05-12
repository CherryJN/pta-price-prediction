import numpy as np
import pandas as pd
import pytest
import yaml

from src.preprocessing.rf_feature_selection import build_next_day_target, select_rf_features


def test_select_rf_features_ranks_predictive_columns_before_noise():
    rng = np.random.default_rng(42)
    n = 80
    signal = np.linspace(0, 10, n)
    df = pd.DataFrame(
        {
            "signal": signal,
            "lagged_signal": signal + rng.normal(0, 0.01, n),
            "noise": rng.normal(0, 5, n),
        }
    )
    target = 2.0 * df["signal"] + rng.normal(0, 0.01, n)

    result = select_rf_features(
        df=df,
        feature_cols=["signal", "lagged_signal", "noise"],
        target=target,
        max_features=2,
        min_features=2,
        n_estimators=50,
        random_state=7,
        cv_splits=3,
    )

    assert len(result.selected_features) == 2
    assert "noise" not in result.selected_features
    assert set(result.selected_features) == {"signal", "lagged_signal"}
    assert result.selected_indices == [0, 1]
    assert result.importance_frame.iloc[0]["feature"] in {"signal", "lagged_signal"}


def test_build_next_day_target_supports_return_and_direction_targets():
    prices = pd.Series([100.0, 102.0, 101.0, 101.05])

    returns = build_next_day_target(prices, target_type="return")
    directions = build_next_day_target(prices, target_type="direction", direction_epsilon=0.001)

    assert returns.iloc[0] == pytest.approx(0.02)
    assert directions.iloc[:3].tolist() == [2, 0, 1]


def test_rf_feature_selection_config_does_not_enable_jmf_features():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    rf_config_text = str(config.get("feature_selection", {}).get("rf", {})).lower()
    assert "jmf" not in rf_config_text
