import pandas as pd
import pytest

from src.training.residual_fusion import (
    build_ridge_baseline_prices,
    compute_residual_regression_stats,
    fit_ridge_delta_baseline,
)


def test_ridge_baseline_prices_use_previous_day_features_for_target_dates():
    dates = pd.date_range("2026-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "avg": [100.0, 102.0, 105.0, 109.0, 114.0, 120.0],
            "signal": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        },
        index=dates,
    )
    feature_cols = ["signal"]
    model = fit_ridge_delta_baseline(
        df=df,
        feature_cols=feature_cols,
        target_col="avg",
        train_end="2026-01-04",
        alpha=0.0,
    )

    baseline = build_ridge_baseline_prices(
        df=df,
        feature_cols=feature_cols,
        target_col="avg",
        target_dates=dates[2:5],
        model=model,
    )

    assert baseline.index.tolist() == list(dates[2:5])
    assert baseline.iloc[0] == pytest.approx(105.0)
    assert baseline.iloc[1] == pytest.approx(109.0)


def test_residual_regression_stats_are_based_on_baseline_error():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    actual = pd.Series([101.0, 103.0, 106.0], index=dates)
    baseline = pd.Series([100.0, 105.0, 102.0], index=dates)

    stats = compute_residual_regression_stats(actual, baseline)

    assert stats["regression_mean"] == pytest.approx(1.0)
    assert stats["regression_std"] == pytest.approx(3.0)
