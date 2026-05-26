import numpy as np
import pandas as pd
import pytest

from src.training.experiment_evaluation import (
    build_comparison_table,
    build_sklearn_delta_predictor,
    compute_forecast_metrics,
    diebold_mariano_test,
    wilcoxon_signed_rank_test,
)


def test_compute_forecast_metrics_reports_error_and_direction_quality():
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    actual = pd.Series([100.0, 102.0, 101.0, 105.0], index=dates)
    prediction = pd.Series([100.5, 101.0, 102.0, 104.0], index=dates)

    metrics = compute_forecast_metrics(prediction, actual)

    assert metrics["sample_count"] == 4
    assert metrics["mae"] == pytest.approx(0.875)
    assert metrics["rmse"] == pytest.approx(np.sqrt((0.5**2 + 1.0**2 + 1.0**2 + 1.0**2) / 4))
    assert metrics["mape"] == pytest.approx(np.mean([0.5 / 100.0, 1.0 / 102.0, 1.0 / 101.0, 1.0 / 105.0]) * 100)
    assert metrics["direction_accuracy"] == pytest.approx(2.0 / 3.0)


def test_build_comparison_table_marks_best_metric_values_and_reference_tests():
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    actual = pd.Series([100.0, 102.0, 101.0, 104.0, 106.0], index=dates)
    predictions = {
        "proposed": pd.Series([100.0, 102.0, 101.0, 104.0, 106.0], index=dates),
        "baseline": pd.Series([99.0, 101.0, 102.0, 103.0, 105.0], index=dates),
    }

    table = build_comparison_table(predictions, actual, reference_model="baseline")

    assert table.loc["proposed", "mae"] == pytest.approx(0.0)
    assert table.loc["proposed", "is_best_mae"] is True
    assert table.loc["baseline", "is_best_mae"] is False
    assert table.loc["proposed", "dm_p_value"] <= 1.0
    assert table.loc["proposed", "wilcoxon_p_value"] <= 1.0
    assert np.isnan(table.loc["baseline", "dm_p_value"])


def test_statistical_tests_return_valid_p_values_for_error_series():
    model_errors = np.array([0.1, -0.2, 0.05, -0.1, 0.2])
    baseline_errors = np.array([1.0, -1.2, 0.8, -1.1, 0.9])

    dm = diebold_mariano_test(model_errors, baseline_errors)
    wilcoxon = wilcoxon_signed_rank_test(np.abs(model_errors), np.abs(baseline_errors))

    assert -10.0 < dm["statistic"] < 10.0
    assert 0.0 <= dm["p_value"] <= 1.0
    assert 0.0 <= wilcoxon["p_value"] <= 1.0


def test_build_sklearn_delta_predictor_restores_next_day_price_from_delta_model():
    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    train_df = pd.DataFrame({"avg": [10.0, 11.0, 12.0, 13.0], "feat": [1.0, 2.0, 3.0, 4.0]}, index=dates[:4])
    test_df = pd.DataFrame({"avg": [14.0, 15.0, 16.0], "feat": [5.0, 6.0, 7.0]}, index=dates[4:])

    class MeanDeltaRegressor:
        def fit(self, X, y):
            assert X.shape == (3, 1)
            self.delta = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.delta)

    predictor = build_sklearn_delta_predictor(
        feature_cols=["feat"],
        estimator_factory=MeanDeltaRegressor,
    )

    prediction = predictor(train_df, test_df, "avg")

    assert prediction.index.tolist() == list(test_df.index)
    assert prediction.tolist() == pytest.approx([14.0, 15.0, 16.0])
