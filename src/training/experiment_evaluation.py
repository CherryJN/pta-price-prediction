from __future__ import annotations

from typing import Callable, Dict, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from src.training.backtest import PredictorFn
from src.training.lag_metrics import evaluate_lag_metrics


def _align_prediction_and_actual(
    prediction: pd.Series,
    actual: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    aligned = pd.concat(
        [
            prediction.astype("float64").rename("prediction"),
            actual.astype("float64").rename("actual"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("prediction and actual have no overlapping non-null observations")
    return aligned["prediction"], aligned["actual"]


def compute_forecast_metrics(prediction: pd.Series, actual: pd.Series) -> Dict[str, float]:
    """Compute paper-ready point, relative, and direction metrics."""
    pred, target = _align_prediction_and_actual(prediction, actual)
    errors = pred.to_numpy() - target.to_numpy()
    lag_metrics = evaluate_lag_metrics(pred.to_numpy(), target.to_numpy())
    mean_price = float(target.mean())

    return {
        "sample_count": int(len(target)),
        "mean_actual_price": mean_price,
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape": float(np.mean(np.abs(errors) / target.to_numpy()) * 100),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "max_absolute_error": float(np.max(np.abs(errors))),
        "mae_to_mean_price": float(np.mean(np.abs(errors)) / mean_price * 100) if mean_price else np.nan,
        "rmse_to_mean_price": float(np.sqrt(np.mean(errors**2)) / mean_price * 100) if mean_price else np.nan,
        "direction_accuracy": float(lag_metrics["direction_accuracy"]),
        "direction_accuracy_no_flat": float(lag_metrics["direction_accuracy_no_flat"]),
        "correlation": float(lag_metrics["correlation"]),
        "best_phase_offset": float(lag_metrics["best_phase_offset"]),
        "avg_time_offset": float(lag_metrics["avg_time_offset"]),
    }


def diebold_mariano_test(
    model_errors: np.ndarray,
    baseline_errors: np.ndarray,
    *,
    power: int = 2,
) -> Dict[str, float]:
    """Two-sided Diebold-Mariano test using squared or absolute loss differentials."""
    model_errors = np.asarray(model_errors, dtype=np.float64)
    baseline_errors = np.asarray(baseline_errors, dtype=np.float64)
    if model_errors.shape != baseline_errors.shape:
        raise ValueError("model_errors and baseline_errors must have the same shape")
    if model_errors.size < 2:
        return {"statistic": np.nan, "p_value": np.nan}

    model_loss = np.abs(model_errors) ** power
    baseline_loss = np.abs(baseline_errors) ** power
    diff = model_loss - baseline_loss
    diff_std = float(np.std(diff, ddof=1))
    if diff_std == 0.0:
        statistic = 0.0 if np.isclose(float(diff.mean()), 0.0) else np.inf * np.sign(float(diff.mean()))
        p_value = 1.0 if statistic == 0.0 else 0.0
        return {"statistic": float(statistic), "p_value": float(p_value)}

    statistic = float(diff.mean() / (diff_std / np.sqrt(diff.size)))
    p_value = float(2 * stats.t.sf(abs(statistic), df=diff.size - 1))
    return {"statistic": statistic, "p_value": p_value}


def wilcoxon_signed_rank_test(model_abs_errors: np.ndarray, baseline_abs_errors: np.ndarray) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test for absolute forecast errors."""
    model_abs_errors = np.asarray(model_abs_errors, dtype=np.float64)
    baseline_abs_errors = np.asarray(baseline_abs_errors, dtype=np.float64)
    if model_abs_errors.shape != baseline_abs_errors.shape:
        raise ValueError("error arrays must have the same shape")
    if model_abs_errors.size == 0:
        return {"statistic": np.nan, "p_value": np.nan}
    if np.allclose(model_abs_errors, baseline_abs_errors):
        return {"statistic": 0.0, "p_value": 1.0}

    result = stats.wilcoxon(model_abs_errors, baseline_abs_errors, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def build_comparison_table(
    predictions: Mapping[str, pd.Series],
    actual: pd.Series,
    *,
    reference_model: str | None = None,
) -> pd.DataFrame:
    """Build a model comparison table with best-value flags and paired tests."""
    if not predictions:
        raise ValueError("predictions must not be empty")
    if reference_model is not None and reference_model not in predictions:
        raise ValueError("reference_model must exist in predictions")

    rows = []
    aligned_errors = {}
    for model_name, prediction in predictions.items():
        metrics = compute_forecast_metrics(prediction, actual)
        pred, target = _align_prediction_and_actual(prediction, actual)
        errors = pred.to_numpy() - target.to_numpy()
        aligned_errors[model_name] = pd.Series(errors, index=pred.index)
        rows.append({"model": model_name, **metrics})

    table = pd.DataFrame(rows).set_index("model")
    for metric in ["mae", "rmse", "mape", "median_absolute_error", "max_absolute_error"]:
        table[f"is_best_{metric}"] = (table[metric] == table[metric].min()).map(bool).astype(object)
    table["is_best_direction_accuracy"] = (
        table["direction_accuracy"] == table["direction_accuracy"].max()
    ).map(bool).astype(object)

    table["dm_statistic"] = np.nan
    table["dm_p_value"] = np.nan
    table["wilcoxon_statistic"] = np.nan
    table["wilcoxon_p_value"] = np.nan
    if reference_model is not None:
        reference_errors = aligned_errors[reference_model]
        for model_name, model_errors in aligned_errors.items():
            if model_name == reference_model:
                continue
            paired = pd.concat(
                [model_errors.rename("model"), reference_errors.rename("reference")],
                axis=1,
                join="inner",
            ).dropna()
            dm = diebold_mariano_test(paired["model"].to_numpy(), paired["reference"].to_numpy())
            wilcoxon = wilcoxon_signed_rank_test(
                np.abs(paired["model"].to_numpy()),
                np.abs(paired["reference"].to_numpy()),
            )
            table.loc[model_name, "dm_statistic"] = dm["statistic"]
            table.loc[model_name, "dm_p_value"] = dm["p_value"]
            table.loc[model_name, "wilcoxon_statistic"] = wilcoxon["statistic"]
            table.loc[model_name, "wilcoxon_p_value"] = wilcoxon["p_value"]

    return table


def build_sklearn_delta_predictor(
    feature_cols: list[str],
    estimator_factory: Callable,
) -> PredictorFn:
    """Wrap a scikit-learn-style regressor as a one-step price-delta predictor."""

    def predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> pd.Series:
        if len(train_df) < 2:
            raise ValueError("train_df must contain at least two rows")

        x_train = train_df[feature_cols].astype("float64").iloc[:-1].to_numpy()
        y_train = (
            train_df[target_col].astype("float64").iloc[1:].to_numpy()
            - train_df[target_col].astype("float64").iloc[:-1].to_numpy()
        )
        estimator = estimator_factory()
        estimator.fit(x_train, y_train)

        rolling_features = pd.concat([train_df.iloc[[-1]], test_df.iloc[:-1]])[feature_cols].astype("float64")
        rolling_current = pd.concat([train_df.iloc[[-1]], test_df.iloc[:-1]])[target_col].astype("float64")
        pred_delta = np.asarray(estimator.predict(rolling_features.to_numpy()), dtype=np.float64)
        prediction = rolling_current.to_numpy() + pred_delta
        return pd.Series(prediction, index=test_df.index, dtype="float64")

    return predictor
