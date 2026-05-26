from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from statsmodels.tsa.arima.model import ARIMA

from src.training.backtest import persistence_baseline_predict
from src.training.experiment_evaluation import (
    build_comparison_table,
    build_sklearn_delta_predictor,
)
from src.training.trading_backtest import (
    build_buy_and_hold_position,
    run_position_backtest,
    run_signal_backtest,
)
from src.visualization.price_chart import generate_signals


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTRA_BENCHMARK_MODELS = ["GRU", "Transformer", "GARCH", "XGBoost"]


def _load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_dataset() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / "full_dataset.csv", parse_dates=["date"], index_col="date")


def _feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"date", "symbol", "market_states", "spot_source"}
    return [col for col in df.columns if col not in excluded]


def _load_proposed_prediction() -> tuple[pd.Series, pd.Series]:
    pred_path = PROJECT_ROOT / "outputs" / "predictions" / "predictions.csv"
    pred_df = pd.read_csv(pred_path, parse_dates=["date"])
    pred_df = pred_df[pred_df["actual_price"].notna()].copy()
    return (
        pd.Series(pred_df["predicted_price"].to_numpy(dtype="float64"), index=pred_df["date"], name="LSTM-Forest"),
        pd.Series(pred_df["actual_price"].to_numpy(dtype="float64"), index=pred_df["date"], name="actual"),
    )


def _run_direct_predictor_on_period(
    df: pd.DataFrame,
    test_index: pd.Index,
    feature_cols: list[str],
    target_col: str,
    predictor,
) -> pd.Series:
    train_df = df.loc[: test_index[0]].iloc[:-1].copy()
    test_df = df.loc[test_index].copy()
    return predictor(train_df, test_df, target_col)


def build_arima_predictor(order: tuple[int, int, int] = (1, 1, 1)):
    """Build an expanding-window one-step ARIMA baseline."""

    def predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> pd.Series:
        history = train_df[target_col].astype("float64").tolist()
        predictions = []
        for actual_value in test_df[target_col].astype("float64"):
            try:
                model = ARIMA(history, order=order)
                fitted = model.fit()
                forecast = float(fitted.forecast(steps=1)[0])
            except Exception:
                forecast = float(history[-1])
            predictions.append(forecast)
            history.append(float(actual_value))
        return pd.Series(predictions, index=test_df.index, dtype="float64")

    return predictor


def build_baseline_predictions(df: pd.DataFrame, actual: pd.Series, config: dict) -> dict[str, pd.Series]:
    feature_cols = _feature_columns(df)
    target_col = config["data"]["target_col"]
    test_index = actual.index
    train_history = df.loc[: test_index[0], target_col].iloc[:-1]

    predictions: dict[str, pd.Series] = {
        "Persistence": persistence_baseline_predict(train_history, actual),
    }
    estimators = {
        "Linear Regression": lambda: Ridge(alpha=1.0),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            max_depth=8,
            n_jobs=-1,
        ),
        "SVR": lambda: SVR(kernel="rbf", C=10.0, epsilon=0.1),
    }
    for name, factory in estimators.items():
        predictor = build_sklearn_delta_predictor(feature_cols=feature_cols, estimator_factory=factory)
        predictions[name] = _run_direct_predictor_on_period(df, test_index, feature_cols, target_col, predictor)
    predictions["ARIMA"] = _run_direct_predictor_on_period(
        df,
        test_index,
        feature_cols,
        target_col,
        build_arima_predictor(),
    )

    return predictions


def load_real_ablation_metrics(path: Path | None = None) -> pd.DataFrame | None:
    if path is not None:
        candidate_paths = [path]
    else:
        candidate_paths = [
            PROJECT_ROOT / "outputs" / "reports" / "real_ablation_derivative_fixed_full" / "real_ablation_metrics.csv",
            PROJECT_ROOT / "outputs" / "reports" / "real_ablation_full" / "real_ablation_metrics.csv",
        ]
    metrics_path = next((candidate for candidate in candidate_paths if candidate.exists()), candidate_paths[0])
    if not metrics_path.exists():
        return None
    metrics = pd.read_csv(metrics_path)
    if "model" not in metrics.columns:
        return None
    return metrics.set_index("model")


def load_extra_benchmark_metrics(path: Path | None = None) -> pd.DataFrame | None:
    if path is not None:
        candidate_paths = [path]
    else:
        candidate_paths = [
            PROJECT_ROOT / "outputs" / "reports" / "extra_benchmarks" / "extra_benchmark_metrics.csv",
        ]
    metrics_path = next((candidate for candidate in candidate_paths if candidate.exists()), candidate_paths[0])
    if not metrics_path.exists():
        return None
    metrics = pd.read_csv(metrics_path)
    if "model" not in metrics.columns:
        return None
    return metrics.set_index("model")


def load_extra_benchmark_predictions(path: Path | None = None) -> dict[str, pd.Series]:
    output_dir = path or PROJECT_ROOT / "outputs" / "reports" / "extra_benchmarks"
    predictions: dict[str, pd.Series] = {}
    for model_name in EXTRA_BENCHMARK_MODELS:
        candidate = output_dir / f"{model_name.lower()}_predictions.csv"
        if not candidate.exists():
            continue
        pred_df = pd.read_csv(candidate, parse_dates=["date"])
        if not {"date", "predicted_price"}.issubset(pred_df.columns):
            continue
        predictions[model_name] = pd.Series(
            pred_df["predicted_price"].to_numpy(dtype="float64"),
            index=pred_df["date"],
            name=model_name,
        )
    return predictions


def build_ablation_table(
    comparison_table: pd.DataFrame,
    real_metrics: pd.DataFrame | None = None,
    extra_metrics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create an ablation-ready table from available experiment rows.

    Deep ablations that require retraining are intentionally represented as TODO rows
    so the paper can distinguish completed results from planned expensive runs.
    """
    variant_names = {
        "full_lstm_forest": "Full: RF selection + multi-task + derivative",
        "no_rf_selection": "No RF selection LSTM-Forest",
        "no_derivative_loss": "No derivative loss",
        "single_task": "Single-task regression only",
        "single_lstm": "Single LSTM",
    }
    rows = []
    real_metrics = real_metrics if real_metrics is not None and not real_metrics.empty else None
    extra_metrics = extra_metrics if extra_metrics is not None and not extra_metrics.empty else None
    for key, label in variant_names.items():
        if real_metrics is not None and key in real_metrics.index:
            rows.append({"variant": label, "status": "completed", **real_metrics.loc[key].to_dict()})
        elif label.startswith("Full:") and "LSTM-Forest" in comparison_table.index:
            rows.append({"variant": label, "status": "completed_from_existing_prediction", **comparison_table.loc["LSTM-Forest"].to_dict()})
        else:
            rows.append({"variant": label, "status": "pending_retrain_or_optional_dependency"})

    for variant in EXTRA_BENCHMARK_MODELS:
        if extra_metrics is not None and variant in extra_metrics.index:
            rows.append({"variant": variant, "status": "completed", **extra_metrics.loc[variant].to_dict()})
        else:
            rows.append({"variant": variant, "status": "pending_retrain_or_optional_dependency"})
    return pd.DataFrame(rows)


def build_trading_reports(df: pd.DataFrame, actual: pd.Series) -> dict:
    test_start = str(actual.index[0].date())
    test_end = str(actual.index[-1].date())
    signal_payload, signal_df = generate_signals(df, start_date=test_start, end_date=test_end)
    prices = signal_df.loc[actual.index, "avg"].astype("float64")
    outer_metrics = run_signal_backtest(
        prices,
        signal_payload.get("outer", []),
        transaction_cost_rate=0.001,
        slippage_rate=0.001,
    )
    all_metrics = run_signal_backtest(
        prices,
        signal_payload.get("outer", []) + signal_payload.get("inner", []),
        transaction_cost_rate=0.001,
        slippage_rate=0.001,
    )
    buy_hold_metrics = run_position_backtest(
        prices,
        build_buy_and_hold_position(prices.index),
        transaction_cost_rate=0.001,
        slippage_rate=0.001,
    )
    return {
        "outer_signal_strategy": outer_metrics["metrics"],
        "all_bollinger_signal_strategy": all_metrics["metrics"],
        "buy_and_hold": buy_hold_metrics,
        "outer_signal_count": len(signal_payload.get("outer", [])),
        "inner_signal_count": len(signal_payload.get("inner", [])),
    }


def generate_reports(output_dir: Path | None = None) -> dict[str, Path]:
    output_dir = output_dir or PROJECT_ROOT / "outputs" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _load_config()
    df = _load_dataset()
    proposed, actual = _load_proposed_prediction()
    predictions = {"LSTM-Forest": proposed}
    predictions.update(build_baseline_predictions(df, actual, config))
    predictions.update(load_extra_benchmark_predictions())

    comparison = build_comparison_table(predictions, actual, reference_model="Persistence")
    ablation = build_ablation_table(
        comparison,
        real_metrics=load_real_ablation_metrics(),
        extra_metrics=load_extra_benchmark_metrics(),
    )
    trading = build_trading_reports(df, actual)

    comparison_path = output_dir / "paper_model_comparison.csv"
    ablation_path = output_dir / "paper_ablation_table.csv"
    trading_path = output_dir / "paper_trading_backtest.json"
    comparison.to_csv(comparison_path, encoding="utf-8-sig")
    ablation.to_csv(ablation_path, index=False, encoding="utf-8-sig")
    trading_path.write_text(json.dumps(trading, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "comparison": comparison_path,
        "ablation": ablation_path,
        "trading": trading_path,
    }


if __name__ == "__main__":
    paths = generate_reports()
    for name, path in paths.items():
        print(f"{name}: {path}")
