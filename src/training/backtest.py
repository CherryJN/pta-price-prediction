from __future__ import annotations

import copy
from typing import Callable, Dict, List, Type

import numpy as np
import pandas as pd
import torch

from src.training.lag_metrics import evaluate_lag_metrics
from src.training.residual_svr import ScaledLinearSVR, optimize_linear_svr_with_pso
from src.training.trainer import Trainer, prepare_data
from src.models.lstm_forest import create_lstm_forest
from src.preprocessing.rf_feature_selection import build_next_day_target, select_rf_features


PredictorFn = Callable[[pd.DataFrame, pd.DataFrame, str], pd.Series]


def _collect_model_predictions(model, data_loader, device: str) -> Dict[str, np.ndarray]:
    predictions = {"base_price": [], "current_price": [], "target_price": []}
    model.eval()
    with torch.no_grad():
        for batch_x, _, _, _, batch_current, batch_target in data_loader:
            batch_x = batch_x.to(device)
            batch_current = batch_current.to(device)
            _, price_pred, _, _ = model(batch_x, batch_current, return_loss=False)
            predictions["base_price"].append(price_pred.detach().cpu().numpy().reshape(-1))
            predictions["current_price"].append(batch_current.detach().cpu().numpy().reshape(-1))
            predictions["target_price"].append(batch_target.detach().cpu().numpy().reshape(-1))

    return {key: np.concatenate(value) if value else np.array([], dtype=np.float64) for key, value in predictions.items()}


def _build_residual_feature_matrix(current_price: np.ndarray, base_price: np.ndarray) -> np.ndarray:
    base_delta = base_price - current_price
    return np.column_stack([base_price, base_delta, current_price]).astype("float64")


def persistence_baseline_predict(history: pd.Series, future_actual: pd.Series) -> pd.Series:
    """One-step persistence baseline using the latest available realized price each day."""
    if history.empty:
        raise ValueError("history must contain at least one observed value")

    shifted_future = future_actual.shift(1)
    shifted_future.iloc[0] = float(history.iloc[-1])
    return shifted_future.astype("float64")


def summarize_backtest_results(window_results: List[Dict]) -> Dict[str, float]:
    """Average numeric window metrics into a compact backtest summary."""
    if not window_results:
        return {"num_windows": 0}

    numeric_keys = []
    for key, value in window_results[0].items():
        if isinstance(value, (int, float)):
            numeric_keys.append(key)

    summary = {"num_windows": len(window_results)}
    for key in numeric_keys:
        summary[f"avg_{key}"] = sum(float(row[key]) for row in window_results) / len(window_results)
    return summary


def build_lstm_forest_predictor(
    feature_cols: List[str],
    data_config: Dict,
    model_config: Dict,
    training_config: Dict,
    validation_size: int,
    prepare_data_fn: Callable = prepare_data,
    model_factory: Callable = create_lstm_forest,
    trainer_cls: Type[Trainer] = Trainer,
) -> PredictorFn:
    """Build a project-specific predictor that retrains LSTM-Forest on each walk-forward window."""

    if validation_size <= 0:
        raise ValueError("validation_size must be positive")

    def predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> pd.Series:
        if len(train_df) <= validation_size:
            raise ValueError("train window must be larger than validation_size")

        combined_df = pd.concat([train_df, test_df]).copy()
        train_end_date = train_df.index[-validation_size - 1]
        val_end_date = train_df.index[-1]
        window_feature_cols = list(feature_cols)
        rf_config = model_config.get("rf_feature_selection", {})
        if rf_config.get("enabled", False):
            rf_target = build_next_day_target(
                train_df[target_col],
                target_type=rf_config.get("target_type", "return"),
                direction_epsilon=model_config.get("direction_epsilon", 0.001),
            )
            rf_result = select_rf_features(
                df=train_df,
                feature_cols=feature_cols,
                target=rf_target,
                max_features=rf_config.get("max_features", model_config.get("feature_subset_size", 30)),
                min_features=rf_config.get("min_features", 20),
                n_estimators=rf_config.get("n_estimators", 200),
                random_state=rf_config.get("random_state", 42),
                max_depth=rf_config.get("max_depth"),
                cv_splits=rf_config.get("cv_splits", 3),
                target_type=rf_config.get("target_type", "return"),
            )
            window_feature_cols = rf_result.selected_features

        train_loader, val_loader, test_loader, scaler_info = prepare_data_fn(
            df=combined_df,
            window_size=data_config["window_size"],
            feature_cols=window_feature_cols,
            target_col=target_col,
            train_end=str(pd.Timestamp(train_end_date).date()),
            val_end=str(pd.Timestamp(val_end_date).date()),
        )

        window_model_config = copy.deepcopy(model_config)
        window_model_config["input_dim"] = len(window_feature_cols)
        if rf_config.get("enabled", False):
            window_model_config["feature_indices"] = list(range(len(window_feature_cols)))
            window_model_config["feature_subset_size"] = len(window_feature_cols)

        window_training_config = copy.deepcopy(training_config)
        window_training_config["price_mean"] = scaler_info["price_mean"]
        window_training_config["price_std"] = scaler_info["price_std"]
        window_training_config["regression_mean"] = scaler_info["regression_mean"]
        window_training_config["regression_std"] = scaler_info["regression_std"]

        model = model_factory(window_model_config)
        trainer = trainer_cls(model=model, config=window_training_config, device=window_training_config["device"])
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=window_training_config["epochs"],
            early_stop_patience=window_training_config["early_stop_patience"],
        )

        predictions = []
        trainer.model.eval()
        with torch.no_grad():
            for batch_x, _, _, _, batch_current, _ in test_loader:
                batch_x = batch_x.to(window_training_config["device"])
                batch_current = batch_current.to(window_training_config["device"])
                _, price_pred, _, _ = trainer.model(batch_x, batch_current, return_loss=False)
                predictions.extend(price_pred.detach().cpu().numpy().reshape(-1).tolist())

        return pd.Series(predictions, index=pd.Index(scaler_info["test_dates"]), dtype="float64")

    return predictor


def build_single_lstm_predictor(
    feature_cols: List[str],
    data_config: Dict,
    model_config: Dict,
    training_config: Dict,
    validation_size: int,
    predictor_builder: Callable = build_lstm_forest_predictor,
) -> PredictorFn:
    """Build a single-model full-feature LSTM baseline on top of the existing training pipeline."""
    single_model_config = copy.deepcopy(model_config)
    single_model_config["num_models"] = 1
    single_model_config["feature_subset_size"] = len(feature_cols)

    return predictor_builder(
        feature_cols=feature_cols,
        data_config=data_config,
        model_config=single_model_config,
        training_config=training_config,
        validation_size=validation_size,
    )


def build_pso_svr_delta_predictor(
    feature_cols: List[str],
    residual_svr_config: Dict | None = None,
    residual_search_fn: Callable = optimize_linear_svr_with_pso,
    residual_regressor_factory: Callable = lambda params: ScaledLinearSVR(**params),
) -> PredictorFn:
    """Build a PSO-tuned linear SVR baseline that predicts next-day price delta directly."""

    residual_svr_config = dict(residual_svr_config or {})

    def predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> pd.Series:
        if len(train_df) < 2:
            raise ValueError("train_df must contain at least two rows for delta SVR predictor")

        train_features = train_df[feature_cols].astype("float64").iloc[:-1].to_numpy()
        train_current = train_df[target_col].astype("float64").iloc[:-1].to_numpy()
        train_next = train_df[target_col].astype("float64").iloc[1:].to_numpy()
        train_delta = train_next - train_current

        residual_params = residual_search_fn(
            X=train_features,
            y=train_delta,
            current_price=train_current,
            base_price=train_current,
            config=residual_svr_config,
        )
        regressor = residual_regressor_factory(residual_params)
        regressor.fit(train_features, train_delta)

        rolling_features = pd.concat([train_df.iloc[[-1]], test_df.iloc[:-1]])[feature_cols].astype("float64").to_numpy()
        rolling_current = pd.concat([train_df.iloc[[-1]], test_df.iloc[:-1]])[target_col].astype("float64").to_numpy()
        pred_delta = regressor.predict(rolling_features)
        pred_price = rolling_current + pred_delta
        return pd.Series(pred_price, index=test_df.index, dtype="float64")

    return predictor


def build_pso_svr_residual_predictor(
    feature_cols: List[str],
    data_config: Dict,
    model_config: Dict,
    training_config: Dict,
    validation_size: int,
    residual_svr_config: Dict | None = None,
    prepare_data_fn: Callable = prepare_data,
    model_factory: Callable = create_lstm_forest,
    trainer_cls: Type[Trainer] = Trainer,
    residual_search_fn: Callable = optimize_linear_svr_with_pso,
    residual_regressor_factory: Callable = lambda params: ScaledLinearSVR(**params),
) -> PredictorFn:
    """Build a residual-correction predictor using LSTM-Forest base forecasts and PSO-tuned linear SVR."""

    if validation_size <= 0:
        raise ValueError("validation_size must be positive")

    residual_svr_config = dict(residual_svr_config or {})

    def predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> pd.Series:
        if len(train_df) <= validation_size:
            raise ValueError("train window must be larger than validation_size")

        combined_df = pd.concat([train_df, test_df]).copy()
        train_end_date = train_df.index[-validation_size - 1]
        val_end_date = train_df.index[-1]

        train_loader, val_loader, test_loader, scaler_info = prepare_data_fn(
            df=combined_df,
            window_size=data_config["window_size"],
            feature_cols=feature_cols,
            target_col=target_col,
            train_end=str(pd.Timestamp(train_end_date).date()),
            val_end=str(pd.Timestamp(val_end_date).date()),
        )

        window_model_config = copy.deepcopy(model_config)
        window_model_config["input_dim"] = len(feature_cols)

        window_training_config = copy.deepcopy(training_config)
        window_training_config["price_mean"] = scaler_info["price_mean"]
        window_training_config["price_std"] = scaler_info["price_std"]
        window_training_config["regression_mean"] = scaler_info["regression_mean"]
        window_training_config["regression_std"] = scaler_info["regression_std"]

        model = model_factory(window_model_config)
        trainer = trainer_cls(model=model, config=window_training_config, device=window_training_config["device"])
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=window_training_config["epochs"],
            early_stop_patience=window_training_config["early_stop_patience"],
        )

        val_predictions = _collect_model_predictions(trainer.model, val_loader, window_training_config["device"])
        test_predictions = _collect_model_predictions(trainer.model, test_loader, window_training_config["device"])
        base_test_price = test_predictions["base_price"]

        if len(val_predictions["base_price"]) < 2:
            return pd.Series(base_test_price, index=pd.Index(scaler_info["test_dates"]), dtype="float64")

        residual_features = _build_residual_feature_matrix(
            current_price=val_predictions["current_price"],
            base_price=val_predictions["base_price"],
        )
        residual_targets = val_predictions["target_price"] - val_predictions["base_price"]

        residual_params = residual_search_fn(
            X=residual_features,
            y=residual_targets,
            current_price=val_predictions["current_price"],
            base_price=val_predictions["base_price"],
            config=residual_svr_config,
        )
        residual_regressor = residual_regressor_factory(residual_params)
        residual_regressor.fit(residual_features, residual_targets)

        test_features = _build_residual_feature_matrix(
            current_price=test_predictions["current_price"],
            base_price=base_test_price,
        )
        corrected_test_price = base_test_price + residual_regressor.predict(test_features)
        return pd.Series(corrected_test_price, index=pd.Index(scaler_info["test_dates"]), dtype="float64")

    return predictor


def build_linear_regression_predictor(feature_cols: List[str], ridge_alpha: float = 1e-6) -> PredictorFn:
    """Build a rolling one-step linear regression baseline using the previous day's observed features."""
    if ridge_alpha < 0:
        raise ValueError("ridge_alpha must be non-negative")

    def predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> pd.Series:
        train_features = train_df[feature_cols].astype("float64")
        train_targets = train_df[target_col].astype("float64")

        x_train = train_features.iloc[:-1].to_numpy()
        y_train = train_targets.iloc[1:].to_numpy()
        if len(x_train) == 0:
            raise ValueError("train_df must contain at least two rows for linear regression baseline")

        design = np.column_stack([np.ones(len(x_train)), x_train])
        lhs = design.T @ design
        if ridge_alpha > 0:
            lhs = lhs + ridge_alpha * np.eye(lhs.shape[0])
            lhs[0, 0] -= ridge_alpha
        rhs = design.T @ y_train
        coefficients = np.linalg.solve(lhs, rhs)

        rolling_features = pd.concat([train_df.iloc[[-1]], test_df.iloc[:-1]])[feature_cols].astype("float64")
        rolling_design = np.column_stack([np.ones(len(rolling_features)), rolling_features.to_numpy()])
        prediction = rolling_design @ coefficients
        return pd.Series(prediction, index=test_df.index, dtype="float64")

    return predictor


def run_walk_forward_backtest(
    df: pd.DataFrame,
    target_col: str,
    train_window: int,
    test_window: int,
    step_size: int,
    predictor: PredictorFn,
) -> Dict[str, List[Dict] | Dict[str, float]]:
    """Run a walk-forward backtest against the persistence baseline."""
    if train_window <= 0 or test_window <= 0 or step_size <= 0:
        raise ValueError("train_window, test_window, and step_size must be positive")

    if len(df) < train_window + test_window:
        raise ValueError("dataset is too short for the requested walk-forward split")

    window_results: List[Dict] = []

    for train_end in range(train_window, len(df) - test_window + 1, step_size):
        train_df = df.iloc[train_end - train_window : train_end].copy()
        test_df = df.iloc[train_end : train_end + test_window].copy()

        actual = test_df[target_col].astype("float64")
        model_pred = predictor(train_df.copy(), test_df.copy(), target_col).astype("float64")
        if len(model_pred) != len(test_df):
            raise ValueError("predictor must return one prediction per test row")
        model_pred.index = test_df.index

        baseline_pred = persistence_baseline_predict(history=train_df[target_col], future_actual=actual)

        model_metrics = evaluate_lag_metrics(model_pred.to_numpy(), actual.to_numpy())
        baseline_metrics = evaluate_lag_metrics(baseline_pred.to_numpy(), actual.to_numpy())

        window_results.append(
            {
                "window_id": len(window_results) + 1,
                "train_end": train_df.index[-1],
                "test_start": test_df.index[0],
                "test_end": test_df.index[-1],
                "model_mae": model_metrics["mae"],
                "baseline_mae": baseline_metrics["mae"],
                "model_rmse": model_metrics["rmse"],
                "baseline_rmse": baseline_metrics["rmse"],
                "model_direction_accuracy": model_metrics["direction_accuracy"],
                "baseline_direction_accuracy": baseline_metrics["direction_accuracy"],
                "model_best_phase_offset": model_metrics["best_phase_offset"],
                "baseline_best_phase_offset": baseline_metrics["best_phase_offset"],
                "model_avg_time_offset": model_metrics["avg_time_offset"],
                "baseline_avg_time_offset": baseline_metrics["avg_time_offset"],
            }
        )

    return {
        "window_results": window_results,
        "summary": summarize_backtest_results(window_results),
    }
