from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, mean_squared_error


@dataclass(frozen=True)
class RFFeatureSelectionResult:
    selected_features: list[str]
    selected_indices: list[int]
    importance_frame: pd.DataFrame
    cv_errors: dict[int, float]


def _coerce_feature_frame(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    feature_frame = df.loc[:, list(feature_cols)].apply(pd.to_numeric, errors="coerce")
    return feature_frame.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)


def _fit_importance_forest(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_estimators: int,
    random_state: int,
    max_depth: int | None,
    target_type: str,
) -> RandomForestRegressor:
    forest_cls = RandomForestClassifier if target_type == "direction" else RandomForestRegressor
    forest = forest_cls(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=max_depth,
        oob_score=True,
        bootstrap=True,
        n_jobs=-1,
    )
    forest.fit(X, y)
    return forest


def _score_top_k(
    X: pd.DataFrame,
    y: np.ndarray,
    ranked_features: list[str],
    *,
    k: int,
    n_estimators: int,
    random_state: int,
    max_depth: int | None,
    cv_splits: int,
    target_type: str,
) -> float:
    if len(X) <= cv_splits + 1:
        return float("inf")

    splitter = TimeSeriesSplit(n_splits=cv_splits)
    errors = []
    cols = ranked_features[:k]
    for train_idx, val_idx in splitter.split(X):
        model_cls = RandomForestClassifier if target_type == "direction" else RandomForestRegressor
        model = model_cls(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=max_depth,
            bootstrap=True,
            n_jobs=-1,
        )
        model.fit(X.iloc[train_idx][cols], y[train_idx])
        pred = model.predict(X.iloc[val_idx][cols])
        if target_type == "direction":
            errors.append(1.0 - accuracy_score(y[val_idx], pred))
        else:
            errors.append(mean_squared_error(y[val_idx], pred))
    return float(np.mean(errors))


def build_next_day_target(
    price: Sequence[float],
    *,
    target_type: str = "return",
    direction_epsilon: float = 0.001,
) -> pd.Series:
    prices = pd.Series(price, dtype="float64")
    next_return = prices.shift(-1) / prices - 1.0
    if target_type == "return":
        return next_return
    if target_type == "delta":
        return prices.shift(-1) - prices
    if target_type == "direction":
        return next_return.apply(
            lambda value: 0
            if value < -direction_epsilon
            else 2
            if value > direction_epsilon
            else 1
        )
    raise ValueError("target_type must be 'return', 'delta', or 'direction'")


def select_rf_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target: Sequence[float],
    *,
    max_features: int = 25,
    min_features: int = 1,
    n_estimators: int = 200,
    random_state: int = 42,
    max_depth: int | None = None,
    cv_splits: int = 3,
    target_type: str = "return",
) -> RFFeatureSelectionResult:
    """Select an RF-ranked feature subset before LSTM training.

    This follows the RF-LSTM paper's idea: train a random forest, rank variables
    by importance, evaluate ranked feature prefixes, and feed the best subset to
    the LSTM model.
    """

    if not feature_cols:
        raise ValueError("feature_cols must not be empty")
    if min_features <= 0:
        raise ValueError("min_features must be positive")

    if target_type not in {"return", "delta", "direction"}:
        raise ValueError("target_type must be 'return', 'delta', or 'direction'")

    X = _coerce_feature_frame(df, feature_cols)
    y_series = pd.Series(target).reset_index(drop=True)
    valid_mask = y_series.notna().to_numpy()
    X = X.iloc[valid_mask].reset_index(drop=True)
    if target_type == "direction":
        y = y_series.iloc[valid_mask].astype("int64").to_numpy()
    else:
        y = y_series.iloc[valid_mask].astype("float64").to_numpy()
    if len(X) != len(y):
        raise ValueError("df and target must have the same length")

    max_k = min(max_features, len(feature_cols))
    min_k = min(min_features, max_k)

    forest = _fit_importance_forest(
        X,
        y,
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=max_depth,
        target_type=target_type,
    )
    importance_frame = (
        pd.DataFrame({"feature": list(feature_cols), "importance": forest.feature_importances_})
        .sort_values(["importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranked_features = importance_frame["feature"].tolist()

    cv_errors = {}
    for k in range(min_k, max_k + 1):
        cv_errors[k] = _score_top_k(
            X,
            y,
            ranked_features,
            k=k,
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=max_depth,
            cv_splits=cv_splits,
            target_type=target_type,
        )

    best_k = min(cv_errors, key=lambda key: (cv_errors[key], key))
    selected_features = ranked_features[:best_k]
    feature_index = {feature: idx for idx, feature in enumerate(feature_cols)}
    selected_indices = [feature_index[feature] for feature in selected_features]

    return RFFeatureSelectionResult(
        selected_features=selected_features,
        selected_indices=selected_indices,
        importance_frame=importance_frame,
        cv_errors=cv_errors,
    )
