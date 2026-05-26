from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, TensorDataset

from src.training.trainer import prepare_data


@dataclass(frozen=True)
class ResidualFusionData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    scaler_info: dict
    ridge_model: Ridge
    ridge_baseline_prices: pd.Series


def fit_ridge_delta_baseline(
    *,
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    train_end: str,
    alpha: float = 1.0,
) -> Ridge:
    train_df = df.loc[: pd.to_datetime(train_end)].copy()
    if len(train_df) < 2:
        raise ValueError("train_df must contain at least two rows")

    x_train = train_df[feature_cols].astype("float64").iloc[:-1].to_numpy()
    prices = train_df[target_col].astype("float64")
    y_train = prices.iloc[1:].to_numpy() - prices.iloc[:-1].to_numpy()
    model = Ridge(alpha=float(alpha))
    model.fit(x_train, y_train)
    return model


def _previous_index_for_target_dates(df: pd.DataFrame, target_dates: Iterable) -> pd.Index:
    positions = df.index.get_indexer(pd.to_datetime(list(target_dates)))
    if (positions <= 0).any():
        raise ValueError("every target date must exist in df and have a previous row")
    return df.index[positions - 1]


def build_ridge_baseline_prices(
    *,
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    target_dates: Iterable,
    model: Ridge,
) -> pd.Series:
    target_index = pd.DatetimeIndex(pd.to_datetime(list(target_dates)))
    previous_index = _previous_index_for_target_dates(df, target_index)
    previous_rows = df.loc[previous_index]
    predicted_delta = model.predict(previous_rows[feature_cols].astype("float64").to_numpy())
    baseline_price = previous_rows[target_col].astype("float64").to_numpy() + predicted_delta
    return pd.Series(baseline_price, index=target_index, dtype="float64", name="ridge_baseline_price")


def compute_residual_regression_stats(actual_price: pd.Series, baseline_price: pd.Series) -> dict[str, float]:
    aligned = pd.concat(
        [actual_price.astype("float64").rename("actual"), baseline_price.astype("float64").rename("baseline")],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("actual_price and baseline_price have no overlap")
    residual = aligned["actual"] - aligned["baseline"]
    std = float(residual.std(ddof=1)) if len(residual) > 1 else 1.0
    return {
        "regression_mean": float(residual.mean()),
        "regression_std": std if std > 0 else 1.0,
    }


def _replace_current_price(loader: DataLoader, baseline_prices: np.ndarray) -> DataLoader:
    tensors = loader.dataset.tensors
    if len(tensors) != 6:
        raise ValueError("expected prepare_data TensorDataset with six tensors")
    if len(baseline_prices) != len(tensors[0]):
        raise ValueError("baseline_prices length must match loader dataset length")

    new_dataset = TensorDataset(
        tensors[0],
        tensors[1],
        tensors[2],
        tensors[3],
        torch.FloatTensor(baseline_prices.astype("float32")),
        tensors[5],
    )
    return DataLoader(new_dataset, batch_size=loader.batch_size, shuffle=False)


def prepare_residual_fusion_data(
    *,
    df: pd.DataFrame,
    feature_cols: list[str],
    ridge_feature_cols: list[str] | None = None,
    target_col: str,
    train_end: str,
    val_end: str,
    window_size: int,
    ridge_alpha: float = 1.0,
) -> ResidualFusionData:
    train_loader, val_loader, test_loader, scaler_info = prepare_data(
        df,
        window_size=window_size,
        feature_cols=feature_cols,
        target_col=target_col,
        train_end=train_end,
        val_end=val_end,
    )
    ridge_feature_cols = ridge_feature_cols or feature_cols
    ridge_model = fit_ridge_delta_baseline(
        df=df,
        feature_cols=ridge_feature_cols,
        target_col=target_col,
        train_end=train_end,
        alpha=ridge_alpha,
    )
    target_dates = pd.DatetimeIndex(pd.to_datetime(scaler_info["target_dates"]))
    baseline_prices = build_ridge_baseline_prices(
        df=df,
        feature_cols=ridge_feature_cols,
        target_col=target_col,
        target_dates=target_dates,
        model=ridge_model,
    )

    train_count = len(train_loader.dataset)
    val_count = len(val_loader.dataset)
    test_count = len(test_loader.dataset)
    baseline_values = baseline_prices.to_numpy(dtype="float64")
    train_baseline = baseline_values[:train_count]
    val_baseline = baseline_values[train_count : train_count + val_count]
    test_baseline = baseline_values[train_count + val_count : train_count + val_count + test_count]

    actual_prices = pd.Series(df.loc[target_dates, target_col].to_numpy(dtype="float64"), index=target_dates)
    residual_stats = compute_residual_regression_stats(
        actual_prices.iloc[:train_count],
        baseline_prices.iloc[:train_count],
    )
    scaler_info = dict(scaler_info)
    scaler_info.update(residual_stats)
    scaler_info["ridge_baseline_prices"] = baseline_prices
    scaler_info["ridge_baseline_prices_test"] = baseline_prices.iloc[-test_count:]

    return ResidualFusionData(
        train_loader=_replace_current_price(train_loader, train_baseline),
        val_loader=_replace_current_price(val_loader, val_baseline),
        test_loader=_replace_current_price(test_loader, test_baseline),
        scaler_info=scaler_info,
        ridge_model=ridge_model,
        ridge_baseline_prices=baseline_prices,
    )
