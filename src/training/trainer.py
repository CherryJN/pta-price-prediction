import copy
import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_forest import LSTMForest
from src.training.lag_metrics import evaluate_lag_metrics


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.stdout.reconfigure(encoding="utf-8")


def resolve_derivative_weight(target_prices, adaptive_config: Dict) -> float:
    """Choose the derivative regularization weight from recent price volatility."""
    base_weight = float(adaptive_config.get("base_weight", 0.0))
    if not adaptive_config or not adaptive_config.get("enabled", False):
        return base_weight

    prices = np.asarray(target_prices, dtype=np.float32)
    if prices.size == 0:
        return base_weight

    window = int(adaptive_config.get("window", prices.size))
    recent_prices = prices[-window:]
    volatility = float(np.std(recent_prices, ddof=0))

    low_threshold = float(adaptive_config.get("low_volatility_threshold", 0.0))
    high_threshold = float(adaptive_config.get("high_volatility_threshold", float("inf")))

    if volatility < low_threshold:
        return float(adaptive_config.get("low_weight", base_weight))
    if volatility > high_threshold:
        return float(adaptive_config.get("high_weight", base_weight))
    return base_weight


class Trainer:
    """Training loop for the LSTM-Forest model."""

    def __init__(self, model: LSTMForest, config: Dict, device: str = "cpu"):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.adaptive_derivative = config.get("adaptive_derivative", {})
        self.base_derivative_weight = float(
            self.adaptive_derivative.get("base_weight", self.model.loss_fn.lambda_derivative)
        )
        self.model.loss_fn.lambda_derivative = self.base_derivative_weight
        if "price_mean" in config and "price_std" in config:
            self.model.loss_fn.set_price_stats(config["price_mean"], config["price_std"])
        if hasattr(self.model, "set_regression_stats") and "regression_mean" in config and "regression_std" in config:
            self.model.set_regression_stats(
                regression_mean=config["regression_mean"],
                regression_std=config["regression_std"],
            )

        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get("lr", 0.001),
            weight_decay=config.get("weight_decay", 0.0001),
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_mae": [],
            "direction_acc": [],
            "derivative_weight": [],
            "val_avg_time_offset": [],
            "val_best_phase_offset": [],
        }
        self.best_model = None
        self.best_val_loss = float("inf")

    def _build_regression_target(
        self,
        batch_return: torch.Tensor,
        batch_current: torch.Tensor,
        batch_target: torch.Tensor,
    ) -> torch.Tensor:
        if getattr(self.model.loss_fn, "target_mode", "return") == "delta":
            return batch_target - batch_current
        return batch_return

    def _resolve_derivative_reference(
        self,
        batch_return: torch.Tensor,
        batch_current: torch.Tensor,
        batch_target: torch.Tensor,
    ) -> np.ndarray:
        volatility_source = self.adaptive_derivative.get("volatility_source", "auto")
        target_mode = getattr(self.model.loss_fn, "target_mode", "return")
        derivative_mode = getattr(self.model.loss_fn, "derivative_mode", "price")

        if volatility_source == "price":
            reference = batch_target
        elif volatility_source == "regression":
            reference = self._build_regression_target(batch_return, batch_current, batch_target)
        elif target_mode == "delta" or derivative_mode == "return":
            reference = self._build_regression_target(batch_return, batch_current, batch_target)
        else:
            reference = batch_target

        return reference.detach().cpu().numpy()

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        early_stop_patience: int = 10,
    ) -> Dict:
        print("=" * 60)
        print("Start training LSTM-Forest")
        print("=" * 60)
        print(
            "Loss: "
            f"{self.model.loss_fn.lambda_price}*MSE(price) + "
            f"{self.model.loss_fn.lambda_return}*MSE(return) + "
            f"{self.model.loss_fn.lambda_class}*CE(direction) + "
            f"{self.model.loss_fn.lambda_derivative}*MSE(derivative) + "
            f"{getattr(self.model.loss_fn, 'lambda_direction', 0.0)}*Sign(direction) + "
            f"{getattr(self.model.loss_fn, 'lambda_turning', 0.0)}*MSE(turning)"
        )

        early_stop_counter = 0

        for epoch in range(epochs):
            train_loss = 0.0
            train_samples = 0
            derivative_weights = []

            self.model.train()
            for batch_x, batch_return, batch_price, batch_direction, batch_current, batch_target in train_loader:
                batch_x = batch_x.to(self.device)
                batch_return = batch_return.to(self.device)
                batch_price = batch_price.to(self.device)
                batch_direction = batch_direction.to(self.device)
                batch_current = batch_current.to(self.device)
                batch_target = batch_target.to(self.device)
                regression_target = self._build_regression_target(batch_return, batch_current, batch_target)
                current_derivative_weight = resolve_derivative_weight(
                    self._resolve_derivative_reference(batch_return, batch_current, batch_target),
                    {**self.adaptive_derivative, "base_weight": self.base_derivative_weight},
                )
                self.model.loss_fn.lambda_derivative = current_derivative_weight
                derivative_weights.append(current_derivative_weight)

                self.optimizer.zero_grad()
                _, _, _, info = self.model(
                    x=batch_x,
                    current_price=batch_current,
                    return_target=regression_target,
                    price_target=batch_price,
                    direction_target=batch_direction,
                    target_price=batch_target,
                    return_loss=True,
                )

                loss = info["loss"]
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_loss += loss.item() * batch_x.shape[0]
                train_samples += batch_x.shape[0]

            train_loss /= train_samples

            val_loss, val_mae, direction_acc, lag_metrics = self.evaluate(val_loader)
            self.scheduler.step(val_loss)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_mae"].append(val_mae)
            self.history["direction_acc"].append(direction_acc)
            self.history["derivative_weight"].append(
                float(np.mean(derivative_weights)) if derivative_weights else self.base_derivative_weight
            )
            self.history["val_avg_time_offset"].append(lag_metrics["avg_time_offset"])
            self.history["val_best_phase_offset"].append(lag_metrics["best_phase_offset"])

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{epochs}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}, MAE: {val_mae:.2f}")
                print(f"  Direction Acc: {direction_acc:.2%}")
                print(
                    "  Derivative Weight: "
                    f"{self.history['derivative_weight'][-1]:.4f}, "
                    f"Avg Time Offset: {lag_metrics['avg_time_offset']:.2f}, "
                    f"Best Phase Offset: {lag_metrics['best_phase_offset']}"
                )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model = copy.deepcopy(self.model.state_dict())
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            if early_stop_counter >= early_stop_patience:
                print(f"\nEarly stop at epoch {epoch + 1}")
                break

        if self.best_model:
            self.model.load_state_dict(self.best_model)

        print("\nTraining complete")
        print(f"Best val loss: {self.best_val_loss:.4f}")
        return self.history

    def evaluate(self, data_loader: DataLoader) -> Tuple[float, float, float, Dict]:
        self.model.eval()

        total_loss = 0.0
        total_mae = 0.0
        total_samples = 0
        correct_direction = 0
        price_predictions = []
        target_prices = []

        with torch.no_grad():
            for batch_x, batch_return, batch_price, batch_direction, batch_current, batch_target in data_loader:
                batch_x = batch_x.to(self.device)
                batch_return = batch_return.to(self.device)
                batch_price = batch_price.to(self.device)
                batch_direction = batch_direction.to(self.device)
                batch_current = batch_current.to(self.device)
                batch_target = batch_target.to(self.device)
                regression_target = self._build_regression_target(batch_return, batch_current, batch_target)
                current_derivative_weight = resolve_derivative_weight(
                    self._resolve_derivative_reference(batch_return, batch_current, batch_target),
                    {**self.adaptive_derivative, "base_weight": self.base_derivative_weight},
                )
                self.model.loss_fn.lambda_derivative = current_derivative_weight

                _, price_pred, direction_probs, info = self.model(
                    x=batch_x,
                    current_price=batch_current,
                    return_target=regression_target,
                    price_target=batch_price,
                    direction_target=batch_direction,
                    target_price=batch_target,
                    return_loss=True,
                )

                total_loss += info["loss"].item() * batch_x.shape[0]
                total_mae += torch.abs(price_pred - batch_target).mean().item() * batch_x.shape[0]

                direction_pred = torch.argmax(direction_probs, dim=-1)
                correct_direction += (direction_pred == batch_direction).sum().item()
                total_samples += batch_x.shape[0]
                price_predictions.append(price_pred.detach().cpu().numpy().reshape(-1))
                target_prices.append(batch_target.detach().cpu().numpy().reshape(-1))

        avg_loss = total_loss / total_samples
        avg_mae = total_mae / total_samples
        direction_acc = correct_direction / total_samples
        lag_metrics = evaluate_lag_metrics(
            np.concatenate(price_predictions),
            np.concatenate(target_prices),
        )
        return avg_loss, avg_mae, direction_acc, lag_metrics

    def save_model(self, path: str):
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": self.history,
                "best_val_loss": self.best_val_loss,
                "config": self.config,
            },
            path,
        )
        print(f"Model saved: {path}")


def prepare_data(
    df: pd.DataFrame,
    window_size: int = 30,
    feature_cols: list = None,
    target_col: str = "avg",
    train_end: str = "2024-12-31",
    val_end: str = "2025-12-31",
) -> Tuple:
    """Prepare chronological one-step forecasting datasets."""

    print("\n[Prepare data]")

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ["date", "symbol"]]

    print(f"  Feature count: {len(feature_cols)}")

    data = df[feature_cols].values.astype(np.float32)
    dates = df.index.values
    prices = df[target_col].values.astype(np.float32)

    train_end_date = pd.to_datetime(train_end)
    val_end_date = pd.to_datetime(val_end)

    train_boundary = 0
    for i in range(window_size, len(prices) - 1):
        target_date = pd.to_datetime(dates[i + 1])
        if target_date <= train_end_date:
            train_boundary = i + 1

    train_data = data[:train_boundary]
    train_prices = prices[:train_boundary]

    price_mean = train_prices.mean()
    price_std = train_prices.std()

    normalized_data = data.copy()
    price_cols = [
        c
        for c in feature_cols
        if any(token in c.lower() for token in ["avg", "open", "high", "low", "close", "settle"])
    ]

    col_stats = {}
    for idx, col in enumerate(feature_cols):
        col_train_data = train_data[:, idx]
        col_stats[col] = {
            "mean": col_train_data.mean(),
            "std": col_train_data.std() if col_train_data.std() > 0 else 1.0,
        }

    for idx, col in enumerate(feature_cols):
        col_data = data[:, idx]
        if col in price_cols:
            normalized_data[:, idx] = (col_data - price_mean) / price_std
        else:
            normalized_data[:, idx] = (col_data - col_stats[col]["mean"]) / col_stats[col]["std"]

    x_windows = []
    y_returns = []
    y_prices = []
    y_directions = []
    current_prices = []
    target_prices = []
    target_dates = []

    for i in range(window_size, len(normalized_data) - 1):
        x_windows.append(normalized_data[i - window_size + 1 : i + 1])

        current_price = prices[i]
        target_price = prices[i + 1]
        target_return = (target_price - current_price) / current_price

        y_returns.append(target_return)
        y_prices.append((target_price - price_mean) / price_std)
        current_prices.append(current_price)
        target_prices.append(target_price)

        if target_return < -0.001:
            direction = 0
        elif target_return > 0.001:
            direction = 2
        else:
            direction = 1
        y_directions.append(direction)
        target_dates.append(dates[i + 1])

    x_windows = np.array(x_windows)
    y_returns = np.array(y_returns)
    y_prices = np.array(y_prices)
    y_directions = np.array(y_directions)
    current_prices = np.array(current_prices)
    target_prices = np.array(target_prices)
    y_deltas = target_prices - current_prices

    print(f"  Window samples: {len(x_windows)}")

    train_idx = 0
    val_idx = 0
    for idx, target_date in enumerate(target_dates):
        date = pd.to_datetime(target_date)
        if date <= train_end_date:
            train_idx = idx + 1
        elif date <= val_end_date:
            val_idx = idx + 1

    x_train = x_windows[:train_idx]
    y_train_return = y_returns[:train_idx]
    y_train_price = y_prices[:train_idx]
    y_train_dir = y_directions[:train_idx]
    train_current = current_prices[:train_idx]
    train_target = target_prices[:train_idx]
    y_train_delta = y_deltas[:train_idx]

    x_val = x_windows[train_idx:val_idx]
    y_val_return = y_returns[train_idx:val_idx]
    y_val_price = y_prices[train_idx:val_idx]
    y_val_dir = y_directions[train_idx:val_idx]
    val_current = current_prices[train_idx:val_idx]
    val_target = target_prices[train_idx:val_idx]

    x_test = x_windows[val_idx:]
    y_test_return = y_returns[val_idx:]
    y_test_price = y_prices[val_idx:]
    y_test_dir = y_directions[val_idx:]
    test_current = current_prices[val_idx:]
    test_target = target_prices[val_idx:]
    test_dates = target_dates[val_idx:]

    print(f"  Train samples: {len(x_train)}")
    print(f"  Val samples: {len(x_val)}")
    print(f"  Test samples: {len(x_test)}")
    print(f"  Test date range: {test_dates[0]} ~ {test_dates[-1]}")

    batch_size = 32
    train_loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(x_train),
            torch.FloatTensor(y_train_return),
            torch.FloatTensor(y_train_price),
            torch.LongTensor(y_train_dir),
            torch.FloatTensor(train_current),
            torch.FloatTensor(train_target),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(x_val),
            torch.FloatTensor(y_val_return),
            torch.FloatTensor(y_val_price),
            torch.LongTensor(y_val_dir),
            torch.FloatTensor(val_current),
            torch.FloatTensor(val_target),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(x_test),
            torch.FloatTensor(y_test_return),
            torch.FloatTensor(y_test_price),
            torch.LongTensor(y_test_dir),
            torch.FloatTensor(test_current),
            torch.FloatTensor(test_target),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    scaler_info = {
        "price_mean": price_mean,
        "price_std": price_std,
        "regression_mean": float(y_train_delta.mean()) if len(y_train_delta) > 0 else 0.0,
        "regression_std": float(y_train_delta.std()) if len(y_train_delta) > 0 and float(y_train_delta.std()) > 0 else 1.0,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "window_size": window_size,
        "target_dates": list(target_dates),
        "test_dates": test_dates,
        "test_current_prices": test_current,
    }

    return train_loader, val_loader, test_loader, scaler_info
