from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import warnings
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from scripts.generate_paper_experiment_reports import _load_proposed_prediction
from scripts.run_real_ablation_experiments import _base_feature_cols, _select_features, load_config, load_dataset
from src.training.experiment_evaluation import build_comparison_table, build_sklearn_delta_predictor
from src.training.trainer import prepare_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["GRU", "Transformer", "GARCH", "XGBoost"]


class SequenceRegressor(nn.Module):
    """One-step normalized delta regressor for GRU and Transformer baselines."""

    def __init__(
        self,
        model_type: str,
        input_dim: int,
        window_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.model_type = model_type
        self.hidden_size = hidden_size
        if model_type == "GRU":
            self.encoder = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, 1),
            )
        elif model_type == "Transformer":
            nhead = 4 if hidden_size % 4 == 0 else 2
            self.input_projection = nn.Linear(input_dim, hidden_size)
            self.position_embedding = nn.Parameter(torch.zeros(1, window_size, hidden_size))
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=nhead,
                dim_feedforward=hidden_size * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, 1),
            )
        else:
            raise ValueError("model_type must be GRU or Transformer")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_type == "GRU":
            encoded, _ = self.encoder(x)
            features = encoded[:, -1, :]
        else:
            projected = self.input_projection(x)
            encoded = self.encoder(projected + self.position_embedding[:, : x.shape[1], :])
            features = encoded[:, -1, :]
        return self.head(features).squeeze(-1)


def _resolve_device(device: str | None) -> str:
    requested = device or load_config()["training"].get("device", "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def _normalized_delta(
    current_price: torch.Tensor,
    target_price: torch.Tensor,
    regression_mean: float,
    regression_std: float,
) -> torch.Tensor:
    return (target_price - current_price - regression_mean) / regression_std


def train_sequence_baseline(
    model_name: str,
    config: dict,
    df: pd.DataFrame,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_cols = _base_feature_cols(df)
    selected_feature_cols = _select_features(df, config, feature_cols)

    train_loader, val_loader, test_loader, scaler_info = prepare_data(
        df,
        window_size=config["data"]["window_size"],
        feature_cols=selected_feature_cols,
        target_col=config["data"]["target_col"],
        train_end=config["data"]["train_end"],
        val_end=config["data"]["val_end"],
    )

    training_config = copy.deepcopy(config["training"])
    device = _resolve_device(training_config.get("device"))
    regression_mean = float(scaler_info["regression_mean"])
    regression_std = float(scaler_info["regression_std"])
    model = SequenceRegressor(
        model_type=model_name,
        input_dim=len(selected_feature_cols),
        window_size=config["data"]["window_size"],
        hidden_size=config["model"].get("hidden_size", 64),
        num_layers=config["model"].get("num_layers", 2),
        dropout=config["model"].get("dropout", 0.2),
    ).to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=training_config.get("lr", 0.001),
        weight_decay=training_config.get("weight_decay", 0.0001),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = nn.MSELoss()

    best_state = None
    best_val_loss = float("inf")
    early_stop_counter = 0
    epochs = int(training_config.get("epochs", 50))
    patience = int(training_config.get("early_stop_patience", 10))

    print(f"\n[extra benchmark] training {model_name} on {device}")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_samples = 0
        for batch_x, _, _, _, batch_current, batch_target in train_loader:
            batch_x = batch_x.to(device)
            batch_current = batch_current.to(device)
            batch_target = batch_target.to(device)
            target = _normalized_delta(batch_current, batch_target, regression_mean, regression_std)

            optimizer.zero_grad()
            prediction = model(batch_x)
            loss = loss_fn(prediction, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * batch_x.shape[0]
            train_samples += batch_x.shape[0]
        train_loss /= train_samples

        val_loss, val_mae = evaluate_sequence_baseline(
            model,
            val_loader,
            device=device,
            regression_mean=regression_mean,
            regression_std=regression_std,
        )
        scheduler.step(val_loss)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_mae={val_mae:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        else:
            early_stop_counter += 1
        if early_stop_counter >= patience:
            print(f"Early stop at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    predictions, actuals = predict_sequence_baseline(
        model,
        test_loader,
        device=device,
        regression_mean=regression_mean,
        regression_std=regression_std,
    )
    return pd.DataFrame(
        {
            "model": model_name,
            "date": pd.to_datetime(list(scaler_info["test_dates"])),
            "predicted_price": predictions,
            "actual_price": actuals,
        }
    )


def evaluate_sequence_baseline(
    model: SequenceRegressor,
    data_loader,
    *,
    device: str,
    regression_mean: float,
    regression_std: float,
) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total_loss = 0.0
    total_abs_error = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch_x, _, _, _, batch_current, batch_target in data_loader:
            batch_x = batch_x.to(device)
            batch_current = batch_current.to(device)
            batch_target = batch_target.to(device)
            target = _normalized_delta(batch_current, batch_target, regression_mean, regression_std)
            prediction = model(batch_x)
            predicted_delta = prediction * regression_std + regression_mean
            predicted_price = batch_current + predicted_delta
            total_loss += loss_fn(prediction, target).item()
            total_abs_error += torch.abs(predicted_price - batch_target).sum().item()
            total_samples += batch_x.shape[0]
    return total_loss / total_samples, total_abs_error / total_samples


def predict_sequence_baseline(
    model: SequenceRegressor,
    data_loader,
    *,
    device: str,
    regression_mean: float,
    regression_std: float,
) -> tuple[list[float], list[float]]:
    model.eval()
    predictions = []
    actuals = []
    with torch.no_grad():
        for batch_x, _, _, _, batch_current, batch_target in data_loader:
            batch_x = batch_x.to(device)
            batch_current = batch_current.to(device)
            prediction = model(batch_x)
            predicted_delta = prediction * regression_std + regression_mean
            predicted_price = batch_current + predicted_delta
            predictions.extend(predicted_price.detach().cpu().numpy().reshape(-1).tolist())
            actuals.extend(batch_target.detach().cpu().numpy().reshape(-1).tolist())
    return predictions, actuals


def build_xgboost_prediction(df: pd.DataFrame, actual: pd.Series, config: dict) -> pd.Series:
    from xgboost import XGBRegressor

    feature_cols = _base_feature_cols(df)
    target_col = config["data"]["target_col"]
    test_index = actual.index
    train_df = df.loc[: test_index[0]].iloc[:-1].copy()
    test_df = df.loc[test_index].copy()
    predictor = build_sklearn_delta_predictor(
        feature_cols=feature_cols,
        estimator_factory=lambda: XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
    )
    return predictor(train_df, test_df, target_col).rename("XGBoost")


def build_garch_prediction(df: pd.DataFrame, actual: pd.Series, config: dict) -> pd.Series:
    from arch import arch_model

    target_col = config["data"]["target_col"]
    target = df[target_col].astype("float64")
    test_index = actual.index
    history = target.loc[: test_index[0]].iloc[:-1].copy()
    predictions = []
    warnings.filterwarnings("ignore")
    for date, actual_value in target.loc[test_index].items():
        current_price = float(history.iloc[-1])
        returns = history.pct_change().dropna() * 100.0
        if len(returns) < 50:
            forecast_price = current_price
        else:
            try:
                model = arch_model(returns, mean="AR", lags=1, vol="GARCH", p=1, q=1, rescale=False)
                fitted = model.fit(disp="off", show_warning=False)
                forecast_return = float(fitted.forecast(horizon=1, reindex=False).mean.iloc[-1, 0])
                forecast_price = current_price * (1.0 + forecast_return / 100.0)
            except Exception:
                forecast_price = current_price
        predictions.append(forecast_price)
        history.loc[date] = float(actual_value)
    return pd.Series(predictions, index=test_index, dtype="float64", name="GARCH")


def _prediction_frame_from_series(model_name: str, prediction: pd.Series, actual: pd.Series) -> pd.DataFrame:
    aligned = pd.concat([prediction.rename("predicted_price"), actual.rename("actual_price")], axis=1, join="inner").dropna()
    return pd.DataFrame(
        {
            "model": model_name,
            "date": aligned.index,
            "predicted_price": aligned["predicted_price"].to_numpy(dtype="float64"),
            "actual_price": aligned["actual_price"].to_numpy(dtype="float64"),
        }
    )


def run_extra_benchmark_experiments(
    models: list[str],
    *,
    epochs: int | None = None,
    device: str | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    output_dir = output_dir or PROJECT_ROOT / "outputs" / "reports" / "extra_benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config()
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
        config["training"]["early_stop_patience"] = min(
            int(config["training"].get("early_stop_patience", 10)),
            max(2, int(epochs)),
        )
    if device is not None:
        config["training"]["device"] = device

    df = load_dataset()
    _, actual = _load_proposed_prediction()
    prediction_paths = {}
    prediction_series = {}
    manifest = {
        "seed": seed,
        "epochs_override": epochs,
        "device_override": device,
        "models": {},
    }

    for model_name in models:
        if model_name in {"GRU", "Transformer"}:
            frame = train_sequence_baseline(model_name, config, df, seed=seed)
        elif model_name == "GARCH":
            frame = _prediction_frame_from_series(model_name, build_garch_prediction(df, actual, config), actual)
        elif model_name == "XGBoost":
            frame = _prediction_frame_from_series(model_name, build_xgboost_prediction(df, actual, config), actual)
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        path = output_dir / f"{model_name.lower()}_predictions.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        prediction_paths[model_name] = path
        prediction_series[model_name] = pd.Series(
            frame["predicted_price"].to_numpy(dtype="float64"),
            index=pd.to_datetime(frame["date"]),
            name=model_name,
        )
        manifest["models"][model_name] = {
            "prediction_path": str(path),
            "sample_count": int(len(frame)),
            "epochs": config["training"]["epochs"] if model_name in {"GRU", "Transformer"} else None,
            "device": _resolve_device(config["training"].get("device")) if model_name in {"GRU", "Transformer"} else None,
        }

    metrics_path = output_dir / "extra_benchmark_metrics.csv"
    table = build_comparison_table(prediction_series, actual)
    table.to_csv(metrics_path, encoding="utf-8-sig")
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"metrics": metrics_path, "manifest": manifest_path, **prediction_paths}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real GRU, Transformer, GARCH, and XGBoost benchmarks.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    paths = run_extra_benchmark_experiments(
        models=args.models,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")
