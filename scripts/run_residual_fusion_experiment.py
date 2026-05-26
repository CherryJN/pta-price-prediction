from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from scripts.run_real_ablation_experiments import _base_feature_cols, _select_features, load_config, load_dataset
from src.models.lstm_forest import create_lstm_forest
from src.training.experiment_evaluation import build_comparison_table
from src.training.residual_fusion import prepare_residual_fusion_data
from src.training.trainer import Trainer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_residual_fusion_config(
    base_config: dict,
    *,
    epochs: int | None = None,
    num_models: int | None = None,
    device: str | None = None,
    ridge_alpha: float = 1.0,
) -> dict:
    config = copy.deepcopy(base_config)
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
        config["training"]["early_stop_patience"] = min(
            int(config["training"].get("early_stop_patience", 10)),
            max(2, int(epochs)),
        )
    if num_models is not None:
        config["model"]["num_models"] = int(num_models)
    if device is not None:
        config["training"]["device"] = device

    config["model"]["target_mode"] = "delta"
    config["model"]["lambda_derivative"] = 0.0
    adaptive = config["training"].setdefault("adaptive_derivative", {})
    adaptive["enabled"] = False
    adaptive["base_weight"] = 0.0
    adaptive["low_weight"] = 0.0
    adaptive["high_weight"] = 0.0
    config.setdefault("residual_fusion", {})["ridge_alpha"] = float(ridge_alpha)
    return config


def prediction_frame_from_residual_outputs(
    *,
    dates,
    ridge_price,
    predicted_price,
    actual_price,
) -> pd.DataFrame:
    ridge_price = np.asarray(list(ridge_price), dtype="float64")
    predicted_price = np.asarray(list(predicted_price), dtype="float64")
    actual_price = np.asarray(list(actual_price), dtype="float64")
    return pd.DataFrame(
        {
            "date": pd.to_datetime(list(dates)),
            "ridge_price": ridge_price,
            "residual_price": predicted_price - ridge_price,
            "predicted_price": predicted_price,
            "actual_price": actual_price,
        }
    )


def train_and_predict_residual_fusion(config: dict, df: pd.DataFrame, *, seed: int = 42) -> pd.DataFrame:
    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_cols = _base_feature_cols(df)
    selected_feature_cols = _select_features(df, config, feature_cols)

    data = prepare_residual_fusion_data(
        df=df,
        feature_cols=selected_feature_cols,
        ridge_feature_cols=feature_cols,
        target_col=config["data"]["target_col"],
        train_end=config["data"]["train_end"],
        val_end=config["data"]["val_end"],
        window_size=config["data"]["window_size"],
        ridge_alpha=config.get("residual_fusion", {}).get("ridge_alpha", 1.0),
    )

    model_config = copy.deepcopy(config["model"])
    model_config["input_dim"] = len(selected_feature_cols)
    if config.get("feature_selection", {}).get("rf", {}).get("enabled", False):
        model_config["feature_indices"] = list(range(len(selected_feature_cols)))
        model_config["feature_subset_size"] = len(selected_feature_cols)

    training_config = copy.deepcopy(config["training"])
    training_config["price_mean"] = data.scaler_info["price_mean"]
    training_config["price_std"] = data.scaler_info["price_std"]
    training_config["regression_mean"] = data.scaler_info["regression_mean"]
    training_config["regression_std"] = data.scaler_info["regression_std"]

    model = create_lstm_forest(model_config)
    trainer = Trainer(model=model, config=training_config, device=training_config["device"])
    trainer.train(
        train_loader=data.train_loader,
        val_loader=data.val_loader,
        epochs=training_config["epochs"],
        early_stop_patience=training_config["early_stop_patience"],
    )

    predictions = []
    actuals = []
    trainer.model.eval()
    with torch.no_grad():
        for batch_x, _, _, _, batch_ridge_price, batch_target in data.test_loader:
            batch_x = batch_x.to(training_config["device"])
            batch_ridge_price = batch_ridge_price.to(training_config["device"])
            _, price_pred, _, _ = trainer.model(batch_x, batch_ridge_price, return_loss=False)
            predictions.extend(price_pred.detach().cpu().numpy().reshape(-1).tolist())
            actuals.extend(batch_target.detach().cpu().numpy().reshape(-1).tolist())

    return prediction_frame_from_residual_outputs(
        dates=data.scaler_info["test_dates"],
        ridge_price=data.scaler_info["ridge_baseline_prices_test"].to_numpy(dtype="float64"),
        predicted_price=predictions,
        actual_price=actuals,
    )


def run_residual_fusion_experiment(
    *,
    epochs: int | None = None,
    num_models: int | None = None,
    device: str | None = None,
    ridge_alpha: float = 1.0,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    output_dir = output_dir or PROJECT_ROOT / "outputs" / "reports" / "residual_fusion"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = build_residual_fusion_config(
        load_config(),
        epochs=epochs,
        num_models=num_models,
        device=device,
        ridge_alpha=ridge_alpha,
    )
    df = load_dataset()
    frame = train_and_predict_residual_fusion(config, df, seed=seed)

    prediction_path = output_dir / "residual_fusion_predictions.csv"
    frame.to_csv(prediction_path, index=False, encoding="utf-8-sig")

    actual = pd.Series(frame["actual_price"].to_numpy(dtype="float64"), index=pd.to_datetime(frame["date"]), name="actual")
    predictions = {
        "Ridge": pd.Series(frame["ridge_price"].to_numpy(dtype="float64"), index=actual.index, name="Ridge"),
        "ResidualFusion": pd.Series(frame["predicted_price"].to_numpy(dtype="float64"), index=actual.index, name="ResidualFusion"),
    }
    metrics = build_comparison_table(predictions, actual, reference_model="Ridge")
    metrics_path = output_dir / "residual_fusion_metrics.csv"
    metrics.to_csv(metrics_path, encoding="utf-8-sig")

    manifest = {
        "seed": seed,
        "epochs": config["training"]["epochs"],
        "num_models": config["model"]["num_models"],
        "device": config["training"]["device"],
        "ridge_alpha": ridge_alpha,
        "lambda_derivative": config["model"]["lambda_derivative"],
        "lambda_class": config["model"].get("lambda_class"),
        "lambda_direction": config["model"].get("lambda_direction"),
        "prediction_path": str(prediction_path),
        "metrics_path": str(metrics_path),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"predictions": prediction_path, "metrics": metrics_path, "manifest": manifest_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Ridge + LSTM-Forest residual fusion experiment.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-models", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    paths = run_residual_fusion_experiment(
        epochs=args.epochs,
        num_models=args.num_models,
        device=args.device,
        ridge_alpha=args.ridge_alpha,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")
