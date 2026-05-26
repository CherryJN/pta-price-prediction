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
import yaml

from src.models.lstm_forest import create_lstm_forest
from src.preprocessing.rf_feature_selection import build_next_day_target, select_rf_features
from src.training.experiment_evaluation import build_comparison_table
from src.training.trainer import Trainer, prepare_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VARIANTS = [
    "full_lstm_forest",
    "no_rf_selection",
    "no_derivative_loss",
    "single_task",
    "single_lstm",
]


def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / "full_dataset.csv", parse_dates=["date"], index_col="date")


def build_ablation_variant_configs(
    base_config: dict,
    *,
    epochs: int | None = None,
    num_models: int | None = None,
    device: str | None = None,
) -> dict[str, dict]:
    """Return real-trainable LSTM-Forest ablation configs."""
    variants = {}
    for name in DEFAULT_VARIANTS:
        cfg = copy.deepcopy(base_config)
        if epochs is not None:
            cfg["training"]["epochs"] = int(epochs)
            cfg["training"]["early_stop_patience"] = min(int(cfg["training"].get("early_stop_patience", 10)), max(2, int(epochs)))
        if num_models is not None:
            cfg["model"]["num_models"] = int(num_models)
        if device is not None:
            cfg["training"]["device"] = device

        if name == "no_rf_selection":
            cfg.setdefault("feature_selection", {}).setdefault("rf", {})["enabled"] = False
            cfg["model"].pop("feature_indices", None)
        elif name == "no_derivative_loss":
            cfg["model"]["lambda_derivative"] = 0.0
            adaptive = cfg["training"].setdefault("adaptive_derivative", {})
            adaptive["enabled"] = False
            adaptive["base_weight"] = 0.0
            adaptive["low_weight"] = 0.0
            adaptive["high_weight"] = 0.0
        elif name == "single_task":
            cfg["model"]["lambda_class"] = 0.0
            cfg["model"]["lambda_direction"] = 0.0
            cfg["model"]["lambda_turning"] = 0.0
        elif name == "single_lstm":
            cfg["model"]["num_models"] = 1

        variants[name] = cfg
    return variants


def _base_feature_cols(df: pd.DataFrame) -> list[str]:
    excluded = {"date", "symbol", "market_states", "spot_source"}
    return [col for col in df.columns if col not in excluded]


def _select_features(df: pd.DataFrame, config: dict, feature_cols: list[str]) -> list[str]:
    rf_config = config.get("feature_selection", {}).get("rf", {})
    if not rf_config.get("enabled", False):
        return list(feature_cols)

    train_end_date = pd.to_datetime(config["data"]["train_end"])
    train_df = df.loc[:train_end_date].copy()
    target = build_next_day_target(
        train_df[config["data"]["target_col"]],
        target_type=rf_config.get("target_type", "return"),
        direction_epsilon=config["model"].get("direction_epsilon", 0.001),
    )
    result = select_rf_features(
        df=train_df,
        feature_cols=feature_cols,
        target=target,
        max_features=rf_config.get("max_features", config["model"].get("feature_subset_size", 30)),
        min_features=rf_config.get("min_features", 20),
        n_estimators=rf_config.get("n_estimators", 300),
        random_state=rf_config.get("random_state", 42),
        max_depth=rf_config.get("max_depth"),
        cv_splits=rf_config.get("cv_splits", 3),
        target_type=rf_config.get("target_type", "return"),
    )
    return result.selected_features


def prediction_frame_from_outputs(
    *,
    variant: str,
    dates,
    predicted,
    actual,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variant": variant,
            "date": pd.to_datetime(list(dates)),
            "predicted_price": list(predicted),
            "actual_price": list(actual),
        }
    )


def train_and_predict_variant(variant: str, config: dict, df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_cols = _base_feature_cols(df)
    selected_feature_cols = _select_features(df, config, feature_cols)

    model_config = copy.deepcopy(config["model"])
    model_config["input_dim"] = len(selected_feature_cols)
    if config.get("feature_selection", {}).get("rf", {}).get("enabled", False):
        model_config["feature_indices"] = list(range(len(selected_feature_cols)))
        model_config["feature_subset_size"] = len(selected_feature_cols)

    train_loader, val_loader, test_loader, scaler_info = prepare_data(
        df,
        window_size=config["data"]["window_size"],
        feature_cols=selected_feature_cols,
        target_col=config["data"]["target_col"],
        train_end=config["data"]["train_end"],
        val_end=config["data"]["val_end"],
    )

    training_config = copy.deepcopy(config["training"])
    training_config["price_mean"] = scaler_info["price_mean"]
    training_config["price_std"] = scaler_info["price_std"]
    training_config["regression_mean"] = scaler_info["regression_mean"]
    training_config["regression_std"] = scaler_info["regression_std"]

    model = create_lstm_forest(model_config)
    trainer = Trainer(model=model, config=training_config, device=training_config["device"])
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=training_config["epochs"],
        early_stop_patience=training_config["early_stop_patience"],
    )

    predictions = []
    actuals = []
    trainer.model.eval()
    with torch.no_grad():
        for batch_x, _, _, _, batch_current, batch_target in test_loader:
            batch_x = batch_x.to(training_config["device"])
            batch_current = batch_current.to(training_config["device"])
            _, price_pred, _, _ = trainer.model(batch_x, batch_current, return_loss=False)
            predictions.extend(price_pred.detach().cpu().numpy().reshape(-1).tolist())
            actuals.extend(batch_target.detach().cpu().numpy().reshape(-1).tolist())

    return prediction_frame_from_outputs(
        variant=variant,
        dates=scaler_info["test_dates"],
        predicted=predictions,
        actual=actuals,
    )


def run_real_ablation_experiments(
    variants: list[str],
    *,
    epochs: int | None = None,
    num_models: int | None = None,
    device: str | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    output_dir = output_dir or PROJECT_ROOT / "outputs" / "reports" / "real_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = load_config()
    df = load_dataset()
    all_configs = build_ablation_variant_configs(base_config, epochs=epochs, num_models=num_models, device=device)
    selected_configs = {name: all_configs[name] for name in variants}

    prediction_paths = {}
    prediction_series = {}
    actual_series = None
    manifest = {
        "seed": seed,
        "epochs_override": epochs,
        "num_models_override": num_models,
        "device_override": device,
        "variants": {},
    }
    for variant, config in selected_configs.items():
        print(f"\n[real ablation] training {variant}")
        pred_frame = train_and_predict_variant(variant, config, df, seed=seed)
        path = output_dir / f"{variant}_predictions.csv"
        pred_frame.to_csv(path, index=False, encoding="utf-8-sig")
        prediction_paths[variant] = path
        prediction_series[variant] = pd.Series(
            pred_frame["predicted_price"].to_numpy(dtype="float64"),
            index=pd.to_datetime(pred_frame["date"]),
            name=variant,
        )
        actual_series = pd.Series(
            pred_frame["actual_price"].to_numpy(dtype="float64"),
            index=pd.to_datetime(pred_frame["date"]),
            name="actual",
        )
        manifest["variants"][variant] = {
            "prediction_path": str(path),
            "epochs": config["training"]["epochs"],
            "num_models": config["model"]["num_models"],
            "rf_enabled": config.get("feature_selection", {}).get("rf", {}).get("enabled", False),
            "lambda_derivative": config["model"].get("lambda_derivative"),
            "lambda_class": config["model"].get("lambda_class"),
            "lambda_direction": config["model"].get("lambda_direction"),
        }

    metrics_path = output_dir / "real_ablation_metrics.csv"
    if actual_series is not None:
        table = build_comparison_table(prediction_series, actual_series, reference_model=variants[0])
        table.to_csv(metrics_path, encoding="utf-8-sig")
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"metrics": metrics_path, "manifest": manifest_path, **prediction_paths}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real LSTM-Forest ablation experiments.")
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=DEFAULT_VARIANTS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-models", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    paths = run_real_ablation_experiments(
        variants=args.variants,
        epochs=args.epochs,
        num_models=args.num_models,
        device=args.device,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")
