from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import random
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from scripts.run_real_ablation_experiments import load_config, load_dataset, train_and_predict_variant
from scripts.run_residual_fusion_experiment import (
    build_residual_fusion_config,
    train_and_predict_residual_fusion,
)
from src.training.experiment_evaluation import compute_forecast_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_SPACE = {
    "num_models": [5, 10, 20, 30],
    "hidden_size": [32, 64],
    "dropout": [0.1, 0.2],
    "lambda_price": [0.5],
    "lambda_return": [20.0, 30.0],
    "lambda_class": [0.0, 0.3],
    "lambda_direction": [0.0, 0.05],
    "lr": [0.001, 0.0005],
    "residual_fusion": [False, True],
    "ridge_alpha": [1.0],
}


def expand_search_space(search_space: dict[str, list]) -> list[dict]:
    keys = list(search_space.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*(search_space[key] for key in keys))]


def select_trials(trials: list[dict], *, max_trials: int | None, seed: int) -> list[dict]:
    if max_trials is None or max_trials >= len(trials):
        return list(trials)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(trials)), k=max_trials))
    return [trials[index] for index in indices]


def apply_trial_to_config(
    base_config: dict,
    trial: dict,
    *,
    epochs: int | None = None,
    device: str | None = None,
) -> dict:
    config = copy.deepcopy(base_config)
    for key in ["num_models", "hidden_size", "dropout", "lambda_price", "lambda_return", "lambda_class", "lambda_direction"]:
        if key in trial:
            config["model"][key] = trial[key]
    if "lr" in trial:
        config["training"]["lr"] = trial["lr"]
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
        config["training"]["early_stop_patience"] = min(
            int(config["training"].get("early_stop_patience", 10)),
            max(2, int(epochs)),
        )
    if device is not None:
        config["training"]["device"] = device

    config["model"]["target_mode"] = "delta"
    config["model"]["lambda_derivative"] = 0.0
    adaptive = config["training"].setdefault("adaptive_derivative", {})
    adaptive["enabled"] = False
    adaptive["base_weight"] = 0.0
    adaptive["low_weight"] = 0.0
    adaptive["high_weight"] = 0.0
    return config


def rank_trial_results(results: pd.DataFrame) -> pd.DataFrame:
    sort_columns = [column for column in ["mae", "rmse", "mape"] if column in results.columns]
    return results.sort_values(sort_columns, ascending=[True] * len(sort_columns)).reset_index(drop=True)


def _evaluate_prediction_frame(frame: pd.DataFrame) -> dict:
    actual = pd.Series(frame["actual_price"].to_numpy(dtype="float64"), index=pd.to_datetime(frame["date"]))
    prediction = pd.Series(frame["predicted_price"].to_numpy(dtype="float64"), index=pd.to_datetime(frame["date"]))
    return compute_forecast_metrics(prediction, actual)


def run_hyperparameter_search(
    *,
    max_trials: int | None = 8,
    epochs: int | None = 15,
    device: str | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
    search_space: dict[str, list] | None = None,
) -> dict[str, Path]:
    output_dir = output_dir or PROJECT_ROOT / "outputs" / "reports" / "hyperparameter_search"
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    base_config = load_config()
    df = load_dataset()
    all_trials = expand_search_space(search_space or DEFAULT_SEARCH_SPACE)
    selected_trials = select_trials(all_trials, max_trials=max_trials, seed=seed)

    rows = []
    best_config = None
    results_path = output_dir / "search_results.csv"
    for trial_id, trial in enumerate(selected_trials, start=1):
        print(f"\n[hyperparameter search] trial {trial_id}/{len(selected_trials)}: {trial}")
        config = apply_trial_to_config(base_config, trial, epochs=epochs, device=device)
        if bool(trial.get("residual_fusion", False)):
            config = build_residual_fusion_config(
                config,
                ridge_alpha=float(trial.get("ridge_alpha", 1.0)),
            )
            frame = train_and_predict_residual_fusion(config, df, seed=seed)
        else:
            frame = train_and_predict_variant(f"trial_{trial_id}", config, df, seed=seed)

        prediction_path = prediction_dir / f"trial_{trial_id:03d}_predictions.csv"
        frame.to_csv(prediction_path, index=False, encoding="utf-8-sig")
        metrics = _evaluate_prediction_frame(frame)
        row = {
            "trial_id": trial_id,
            "prediction_path": str(prediction_path),
            **trial,
            **metrics,
        }
        rows.append(row)
        ranked = rank_trial_results(pd.DataFrame(rows))
        ranked.to_csv(results_path, index=False, encoding="utf-8-sig")
        best_trial_id = int(ranked.iloc[0]["trial_id"])
        if best_trial_id == trial_id:
            best_config = {"trial": trial, "config": config, "metrics": metrics}

    ranked = rank_trial_results(pd.DataFrame(rows))
    ranked.to_csv(results_path, index=False, encoding="utf-8-sig")
    best_config_path = output_dir / "best_config.yaml"
    best_config_path.write_text(yaml.safe_dump(best_config or {}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "epochs_override": epochs,
                "device_override": device,
                "max_trials": max_trials,
                "total_search_space": len(all_trials),
                "selected_trials": len(selected_trials),
                "results_path": str(results_path),
                "best_config_path": str(best_config_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"results": results_path, "best_config": best_config_path, "manifest": manifest_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bounded real hyperparameter search.")
    parser.add_argument("--max-trials", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    paths = run_hyperparameter_search(
        max_trials=args.max_trials,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")
