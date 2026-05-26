import pandas as pd
import pytest

from scripts.run_hyperparameter_search import (
    apply_trial_to_config,
    expand_search_space,
    rank_trial_results,
    select_trials,
)


def test_expand_search_space_is_deterministic_cartesian_product():
    trials = expand_search_space({"num_models": [5, 10], "lr": [0.001], "residual_fusion": [False, True]})

    assert trials == [
        {"num_models": 5, "lr": 0.001, "residual_fusion": False},
        {"num_models": 5, "lr": 0.001, "residual_fusion": True},
        {"num_models": 10, "lr": 0.001, "residual_fusion": False},
        {"num_models": 10, "lr": 0.001, "residual_fusion": True},
    ]


def test_select_trials_uses_seeded_subset_without_reordering_full_space():
    trials = [{"num_models": i} for i in range(5)]

    assert select_trials(trials, max_trials=None, seed=42) == trials
    assert len(select_trials(trials, max_trials=3, seed=42)) == 3
    assert select_trials(trials, max_trials=10, seed=42) == trials


def test_apply_trial_to_config_disables_derivative_loss():
    config = {
        "model": {"num_models": 20, "hidden_size": 64, "dropout": 0.2, "lambda_derivative": 8.0},
        "training": {"lr": 0.001, "adaptive_derivative": {"enabled": True, "base_weight": 8.0}},
    }

    result = apply_trial_to_config(
        config,
        {"num_models": 10, "hidden_size": 32, "dropout": 0.1, "lambda_class": 0.2, "lambda_direction": 0.0, "lr": 0.0005},
    )

    assert result["model"]["num_models"] == 10
    assert result["model"]["hidden_size"] == 32
    assert result["model"]["lambda_derivative"] == 0.0
    assert result["training"]["adaptive_derivative"]["enabled"] is False
    assert result["training"]["lr"] == 0.0005


def test_rank_trial_results_orders_by_mae_then_rmse():
    frame = pd.DataFrame(
        [
            {"trial_id": 1, "mae": 2.0, "rmse": 2.5},
            {"trial_id": 2, "mae": 1.0, "rmse": 3.0},
            {"trial_id": 3, "mae": 1.0, "rmse": 2.0},
        ]
    )

    ranked = rank_trial_results(frame)

    assert ranked["trial_id"].tolist() == pytest.approx([3, 2, 1])
