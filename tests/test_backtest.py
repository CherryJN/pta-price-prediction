import pandas as pd
import pytest
import torch

from src.training.backtest import (
    build_lstm_forest_predictor,
    build_pso_svr_delta_predictor,
    build_pso_svr_residual_predictor,
    build_linear_regression_predictor,
    build_single_lstm_predictor,
    persistence_baseline_predict,
    run_walk_forward_backtest,
    summarize_backtest_results,
)


def test_persistence_baseline_predict_uses_previous_observed_price():
    history = pd.Series([100.0, 101.0, 103.5, 102.0], index=pd.date_range("2024-01-01", periods=4, freq="D"))
    future_index = pd.date_range("2024-01-05", periods=3, freq="D")
    future_actual = pd.Series([105.0, 106.0, 104.0], index=future_index)

    prediction = persistence_baseline_predict(history, future_actual)

    assert prediction.index.tolist() == list(future_index)
    assert prediction.tolist() == pytest.approx([102.0, 105.0, 106.0])


def test_summarize_backtest_results_averages_numeric_metrics():
    window_results = [
        {"window_id": 1, "model_mae": 10.0, "baseline_mae": 15.0, "model_best_phase_offset": 1.0},
        {"window_id": 2, "model_mae": 20.0, "baseline_mae": 25.0, "model_best_phase_offset": 0.0},
    ]

    summary = summarize_backtest_results(window_results)

    assert summary["num_windows"] == 2
    assert summary["avg_model_mae"] == pytest.approx(15.0)
    assert summary["avg_baseline_mae"] == pytest.approx(20.0)
    assert summary["avg_model_best_phase_offset"] == pytest.approx(0.5)


def test_run_walk_forward_backtest_compares_model_to_persistence_baseline():
    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    prices = [100.0, 101.0, 103.0, 102.0, 104.0, 107.0, 106.0, 108.0, 111.0, 110.0, 112.0, 115.0, 114.0, 117.0]
    df = pd.DataFrame({"avg": prices}, index=dates)

    def perfect_predictor(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str):
        del train_df, target_col
        return test_df["avg"].copy()

    result = run_walk_forward_backtest(
        df=df,
        target_col="avg",
        train_window=5,
        test_window=3,
        step_size=3,
        predictor=perfect_predictor,
    )

    assert len(result["window_results"]) == 3
    assert result["summary"]["num_windows"] == 3
    assert result["summary"]["avg_model_mae"] == pytest.approx(0.0)
    assert result["summary"]["avg_baseline_mae"] > 0.0
    assert result["window_results"][0]["test_start"] == pd.Timestamp("2024-01-06")
    assert result["window_results"][0]["test_end"] == pd.Timestamp("2024-01-08")


def test_build_lstm_forest_predictor_reuses_project_training_pipeline_with_injected_dependencies():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    train_df = pd.DataFrame({"avg": [100, 101, 102, 103, 104], "feat": [1, 2, 3, 4, 5]}, index=dates[:5])
    test_df = pd.DataFrame({"avg": [105, 106, 107], "feat": [6, 7, 8]}, index=dates[5:])

    captured = {}

    class FakeLoader:
        def __iter__(self):
            yield (
                torch.zeros((3, 2, 2), dtype=torch.float32),
                torch.zeros(3, dtype=torch.float32),
                torch.zeros(3, dtype=torch.float32),
                torch.zeros(3, dtype=torch.long),
                torch.tensor([104.0, 105.0, 106.0], dtype=torch.float32),
                torch.tensor([105.0, 106.0, 107.0], dtype=torch.float32),
            )

    def fake_prepare_data(df, window_size, feature_cols, target_col, train_end, val_end):
        captured["prepare_data"] = {
            "len_df": len(df),
            "window_size": window_size,
            "feature_cols": feature_cols,
            "target_col": target_col,
            "train_end": train_end,
            "val_end": val_end,
        }
        return object(), object(), FakeLoader(), {
            "price_mean": 100.0,
            "price_std": 10.0,
            "regression_mean": 0.0,
            "regression_std": 5.0,
            "test_dates": list(test_df.index),
        }

    class FakeModel:
        def eval(self):
            return self

        def __call__(self, batch_x, batch_current, return_loss=False):
            del batch_x, return_loss
            price_pred = batch_current + 1.0
            return torch.zeros((3, 1)), price_pred, torch.zeros((3, 3)), {}

    def fake_model_factory(config):
        captured["model_config"] = dict(config)
        return FakeModel()

    class FakeTrainer:
        def __init__(self, model, config, device):
            self.model = model
            self.config = dict(config)
            self.device = device
            captured["trainer_init"] = {"config": dict(config), "device": device}

        def train(self, train_loader, val_loader, epochs, early_stop_patience):
            del train_loader, val_loader
            captured["trainer_train"] = {"epochs": epochs, "early_stop_patience": early_stop_patience}
            return {}

    predictor = build_lstm_forest_predictor(
        feature_cols=["avg", "feat"],
        data_config={"window_size": 2},
        model_config={"num_models": 1, "hidden_size": 4},
        training_config={"epochs": 3, "early_stop_patience": 2, "device": "cpu"},
        validation_size=2,
        prepare_data_fn=fake_prepare_data,
        model_factory=fake_model_factory,
        trainer_cls=FakeTrainer,
    )

    prediction = predictor(train_df, test_df, "avg")

    assert prediction.index.tolist() == list(test_df.index)
    assert prediction.tolist() == pytest.approx([105.0, 106.0, 107.0])
    assert captured["prepare_data"]["len_df"] == 8
    assert captured["prepare_data"]["train_end"] == "2024-01-03"
    assert captured["prepare_data"]["val_end"] == "2024-01-05"
    assert captured["trainer_init"]["config"]["price_mean"] == pytest.approx(100.0)
    assert captured["trainer_init"]["config"]["price_std"] == pytest.approx(10.0)
    assert captured["trainer_init"]["config"]["regression_mean"] == pytest.approx(0.0)
    assert captured["trainer_init"]["config"]["regression_std"] == pytest.approx(5.0)
    assert captured["trainer_train"] == {"epochs": 3, "early_stop_patience": 2}


def test_build_linear_regression_predictor_fits_simple_next_day_linear_relation():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    train_df = pd.DataFrame({"avg": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates[:5])
    test_df = pd.DataFrame({"avg": [6.0, 7.0, 8.0]}, index=dates[5:])

    predictor = build_linear_regression_predictor(feature_cols=["avg"])
    prediction = predictor(train_df, test_df, "avg")

    assert prediction.index.tolist() == list(test_df.index)
    assert prediction.tolist() == pytest.approx([6.0, 7.0, 8.0], abs=1e-6)


def test_build_single_lstm_predictor_forces_single_model_full_feature_configuration():
    captured = {}

    def fake_builder(**kwargs):
        captured.update(kwargs)

        def predictor(train_df, test_df, target_col):
            del train_df, target_col
            return test_df["avg"].copy()

        return predictor

    predictor = build_single_lstm_predictor(
        feature_cols=["avg", "feat1", "feat2"],
        data_config={"window_size": 5},
        model_config={"num_models": 20, "feature_subset_size": 2, "hidden_size": 16},
        training_config={"epochs": 2, "early_stop_patience": 1, "device": "cpu"},
        validation_size=2,
        predictor_builder=fake_builder,
    )

    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    train_df = pd.DataFrame({"avg": [1, 2], "feat1": [3, 4], "feat2": [5, 6]}, index=dates[:2])
    test_df = pd.DataFrame({"avg": [3, 4], "feat1": [5, 6], "feat2": [7, 8]}, index=dates[2:])
    prediction = predictor(train_df, test_df, "avg")

    assert prediction.tolist() == pytest.approx([3, 4])
    assert captured["model_config"]["num_models"] == 1
    assert captured["model_config"]["feature_subset_size"] == 3


def test_build_pso_svr_residual_predictor_fits_validation_residuals_and_corrects_test_predictions():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    train_df = pd.DataFrame({"avg": [100, 101, 102, 103, 104], "feat": [1, 2, 3, 4, 5]}, index=dates[:5])
    test_df = pd.DataFrame({"avg": [106, 107, 108], "feat": [6, 7, 8]}, index=dates[5:])

    captured = {}

    class FakeLoader:
        def __init__(self, current_values, target_values):
            self.current_values = current_values
            self.target_values = target_values

        def __iter__(self):
            yield (
                torch.zeros((len(self.current_values), 2, 2), dtype=torch.float32),
                torch.zeros(len(self.current_values), dtype=torch.float32),
                torch.zeros(len(self.current_values), dtype=torch.float32),
                torch.zeros(len(self.current_values), dtype=torch.long),
                torch.tensor(self.current_values, dtype=torch.float32),
                torch.tensor(self.target_values, dtype=torch.float32),
            )

    def fake_prepare_data(df, window_size, feature_cols, target_col, train_end, val_end):
        del df, window_size, feature_cols, target_col, train_end, val_end
        return (
            object(),
            FakeLoader([103.0, 104.0], [105.0, 106.0]),
            FakeLoader([105.0, 106.0, 107.0], [106.0, 107.0, 108.0]),
            {
                "price_mean": 100.0,
                "price_std": 10.0,
                "regression_mean": 0.0,
                "regression_std": 5.0,
                "test_dates": list(test_df.index),
            },
        )

    class FakeModel:
        def eval(self):
            return self

        def __call__(self, batch_x, batch_current, return_loss=False):
            del batch_x, return_loss
            price_pred = batch_current + 1.0
            return torch.zeros((len(batch_current), 1)), price_pred, torch.zeros((len(batch_current), 3)), {}

    def fake_model_factory(config):
        del config
        return FakeModel()

    class FakeTrainer:
        def __init__(self, model, config, device):
            del config, device
            self.model = model

        def train(self, train_loader, val_loader, epochs, early_stop_patience):
            del train_loader, val_loader, epochs, early_stop_patience
            return {}

    def fake_search_fn(X, y, current_price, base_price, config):
        captured["search"] = {
            "X": X.copy(),
            "y": y.copy(),
            "current_price": current_price.copy(),
            "base_price": base_price.copy(),
            "config": dict(config),
        }
        return {"C": 1.0, "epsilon": 0.1}

    class FakeResidualRegressor:
        def __init__(self, C, epsilon):
            self.params = {"C": C, "epsilon": epsilon}
            self.offset = 0.0

        def fit(self, X, y):
            captured["fit"] = {"X": X.copy(), "y": y.copy(), "params": dict(self.params)}
            self.offset = float(y.mean())
            return self

        def predict(self, X):
            captured["predict"] = X.copy()
            return torch.full((len(X),), self.offset, dtype=torch.float32).numpy()

    predictor = build_pso_svr_residual_predictor(
        feature_cols=["avg", "feat"],
        data_config={"window_size": 2},
        model_config={"num_models": 1, "hidden_size": 4},
        training_config={"epochs": 3, "early_stop_patience": 2, "device": "cpu"},
        validation_size=2,
        prepare_data_fn=fake_prepare_data,
        model_factory=fake_model_factory,
        trainer_cls=FakeTrainer,
        residual_search_fn=fake_search_fn,
        residual_regressor_factory=lambda params: FakeResidualRegressor(**params),
    )

    prediction = predictor(train_df, test_df, "avg")

    assert prediction.index.tolist() == list(test_df.index)
    assert prediction.tolist() == pytest.approx([107.0, 108.0, 109.0])
    assert captured["search"]["y"].tolist() == pytest.approx([1.0, 1.0])
    assert captured["fit"]["y"].tolist() == pytest.approx([1.0, 1.0])


def test_build_pso_svr_delta_predictor_fits_delta_targets_and_restores_price_predictions():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    train_df = pd.DataFrame(
        {
            "avg": [100.0, 101.0, 102.0, 103.0, 104.0],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=dates[:5],
    )
    test_df = pd.DataFrame(
        {
            "avg": [106.0, 107.0, 108.0],
            "feat": [6.0, 7.0, 8.0],
        },
        index=dates[5:],
    )

    captured = {}

    def fake_search_fn(X, y, current_price, base_price, config):
        captured["search"] = {
            "X": X.copy(),
            "y": y.copy(),
            "current_price": current_price.copy(),
            "base_price": base_price.copy(),
            "config": dict(config),
        }
        return {"C": 1.0, "epsilon": 0.1}

    class FakeDeltaRegressor:
        def __init__(self, C, epsilon):
            self.params = {"C": C, "epsilon": epsilon}
            self.delta = 0.0

        def fit(self, X, y):
            captured["fit"] = {"X": X.copy(), "y": y.copy(), "params": dict(self.params)}
            self.delta = float(y.mean())
            return self

        def predict(self, X):
            captured["predict"] = X.copy()
            return torch.full((len(X),), self.delta, dtype=torch.float32).numpy()

    predictor = build_pso_svr_delta_predictor(
        feature_cols=["avg", "feat"],
        residual_svr_config={"seed": 1},
        residual_search_fn=fake_search_fn,
        residual_regressor_factory=lambda params: FakeDeltaRegressor(**params),
    )

    prediction = predictor(train_df, test_df, "avg")

    assert prediction.index.tolist() == list(test_df.index)
    assert prediction.tolist() == pytest.approx([105.0, 107.0, 108.0])
    assert captured["search"]["y"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert captured["search"]["current_price"].tolist() == pytest.approx([100.0, 101.0, 102.0, 103.0])
    assert captured["search"]["base_price"].tolist() == pytest.approx([100.0, 101.0, 102.0, 103.0])
    assert captured["fit"]["y"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
