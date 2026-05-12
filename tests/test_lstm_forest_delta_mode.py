import torch

from src.models.lstm_forest import LSTMForest, create_lstm_forest
from src.models.lstm_unit import LSTMUnit


def test_lstm_unit_uses_supplied_rf_feature_indices_instead_of_random_subset():
    unit = LSTMUnit(
        input_dim=5,
        hidden_size=8,
        num_layers=1,
        dropout=0.0,
        feature_subset_size=2,
        feature_indices=[1, 3, 4],
    )

    assert unit.feature_subset_size == 3
    assert unit.get_feature_indices().tolist() == [1, 3, 4]


def test_create_lstm_forest_can_build_unidirectional_lstm_units():
    model = create_lstm_forest(
        {
            "input_dim": 3,
            "num_models": 2,
            "hidden_size": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "feature_subset_size": 3,
            "bidirectional": False,
            "device": "cpu",
        }
    )

    assert all(not unit.bidirectional for unit in model.lstm_units)


def test_lstm_forest_reconstructs_final_price_additively_in_delta_mode():
    model = LSTMForest(
        input_dim=3,
        num_models=1,
        hidden_size=8,
        num_layers=1,
        dropout=0.0,
        feature_subset_size=3,
        num_classes=3,
        target_mode="delta",
        device="cpu",
    )

    batch_x = torch.randn(4, 5, 3)
    current_price = torch.tensor([100.0, 200.0, 300.0, 400.0], dtype=torch.float32)

    with torch.no_grad():
        return_pred, price_pred, _, _ = model(batch_x, current_price=current_price, return_loss=False)

    assert torch.allclose(price_pred, current_price + return_pred.squeeze(-1), atol=1e-5)


def test_lstm_forest_can_denormalize_delta_predictions_before_price_reconstruction():
    model = LSTMForest(
        input_dim=3,
        num_models=1,
        hidden_size=8,
        num_layers=1,
        dropout=0.0,
        feature_subset_size=3,
        num_classes=3,
        target_mode="delta",
        device="cpu",
    )
    model.set_regression_stats(regression_mean=10.0, regression_std=2.0)

    batch_x = torch.randn(4, 5, 3)
    current_price = torch.tensor([100.0, 200.0, 300.0, 400.0], dtype=torch.float32)

    with torch.no_grad():
        return_pred, price_pred, _, _ = model(batch_x, current_price=current_price, return_loss=False)

    expected_delta = return_pred.squeeze(-1) * 2.0 + 10.0
    assert torch.allclose(price_pred, current_price + expected_delta, atol=1e-5)
