import pandas as pd
import pytest

from src.training.trainer import prepare_data


def test_prepare_data_uses_next_day_targets_target_date_split_and_train_stats():
    dates = pd.date_range("2024-01-01", periods=7, freq="D")
    df = pd.DataFrame(
        {
            "avg": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 200.0],
            "feature": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
        },
        index=dates,
    )

    train_loader, val_loader, test_loader, scaler_info = prepare_data(
        df=df,
        window_size=2,
        feature_cols=["avg", "feature"],
        target_col="avg",
        train_end="2024-01-04",
        val_end="2024-01-05",
    )

    train_x, train_returns, _, _, train_current_prices, train_target_prices = train_loader.dataset.tensors
    val_x, val_returns, _, _, val_current_prices, val_target_prices = val_loader.dataset.tensors
    test_x, test_returns, _, _, test_current_prices, test_target_prices = test_loader.dataset.tensors

    assert train_x.shape[-1] == 2
    assert len(train_loader.dataset) == 1
    assert len(val_loader.dataset) == 1
    assert len(test_loader.dataset) == 2

    train_price_mean = (100.0 + 101.0 + 102.0) / 3.0
    train_price_std = pd.Series([100.0, 101.0, 102.0]).std(ddof=0)
    train_feature_mean = (10.0 + 11.0 + 12.0) / 3.0
    train_feature_std = pd.Series([10.0, 11.0, 12.0]).std(ddof=0)

    assert train_x[0, :, 0].tolist() == pytest.approx(
        [
            (101.0 - train_price_mean) / train_price_std,
            (102.0 - train_price_mean) / train_price_std,
        ]
    )
    assert train_x[0, :, 1].tolist() == pytest.approx(
        [
            (11.0 - train_feature_mean) / train_feature_std,
            (12.0 - train_feature_mean) / train_feature_std,
        ]
    )

    assert train_returns.tolist() == pytest.approx([(103.0 - 102.0) / 102.0])
    assert val_returns.tolist() == pytest.approx([(104.0 - 103.0) / 103.0])
    assert test_returns.tolist() == pytest.approx(
        [(105.0 - 104.0) / 104.0, (200.0 - 105.0) / 105.0]
    )

    assert train_current_prices.tolist() == pytest.approx([102.0])
    assert train_target_prices.tolist() == pytest.approx([103.0])
    assert val_current_prices.tolist() == pytest.approx([103.0])
    assert val_target_prices.tolist() == pytest.approx([104.0])
    assert test_current_prices.tolist() == pytest.approx([104.0, 105.0])
    assert test_target_prices.tolist() == pytest.approx([105.0, 200.0])

    assert scaler_info["price_mean"] == pytest.approx(train_price_mean)
    assert scaler_info["price_std"] == pytest.approx(train_price_std)
    assert scaler_info["target_dates"] == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-01-06"),
        pd.Timestamp("2024-01-07"),
    ]
    assert scaler_info["test_dates"] == [
        pd.Timestamp("2024-01-06"),
        pd.Timestamp("2024-01-07"),
    ]
