import pandas as pd

from src.visualization.price_chart import prepare_chart_signals


def test_prepare_chart_signals_preserves_bollinger_and_adds_jmf_points():
    original_signals = {
        "outer": [{"type": "BUY", "price": 100.0, "idx": 1}],
        "inner": [{"type": "SELL", "price": 110.0, "idx": 2}],
        "market_states": ["oscillation"],
    }
    jmf_signal_df = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-04-27"),
                "idx": 3,
                "type": "BUY",
                "band_price": 6591.275,
                "price": 6527.5,
            }
        ]
    )

    chart_signals = prepare_chart_signals(original_signals, jmf_signal_df)

    assert chart_signals["outer"] == original_signals["outer"]
    assert chart_signals["inner"] == original_signals["inner"]
    assert chart_signals["jmf"][0]["price"] == 6527.5
    assert chart_signals["jmf"][0]["band_price"] == 6591.275


def test_prepare_chart_signals_can_return_jmf_only_payload():
    original_signals = {
        "outer": [{"type": "BUY", "price": 100.0, "idx": 1}],
        "inner": [{"type": "SELL", "price": 110.0, "idx": 2}],
    }
    jmf_signal_df = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-04-27"),
                "idx": 3,
                "type": "BUY",
                "band_price": 6591.275,
                "price": 6527.5,
            }
        ]
    )

    chart_signals = prepare_chart_signals(original_signals, jmf_signal_df, include_bollinger=False)

    assert chart_signals["outer"] == []
    assert chart_signals["inner"] == []
    assert chart_signals["jmf"][0]["price"] == 6527.5
    assert chart_signals["jmf"][0]["band_price"] == 6591.275
