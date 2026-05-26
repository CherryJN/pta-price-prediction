import pandas as pd

from scripts.generate_server_bollinger_dashboard import keep_direction_changes_only


def test_keep_direction_changes_only_keeps_first_signal_until_direction_changes():
    signals = [
        {"idx": 1, "date": pd.Timestamp("2026-05-01"), "type": "BUY", "price": 100.0},
        {"idx": 2, "date": pd.Timestamp("2026-05-02"), "type": "BUY", "price": 101.0},
        {"idx": 3, "date": pd.Timestamp("2026-05-03"), "type": "BUY", "price": 102.0},
        {"idx": 4, "date": pd.Timestamp("2026-05-04"), "type": "SELL", "price": 103.0},
        {"idx": 5, "date": pd.Timestamp("2026-05-05"), "type": "SELL", "price": 104.0},
        {"idx": 6, "date": pd.Timestamp("2026-05-06"), "type": "BUY", "price": 105.0},
    ]

    filtered = keep_direction_changes_only(signals)

    assert [signal["idx"] for signal in filtered] == [1, 4, 6]
    assert [signal["type"] for signal in filtered] == ["BUY", "SELL", "BUY"]
