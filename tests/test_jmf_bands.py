import pandas as pd
import pytest

from src.indicators.jmf_bands import calculate_jmf_bands, generate_jmf_signals


def test_jmf_bands_match_recent_manual_signal_levels():
    df = pd.read_csv("data/raw/pta_history.csv", parse_dates=["date"], index_col="date")

    band_df = calculate_jmf_bands(df)
    signals = generate_jmf_signals(band_df)

    recent = signals[signals["date"] >= pd.Timestamp("2026-04-01")]

    assert recent[["date", "type"]].values.tolist() == [
        [pd.Timestamp("2026-04-08"), "SELL"],
        [pd.Timestamp("2026-04-27"), "BUY"],
    ]
    assert recent["band_price"].tolist() == pytest.approx([6285.527, 6565.006], abs=30.0)


def test_jmf_signals_alternate_between_buy_and_sell():
    df = pd.read_csv("data/raw/pta_history.csv", parse_dates=["date"], index_col="date")

    signals = generate_jmf_signals(calculate_jmf_bands(df))

    signal_types = signals["type"].tolist()
    assert signal_types
    assert all(left != right for left, right in zip(signal_types, signal_types[1:]))


def test_jmf_bands_include_numeric_state_features_for_training():
    df = pd.read_csv("data/raw/pta_history.csv", parse_dates=["date"], index_col="date")

    band_df = calculate_jmf_bands(df)

    assert band_df["jmf_position_code"].dtype.kind in "iu"
    assert band_df["jmf_signal_code"].dtype.kind in "iu"

    numeric_jmf_cols = [
        col for col in band_df.columns
        if col.startswith("jmf_") and band_df[col].dtype.kind in "fiu"
    ]
    assert not band_df[numeric_jmf_cols].isna().any().any()
