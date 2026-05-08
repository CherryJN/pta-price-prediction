from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


DEFAULT_JMF_PARAMS: Dict[str, float | int | str] = {
    "price_source": "hl2",
    "extreme_period": 3,
    "atr_period": 4,
    "atr_multiplier": 1.95,
}


def _source_price(df: pd.DataFrame, source: str) -> pd.Series:
    if source == "hl2":
        return (df["high"].astype("float64") + df["low"].astype("float64")) / 2.0
    if source == "typical":
        return (
            df["high"].astype("float64")
            + df["low"].astype("float64")
            + df["close"].astype("float64")
        ) / 3.0
    if source in df.columns:
        return df[source].astype("float64")
    raise ValueError(f"unsupported JMF price source: {source}")


def _true_range(df: pd.DataFrame) -> pd.Series:
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    close = df["close"].astype("float64")
    prev_close = close.shift(1).fillna(close.iloc[0])
    return pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def calculate_jmf_bands(
    df: pd.DataFrame,
    *,
    price_source: str = "hl2",
    extreme_period: int = 3,
    atr_period: int = 4,
    atr_multiplier: float = 1.95,
) -> pd.DataFrame:
    """Calculate the fitted JMF-style trailing channel and signal columns.

    The fitted model uses short-period ATR rails and stateful trailing:
    flat state watches the lowest upper rail, long state watches the highest
    lower rail. Signals are triggered by high crossing the active upper rail
    or low crossing the active lower rail.
    """

    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {sorted(missing)}")
    if extreme_period <= 0 or atr_period <= 0:
        raise ValueError("extreme_period and atr_period must be positive")

    result = df.copy()
    source = _source_price(result, price_source)
    tr = _true_range(result)
    atr = tr.rolling(atr_period).mean()

    raw_upper = source.rolling(extreme_period).min() + atr_multiplier * atr
    raw_lower = source.rolling(extreme_period).max() - atr_multiplier * atr

    upper_values = []
    lower_values = []
    positions = []
    position_codes = []
    signal_types = []
    signal_codes = []
    signal_prices = []

    state = "flat"
    active_upper = np.nan
    active_lower = np.nan

    for i in range(len(result)):
        row = result.iloc[i]
        raw_up = raw_upper.iloc[i]
        raw_lo = raw_lower.iloc[i]

        signal_type = None
        signal_price = np.nan
        upper_value = np.nan
        lower_value = np.nan

        if pd.notna(raw_up) and pd.notna(raw_lo):
            if state == "long":
                active_lower = raw_lo if pd.isna(active_lower) else max(active_lower, raw_lo)
                upper_value = raw_up
                lower_value = active_lower

                if float(row["low"]) <= active_lower:
                    signal_type = "SELL"
                    signal_price = active_lower
                    state = "flat"
                    active_upper = raw_up
                    active_lower = np.nan
            else:
                active_upper = raw_up if pd.isna(active_upper) else min(active_upper, raw_up)
                upper_value = active_upper
                lower_value = raw_lo

                if float(row["high"]) >= active_upper:
                    signal_type = "BUY"
                    signal_price = active_upper
                    state = "long"
                    active_lower = raw_lo
                    active_upper = np.nan

        upper_values.append(upper_value)
        lower_values.append(lower_value)
        positions.append(state)
        position_codes.append(1 if state == "long" else 0)
        signal_types.append(signal_type)
        signal_codes.append(1 if signal_type == "BUY" else -1 if signal_type == "SELL" else 0)
        signal_prices.append(signal_price)

    result["jmf_source_price"] = source
    result["jmf_tr"] = tr
    result["jmf_atr"] = atr
    result["jmf_raw_upper"] = raw_upper
    result["jmf_raw_lower"] = raw_lower
    result["jmf_upper"] = upper_values
    result["jmf_lower"] = lower_values
    result["jmf_position"] = positions
    result["jmf_position_code"] = pd.Series(position_codes, index=result.index, dtype="int64")
    result["jmf_signal"] = signal_types
    result["jmf_signal_code"] = pd.Series(signal_codes, index=result.index, dtype="int64")
    result["jmf_signal_price"] = signal_prices

    band_feature_cols = [
        "jmf_source_price",
        "jmf_tr",
        "jmf_atr",
        "jmf_raw_upper",
        "jmf_raw_lower",
        "jmf_upper",
        "jmf_lower",
    ]
    result[band_feature_cols] = result[band_feature_cols].ffill().bfill().fillna(0.0)
    result["jmf_signal_price"] = result["jmf_signal_price"].fillna(0.0)
    return result


def generate_jmf_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per fitted JMF buy/sell signal."""

    if "jmf_signal" not in df.columns:
        df = calculate_jmf_bands(df)

    rows = []
    signal_rows = df[df["jmf_signal"].notna()]
    for idx, (date, row) in enumerate(signal_rows.iterrows()):
        rows.append(
            {
                "date": pd.Timestamp(date),
                "idx": int(df.index.get_loc(date)),
                "type": row["jmf_signal"],
                "band_price": float(row["jmf_signal_price"]),
                "price": float(row["avg"] if "avg" in row else row["close"]),
                "reason": "JMF trailing upper breakout"
                if row["jmf_signal"] == "BUY"
                else "JMF trailing lower breakdown",
            }
        )

    return pd.DataFrame(rows)
