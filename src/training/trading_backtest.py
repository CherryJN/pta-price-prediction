from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


def build_buy_and_hold_position(index: pd.Index) -> pd.Series:
    """Hold one long unit across the full evaluation interval."""
    return pd.Series(1.0, index=index, dtype="float64")


def build_signal_position(index: pd.Index, signals: Iterable[Dict]) -> pd.Series:
    """Convert BUY/SELL signals into next-day executable long-only positions."""
    position = pd.Series(0.0, index=index, dtype="float64")
    active = 0.0
    signal_by_date: Dict[pd.Timestamp, list[str]] = {}
    for signal in signals:
        signal_date = pd.Timestamp(signal["date"])
        signal_by_date.setdefault(signal_date, []).append(str(signal["type"]).upper())

    for i, date in enumerate(index):
        if i > 0:
            previous_date = pd.Timestamp(index[i - 1])
            for signal_type in signal_by_date.get(previous_date, []):
                if signal_type == "BUY":
                    active = 1.0
                elif signal_type == "SELL":
                    active = 0.0
        position.iloc[i] = active
    return position


def _trade_returns(prices: pd.Series, position: pd.Series, cost_rate: float) -> list[float]:
    trades = []
    entry_price = None
    previous_position = 0.0
    for date, current_position in position.items():
        price = float(prices.loc[date])
        if previous_position <= 0 and current_position > 0:
            entry_price = price * (1.0 + cost_rate)
        elif previous_position > 0 and current_position <= 0 and entry_price is not None:
            exit_price = price * (1.0 - cost_rate)
            trades.append(exit_price / entry_price - 1.0)
            entry_price = None
        previous_position = float(current_position)

    if previous_position > 0 and entry_price is not None:
        exit_price = float(prices.iloc[-1]) * (1.0 - cost_rate)
        trades.append(exit_price / entry_price - 1.0)
    return trades


def run_position_backtest(
    prices: pd.Series,
    position: pd.Series,
    *,
    transaction_cost_rate: float = 0.001,
    slippage_rate: float = 0.001,
    annualization: int = 252,
) -> Dict[str, float]:
    """Evaluate long-only daily positions with proportional costs on position changes."""
    aligned = pd.concat(
        [prices.astype("float64").rename("price"), position.astype("float64").rename("position")],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned) < 2:
        raise ValueError("prices and position must contain at least two aligned observations")

    price_returns = aligned["price"].pct_change().fillna(0.0)
    held_position = aligned["position"].shift(1).fillna(0.0)
    turnover = aligned["position"].diff().abs().fillna(aligned["position"].abs())
    cost_rate = float(transaction_cost_rate) + float(slippage_rate)
    strategy_returns = held_position * price_returns - turnover * cost_rate
    equity = (1.0 + strategy_returns).cumprod()
    cumulative_return = float(equity.iloc[-1] - 1.0)
    annualized_return = float((1.0 + cumulative_return) ** (annualization / max(len(strategy_returns), 1)) - 1.0)
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    max_drawdown = float(abs(drawdown.min()))
    return_std = float(strategy_returns.std(ddof=1))
    sharpe = float(strategy_returns.mean() / return_std * np.sqrt(annualization)) if return_std > 0 else 0.0
    trades = _trade_returns(aligned["price"], aligned["position"], cost_rate)
    winning = [value for value in trades if value > 0]
    losing = [value for value in trades if value < 0]
    win_rate = float(len(winning) / len(trades)) if trades else 0.0
    if losing:
        profit_loss_ratio = float(np.mean(winning) / abs(np.mean(losing))) if winning else 0.0
    else:
        profit_loss_ratio = None if winning else 0.0

    return {
        "cumulative_return": cumulative_return,
        "cumulative_return_percent": cumulative_return * 100,
        "annualized_return": annualized_return,
        "annualized_return_percent": annualized_return * 100,
        "max_drawdown": max_drawdown,
        "max_drawdown_percent": max_drawdown * 100,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "profit_loss_ratio": profit_loss_ratio,
        "trade_count": int(turnover.sum()),
    }


def run_signal_backtest(
    prices: pd.Series,
    signals: Iterable[Dict],
    *,
    transaction_cost_rate: float = 0.001,
    slippage_rate: float = 0.001,
    annualization: int = 252,
) -> Dict[str, object]:
    """Evaluate a signal list as next-day executable positions."""
    position = build_signal_position(prices.index, signals)
    metrics = run_position_backtest(
        prices,
        position,
        transaction_cost_rate=transaction_cost_rate,
        slippage_rate=slippage_rate,
        annualization=annualization,
    )
    return {"position": position, "metrics": metrics}
