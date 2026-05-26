import pandas as pd
import pytest

from src.training.trading_backtest import (
    build_buy_and_hold_position,
    build_signal_position,
    run_position_backtest,
    run_signal_backtest,
)


def test_build_signal_position_applies_signals_from_next_trading_day():
    index = pd.date_range("2026-01-01", periods=5, freq="D")
    signals = [
        {"date": index[1], "type": "BUY"},
        {"date": index[3], "type": "SELL"},
    ]

    position = build_signal_position(index, signals)

    assert position.tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.0])


def test_run_position_backtest_reports_paper_trading_metrics_with_costs():
    prices = pd.Series([100.0, 110.0, 105.0, 120.0, 114.0], index=pd.date_range("2026-01-01", periods=5, freq="D"))
    position = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0], index=prices.index)

    result = run_position_backtest(prices, position, transaction_cost_rate=0.001, slippage_rate=0.001, annualization=252)
    no_cost_result = run_position_backtest(
        prices,
        position,
        transaction_cost_rate=0.0,
        slippage_rate=0.0,
        annualization=252,
    )

    assert result["trade_count"] == 2
    assert result["cumulative_return"] < no_cost_result["cumulative_return"]
    assert result["max_drawdown"] >= 0.0
    assert "sharpe" in result
    assert "win_rate" in result
    assert "profit_loss_ratio" in result


def test_run_position_backtest_uses_null_profit_loss_ratio_when_no_losing_trades():
    prices = pd.Series([100.0, 110.0, 120.0], index=pd.date_range("2026-01-01", periods=3, freq="D"))
    position = build_buy_and_hold_position(prices.index)

    result = run_position_backtest(prices, position, transaction_cost_rate=0.0, slippage_rate=0.0)

    assert result["profit_loss_ratio"] is None


def test_run_signal_backtest_compares_strategy_with_buy_and_hold():
    prices = pd.Series([100.0, 102.0, 104.0, 103.0, 106.0], index=pd.date_range("2026-01-01", periods=5, freq="D"))
    signals = [
        {"date": prices.index[0], "type": "BUY"},
        {"date": prices.index[3], "type": "SELL"},
    ]

    result = run_signal_backtest(prices, signals, transaction_cost_rate=0.0, slippage_rate=0.0)
    buy_hold = run_position_backtest(prices, build_buy_and_hold_position(prices.index), transaction_cost_rate=0.0)

    assert result["position"].tolist() == pytest.approx([0.0, 1.0, 1.0, 1.0, 0.0])
    assert result["metrics"]["trade_count"] == 2
    assert buy_hold["trade_count"] == 1
