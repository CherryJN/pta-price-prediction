"""Generate the dashboard-only PTA Bollinger signal chart.

This script is intentionally lightweight: it reads the processed dataset,
recomputes Bollinger buy/sell signals, and writes one PNG for the web
dashboard. It does not train or run the LSTM model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.visualization.price_chart import (  # noqa: E402
    generate_dashboard_bollinger_chart,
    generate_signals,
    prepare_chart_signals,
)


DEFAULT_OUTPUT_PATH = "outputs/predictions/dashboard_bollinger_signal.png"
DEFAULT_METRICS_PATH = "outputs/predictions/dashboard_bollinger_metrics.json"


def _load_config(config_path: str | os.PathLike[str]) -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _resolve_path(path: str | os.PathLike[str]) -> str:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = PROJECT_ROOT / path_obj
    return str(path_obj)


def _signal_sort_key(signal: dict) -> tuple[int, str]:
    return int(signal.get("idx", 0)), str(signal.get("date", ""))


def calculate_bollinger_trade_metrics(signals: dict) -> dict:
    """Calculate long-only returns from Bollinger buy/sell signals.

    Each BUY opens one long unit. Each SELL closes all open long units. Open
    long units without a later SELL are excluded from the return calculation.
    """
    all_signals = list(signals.get("outer", [])) + list(signals.get("inner", []))
    all_signals.sort(key=_signal_sort_key)

    open_longs: list[dict] = []
    closed_returns: list[float] = []
    long_entry_count = 0
    short_signal_count = 0

    for signal in all_signals:
        signal_type = signal.get("type")
        price = float(signal.get("price", 0) or 0)
        if signal_type == "BUY" and price > 0:
            long_entry_count += 1
            open_longs.append(signal)
        elif signal_type == "SELL":
            short_signal_count += 1
            if price <= 0:
                open_longs.clear()
                continue
            for buy_signal in open_longs:
                buy_price = float(buy_signal.get("price", 0) or 0)
                if buy_price > 0:
                    closed_returns.append((price - buy_price) / buy_price)
            open_longs.clear()

    total_return = float(sum(closed_returns))
    return {
        "totalReturn": round(total_return, 6),
        "totalReturnPercent": round(total_return * 100, 2),
        "longEntryCount": long_entry_count,
        "shortSignalCount": short_signal_count,
        "closedTradeCount": len(closed_returns),
        "openLongUnits": len(open_longs),
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)


def generate_dashboard_chart(
    data_path: str,
    output_path: str,
    *,
    metrics_path: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    window_rows: Optional[int] = 120,
) -> str:
    df = pd.read_csv(data_path, parse_dates=["date"], index_col="date")
    df = df.sort_index()

    chart_start = start_date
    if chart_start is None and window_rows and len(df) > window_rows:
        chart_start = str(df.index[-window_rows])[:10]

    bollinger_signals, df_with_states = generate_signals(df, start_date=chart_start, end_date=end_date)
    chart_signals = prepare_chart_signals(bollinger_signals, pd.DataFrame(), include_bollinger=True)

    chart_df = df_with_states
    if chart_start:
        chart_df = chart_df.loc[chart_start:]
    if end_date:
        chart_df = chart_df.loc[:end_date]

    generate_dashboard_bollinger_chart(
        df=chart_df,
        signals=chart_signals,
        output_path=output_path,
    )
    if metrics_path:
        write_metrics(calculate_bollinger_trade_metrics(chart_signals), metrics_path)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate dashboard PTA Bollinger chart only.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--data", default=None, help="Processed full_dataset.csv path.")
    parser.add_argument("--output", default=None, help="Dashboard PNG output path.")
    parser.add_argument("--metrics-output", default=None, help="Dashboard metrics JSON output path.")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--window-rows", type=int, default=120)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = _load_config(args.config)
    output_config = config.get("output", {})

    data_path = args.data or PROJECT_ROOT / "data" / "processed" / "full_dataset.csv"
    output_path = args.output or output_config.get("dashboard_chart_path", DEFAULT_OUTPUT_PATH)
    metrics_path = args.metrics_output or output_config.get("dashboard_metrics_path", DEFAULT_METRICS_PATH)

    generated_path = generate_dashboard_chart(
        data_path=_resolve_path(data_path),
        output_path=_resolve_path(output_path),
        metrics_path=_resolve_path(metrics_path),
        start_date=args.start_date,
        end_date=args.end_date,
        window_rows=args.window_rows,
    )
    print(f"Dashboard chart generated: {generated_path}")
    print(f"Dashboard metrics generated: {_resolve_path(metrics_path)}")


if __name__ == "__main__":
    main()
