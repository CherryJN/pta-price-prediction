"""Generate the server dashboard-only PTA Bollinger chart.

This script is intentionally separate from the project's original chart
outputs. It writes only the PNG and JSON consumed by the server dashboard and
uses outer Bollinger signals only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = "outputs/predictions/server_bollinger_dashboard_signal.png"
DEFAULT_METRICS_PATH = "outputs/predictions/server_bollinger_dashboard_metrics.json"

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Noto Sans CJK HK",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False


def _load_config(config_path: str | os.PathLike[str]) -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _resolve_path(path: str | os.PathLike[str]) -> str:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = PROJECT_ROOT / path_obj
    return str(path_obj)


def add_market_states(df: pd.DataFrame) -> pd.DataFrame:
    df_signals = df.copy()
    market_states: list[str] = []
    for i in range(len(df_signals)):
        if i >= 5:
            bw_change_3d = df_signals["bw_change_3d"].iloc[i]
            bw_change_3d = bw_change_3d if pd.notna(bw_change_3d) else 0
            change_5d = abs(
                (df_signals["avg"].iloc[i] - df_signals["avg"].iloc[i - 5])
                / df_signals["avg"].iloc[i - 5]
                * 100
            )
            is_trend = (bw_change_3d > 30) or (change_5d > 8.0)
            market_states.append("trend" if is_trend else "oscillation")
        else:
            market_states.append("oscillation")
    df_signals["market_states"] = market_states
    return df_signals


def generate_outer_bollinger_signals(df: pd.DataFrame) -> list[dict]:
    signals: list[dict] = []
    for i in range(1, len(df)):
        date = df.index[i]
        curr_price = df["avg"].iloc[i]
        prev_price = df["avg"].iloc[i - 1]
        curr_upper = df["upper_1_8s"].iloc[i]
        curr_mid = df["ma20"].iloc[i]
        prev_mid = df["ma20"].iloc[i - 1]
        curr_pct_b = df["pct_b_1_8s"].iloc[i]
        prev_pct_b = df["pct_b_1_8s"].iloc[i - 1]
        curr_bw = df["bw_1_8s"].iloc[i]
        prev_bw = df["bw_1_8s"].iloc[i - 1]
        ma20_slope_3d = df["ma20_slope_3d"].iloc[i]
        ma20_slope_3d = ma20_slope_3d if pd.notna(ma20_slope_3d) else 0

        signal_type = None
        signal_reason = None

        if prev_pct_b > 1.0 and curr_pct_b < 1.0:
            signal_type = "SELL"
            signal_reason = f"外层上轨回落 (%B: {prev_pct_b:.2f}->{curr_pct_b:.2f})"

        if prev_pct_b < 0.0 and curr_pct_b > 0.0 and ma20_slope_3d > 0:
            signal_type = "BUY"
            signal_reason = f"外层下轨反弹 (%B: {prev_pct_b:.2f}->{curr_pct_b:.2f})"

        if i >= 20:
            bw_min_20 = df["bw_1_8s"].iloc[i - 20 : i].min()
            if curr_bw > bw_min_20 * 1.2 and curr_price > curr_upper and curr_bw > prev_bw:
                signal_type = "BUY"
                signal_reason = f"外层Squeeze突破 (BW: {bw_min_20:.1f}%->{curr_bw:.1f}%)"

        if curr_price < curr_mid and prev_price >= prev_mid and ma20_slope_3d < 0:
            signal_type = "SELL"
            signal_reason = "外层跌破中轨 (MA20向下)"

        if 0 < curr_pct_b < 1:
            if 0.3 < curr_pct_b < 0.5 and ma20_slope_3d > 0:
                signal_type = "BUY"
                signal_reason = f"外层中轨下方买入 (%B: {curr_pct_b:.2f})"
            elif 0.5 < curr_pct_b < 0.7 and ma20_slope_3d < 0:
                signal_type = "SELL"
                signal_reason = f"外层中轨上方卖出 (%B: {curr_pct_b:.2f})"

        if signal_type:
            recent_same = any(
                sig["type"] == signal_type and (i - sig["idx"]) <= 3 for sig in signals
            )
            if not recent_same:
                signals.append(
                    {
                        "date": date,
                        "idx": i,
                        "type": signal_type,
                        "reason": signal_reason,
                        "level": "外层",
                        "price": curr_price,
                        "pct_b": curr_pct_b,
                        "bandwidth": curr_bw,
                    }
                )
    return signals


def keep_direction_changes_only(signals: list[dict]) -> list[dict]:
    filtered: list[dict] = []
    last_type: Optional[str] = None
    for signal in sorted(signals, key=lambda item: (int(item.get("idx", 0)), str(item.get("date", "")))):
        signal_type = signal.get("type")
        if signal_type not in {"BUY", "SELL"}:
            continue
        if signal_type == last_type:
            continue
        filtered.append(signal)
        last_type = signal_type
    return filtered


def calculate_average_trade_metrics(signals: list[dict]) -> dict:
    sorted_signals = sorted(signals, key=lambda signal: (int(signal.get("idx", 0)), str(signal.get("date", ""))))
    position_side: Optional[str] = None
    entries: list[float] = []
    closed_returns: list[float] = []

    for signal in sorted_signals:
        signal_type = signal.get("type")
        price = float(signal.get("price", 0) or 0)
        if signal_type not in {"BUY", "SELL"} or price <= 0:
            continue

        if position_side is None:
            position_side = "long" if signal_type == "BUY" else "short"
            entries = [price]
            continue

        if position_side == "long":
            if signal_type == "BUY":
                entries.append(price)
            else:
                closed_returns.extend((price - entry_price) / entry_price for entry_price in entries)
                entries = []
                position_side = None
        elif position_side == "short":
            if signal_type == "SELL":
                entries.append(price)
            else:
                closed_returns.extend((entry_price - price) / entry_price for entry_price in entries)
                entries = []
                position_side = None

    total_return = float(sum(closed_returns))
    average_return = total_return / len(closed_returns) if closed_returns else 0.0
    return {
        "totalReturn": round(total_return, 6),
        "totalReturnPercent": round(total_return * 100, 2),
        "averageReturn": round(average_return, 6),
        "averageReturnPercent": round(average_return * 100, 2),
        "closedPositionCount": len(closed_returns),
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)


def generate_server_dashboard_chart(
    df: pd.DataFrame,
    signals: list[dict],
    output_path: str,
    title: str = "最近90天PTA期货买卖信号",
):
    x_dates = [str(date)[:10] for date in df.index]
    x_idx = list(range(len(df)))
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, ax1 = plt.subplots(1, 1, figsize=(20, 8))

    if "market_states" in df.columns:
        for i, state in enumerate(df["market_states"].values):
            ax1.axvspan(
                i - 0.5,
                i + 0.5,
                ymin=0,
                ymax=0.04,
                alpha=0.6,
                color="red" if state == "trend" else "green",
            )

    ax1.fill_between(x_idx, df["lower_1_8s"].values, df["upper_1_8s"].values, alpha=0.15, color="gray", label="外层布林带(1.8σ)")
    ax1.fill_between(x_idx, df["lower_1_2s"].values, df["upper_1_2s"].values, alpha=0.25, color="lightblue", label="内层布林带(1.2σ)")
    ax1.plot(x_idx, df["upper_1_8s"].values, "g-", linewidth=2, label="外层上轨(1.8σ)")
    ax1.plot(x_idx, df["lower_1_8s"].values, "r-", linewidth=2, label="外层下轨(1.8σ)")
    ax1.plot(x_idx, df["upper_1_2s"].values, "g--", linewidth=1, alpha=0.7, label="内层上轨(1.2σ)")
    ax1.plot(x_idx, df["lower_1_2s"].values, "r--", linewidth=1, alpha=0.7, label="内层下轨(1.2σ)")
    ax1.plot(x_idx, df["ma20"].values, color="orange", linewidth=2, label="中轨(MA20)")
    ax1.plot(x_idx, df["avg"].values, "b-", linewidth=2.5, label="真实日均价")

    for signal in signals:
        idx = signal["idx"]
        price = signal["price"]
        if idx < 0 or idx >= len(df):
            continue
        if signal["type"] == "BUY":
            ax1.scatter(idx, price, color="green", s=300, marker="^", zorder=10, edgecolors="black", linewidths=1.5)
            ax1.annotate(
                f"买入\n{str(signal['date'])[:10]}",
                xy=(idx, price),
                xytext=(idx + 2, price + 350),
                fontsize=8,
                weight="bold",
                color="darkgreen",
                ha="left",
                va="bottom",
                arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
                bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.85),
            )
        else:
            ax1.scatter(idx, price, color="red", s=300, marker="v", zorder=10, edgecolors="black", linewidths=1.5)
            ax1.annotate(
                f"卖出\n{str(signal['date'])[:10]}",
                xy=(idx, price),
                xytext=(idx + 2, price - 350),
                fontsize=8,
                weight="bold",
                color="darkred",
                ha="left",
                va="top",
                arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
                bbox=dict(boxstyle="round", facecolor="lightcoral", alpha=0.85),
            )

    ax1.set_xlim(-0.5, len(df) + 0.5)
    tick_positions = list(range(0, len(df), 7))
    if len(df) and (len(df) - 1) not in tick_positions:
        tick_positions.append(len(df) - 1)
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([x_dates[i] for i in tick_positions], rotation=45, ha="right")
    ax1.set_ylabel("价格 (元/吨)", fontsize=12)
    ax1.set_title(title, fontsize=14, weight="bold")
    ax1.grid(True, alpha=0.3, axis="y")

    handles, labels = ax1.get_legend_handles_labels()
    extra_handles = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="green", markeredgecolor="black", markersize=9, label="外层买入信号"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor="red", markeredgecolor="black", markersize=9, label="外层卖出信号"),
        Patch(facecolor="red", alpha=0.6, label="底部红条:趋势市"),
        Patch(facecolor="green", alpha=0.6, label="底部绿条:震荡市"),
    ]
    ax1.legend(
        handles + extra_handles,
        labels + [handle.get_label() for handle in extra_handles],
        loc="upper left",
        fontsize=8,
        bbox_to_anchor=(0, 1),
        ncol=2,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Server dashboard Bollinger chart saved: {output_path}")
    return fig


def generate_dashboard_chart(
    data_path: str,
    output_path: str,
    *,
    metrics_path: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    window_days: Optional[int] = 90,
) -> str:
    df = pd.read_csv(data_path, parse_dates=["date"], index_col="date").sort_index()
    chart_start = start_date
    if chart_start is None and window_days and len(df):
        chart_start = str((df.index[-1] - pd.Timedelta(days=window_days - 1)).date())

    if chart_start:
        df = df.loc[chart_start:]
    if end_date:
        df = df.loc[:end_date]

    df = add_market_states(df)
    outer_signals = keep_direction_changes_only(generate_outer_bollinger_signals(df))
    generate_server_dashboard_chart(df, outer_signals, output_path)
    if metrics_path:
        write_metrics(calculate_average_trade_metrics(outer_signals), metrics_path)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate server dashboard PTA Bollinger chart only.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--data", default=None, help="Processed full_dataset.csv path.")
    parser.add_argument("--output", default=None, help="Dashboard PNG output path.")
    parser.add_argument("--metrics-output", default=None, help="Dashboard metrics JSON output path.")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--window-days", type=int, default=90)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    data_path = args.data or PROJECT_ROOT / "data" / "processed" / "full_dataset.csv"
    output_path = args.output or DEFAULT_OUTPUT_PATH
    metrics_path = args.metrics_output or DEFAULT_METRICS_PATH

    generated_path = generate_dashboard_chart(
        data_path=_resolve_path(data_path),
        output_path=_resolve_path(output_path),
        metrics_path=_resolve_path(metrics_path),
        start_date=args.start_date,
        end_date=args.end_date,
        window_days=args.window_days,
    )
    print(f"Dashboard chart generated: {generated_path}")
    print(f"Dashboard metrics generated: {_resolve_path(metrics_path)}")


if __name__ == "__main__":
    main()
