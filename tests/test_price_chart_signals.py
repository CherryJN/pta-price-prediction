import pandas as pd

from scripts.generate_dashboard_bollinger_chart import (
    calculate_bollinger_trade_metrics,
    generate_dashboard_chart,
)
from scripts.refresh_dashboard_daily import build_refresh_commands, ensure_project_dirs
from src.visualization.price_chart import (
    generate_dashboard_bollinger_chart,
    prepare_chart_signals,
)


def test_prepare_chart_signals_preserves_only_bollinger_points():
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
    assert "jmf" not in chart_signals


def test_prepare_chart_signals_can_disable_bollinger_payload_without_emitting_jmf():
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
    assert "jmf" not in chart_signals


def test_generate_dashboard_bollinger_chart_writes_single_panel_image(tmp_path):
    dates = pd.date_range("2026-04-01", periods=30, freq="D")
    avg = pd.Series([6100 + i * 8 for i in range(30)], index=dates)
    df = pd.DataFrame(
        {
            "avg": avg,
            "ma20": avg.rolling(3, min_periods=1).mean(),
            "upper_1_8s": avg + 120,
            "lower_1_8s": avg - 120,
            "upper_1_2s": avg + 80,
            "lower_1_2s": avg - 80,
            "market_states": ["oscillation"] * 30,
        },
        index=dates,
    )
    signals = {
        "outer": [{"idx": 10, "price": df["avg"].iloc[10], "type": "BUY", "date": dates[10]}],
        "inner": [{"idx": 20, "price": df["avg"].iloc[20], "type": "SELL", "date": dates[20]}],
    }
    output_path = tmp_path / "dashboard_bollinger_signal.png"

    figure = generate_dashboard_bollinger_chart(df, signals, str(output_path))

    assert output_path.exists()
    assert len(figure.axes) == 1


def test_generate_dashboard_chart_script_uses_dataset_without_training(tmp_path):
    dates = pd.date_range("2026-04-01", periods=35, freq="D")
    avg = pd.Series([6100 + i * 6 for i in range(35)], index=dates)
    df = pd.DataFrame(
        {
            "date": dates,
            "avg": avg.values,
            "ma20": avg.rolling(3, min_periods=1).mean().values,
            "upper_1_8s": (avg + 120).values,
            "lower_1_8s": (avg - 120).values,
            "upper_1_2s": (avg + 80).values,
            "lower_1_2s": (avg - 80).values,
            "bw_change_3d": [0.0] * 35,
            "pct_b_1_8s": [0.5] * 35,
            "bw_1_8s": [4.0] * 35,
            "ma20_slope_3d": [1.0] * 35,
            "pct_b_1_2s": [0.5] * 35,
        }
    )
    data_path = tmp_path / "full_dataset.csv"
    output_path = tmp_path / "dashboard_bollinger_signal.png"
    df.to_csv(data_path, index=False)

    generated_path = generate_dashboard_chart(str(data_path), str(output_path), start_date="2026-04-01")

    assert generated_path == str(output_path)
    assert output_path.exists()


def test_daily_refresh_commands_collect_data_then_generate_dashboard_chart():
    commands = build_refresh_commands("python")

    assert commands == [
        ["python", "src/data_collection/fetch_pta_data.py"],
        ["python", "src/data_collection/fetch_related.py"],
        ["python", "src/data_collection/fetch_macro.py"],
        ["python", "src/data_collection/merge_data.py"],
        ["python", "src/preprocessing/feature_engineering.py"],
        ["python", "scripts/generate_dashboard_bollinger_chart.py"],
    ]
    assert ["python", "main.py"] not in commands


def test_daily_refresh_creates_data_directories(tmp_path):
    ensure_project_dirs(tmp_path)

    assert (tmp_path / "data" / "raw").is_dir()
    assert (tmp_path / "data" / "processed").is_dir()
    assert (tmp_path / "outputs" / "predictions").is_dir()


def test_calculate_bollinger_trade_metrics_closes_all_open_longs_on_sell():
    signals = {
        "outer": [
            {"idx": 1, "date": pd.Timestamp("2026-04-01"), "type": "BUY", "price": 100.0},
            {"idx": 2, "date": pd.Timestamp("2026-04-02"), "type": "BUY", "price": 120.0},
            {"idx": 3, "date": pd.Timestamp("2026-04-03"), "type": "SELL", "price": 132.0},
            {"idx": 4, "date": pd.Timestamp("2026-04-04"), "type": "BUY", "price": 150.0},
        ],
        "inner": [
            {"idx": 5, "date": pd.Timestamp("2026-04-05"), "type": "SELL", "price": 165.0},
        ],
    }

    metrics = calculate_bollinger_trade_metrics(signals)

    assert metrics["longEntryCount"] == 3
    assert metrics["shortSignalCount"] == 2
    assert metrics["closedTradeCount"] == 3
    assert metrics["openLongUnits"] == 0
    assert metrics["totalReturn"] == 0.52
    assert metrics["totalReturnPercent"] == 52.0


def test_generate_dashboard_chart_writes_metrics_json(tmp_path):
    dates = pd.date_range("2026-04-01", periods=35, freq="D")
    avg = pd.Series([6100 + i * 6 for i in range(35)], index=dates)
    df = pd.DataFrame(
        {
            "date": dates,
            "avg": avg.values,
            "ma20": avg.rolling(3, min_periods=1).mean().values,
            "upper_1_8s": (avg + 120).values,
            "lower_1_8s": (avg - 120).values,
            "upper_1_2s": (avg + 80).values,
            "lower_1_2s": (avg - 80).values,
            "bw_change_3d": [0.0] * 35,
            "pct_b_1_8s": [0.5] * 35,
            "bw_1_8s": [4.0] * 35,
            "ma20_slope_3d": [1.0] * 35,
            "pct_b_1_2s": [0.5] * 35,
        }
    )
    data_path = tmp_path / "full_dataset.csv"
    output_path = tmp_path / "dashboard_bollinger_signal.png"
    metrics_path = tmp_path / "dashboard_bollinger_metrics.json"
    df.to_csv(data_path, index=False)

    generate_dashboard_chart(
        str(data_path),
        str(output_path),
        metrics_path=str(metrics_path),
        start_date="2026-04-01",
    )

    assert metrics_path.exists()
