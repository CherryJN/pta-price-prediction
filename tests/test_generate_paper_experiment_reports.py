import json

import pandas as pd

from scripts.generate_paper_experiment_reports import build_ablation_table, generate_reports


def test_build_ablation_table_marks_expensive_deep_variants_pending():
    comparison = pd.DataFrame(
        {"mae": [1.0], "rmse": [2.0]},
        index=pd.Index(["LSTM-Forest"], name="model"),
    )

    table = build_ablation_table(comparison)

    assert table.iloc[0]["variant"].startswith("Full:")
    assert "No derivative loss" in table["variant"].tolist()
    assert table[table["variant"] == "No derivative loss"].iloc[0]["status"] == "pending_retrain_or_optional_dependency"


def test_build_ablation_table_uses_real_ablation_metrics_when_available():
    comparison = pd.DataFrame(
        {"mae": [1.0], "rmse": [2.0], "mape": [0.5]},
        index=pd.Index(["LSTM-Forest"], name="model"),
    )
    real_metrics = pd.DataFrame(
        {
            "mae": [1.1, 1.2, 1.3, 1.4, 1.5],
            "rmse": [2.1, 2.2, 2.3, 2.4, 2.5],
            "mape": [0.6, 0.7, 0.8, 0.9, 1.0],
        },
        index=pd.Index(
            ["full_lstm_forest", "no_rf_selection", "no_derivative_loss", "single_task", "single_lstm"],
            name="model",
        ),
    )

    table = build_ablation_table(comparison, real_metrics=real_metrics)

    assert table[table["variant"] == "No derivative loss"].iloc[0]["mae"] == 1.3
    assert table[table["variant"] == "No derivative loss"].iloc[0]["status"] == "completed"
    assert table[table["variant"] == "GRU"].iloc[0]["status"] == "pending_retrain_or_optional_dependency"


def test_build_ablation_table_uses_real_extra_benchmark_metrics_when_available():
    comparison = pd.DataFrame(
        {"mae": [1.0], "rmse": [2.0], "mape": [0.5]},
        index=pd.Index(["LSTM-Forest"], name="model"),
    )
    extra_metrics = pd.DataFrame(
        {
            "mae": [1.6, 1.7, 1.8, 1.9],
            "rmse": [2.6, 2.7, 2.8, 2.9],
            "mape": [1.6, 1.7, 1.8, 1.9],
        },
        index=pd.Index(["GRU", "Transformer", "GARCH", "XGBoost"], name="model"),
    )

    table = build_ablation_table(comparison, extra_metrics=extra_metrics)

    assert table[table["variant"] == "GRU"].iloc[0]["status"] == "completed"
    assert table[table["variant"] == "Transformer"].iloc[0]["rmse"] == 2.7
    assert table[table["variant"] == "XGBoost"].iloc[0]["mae"] == 1.9


def test_generate_reports_writes_paper_ready_outputs(tmp_path, monkeypatch):
    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    df = pd.DataFrame(
        {
            "avg": [100.0, 101.0, 102.0, 103.0, 104.0, 106.0, 105.0, 107.0],
            "feat": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0],
            "ma20": [100.0, 100.5, 101.0, 101.5, 102.0, 103.0, 104.0, 105.0],
            "upper_1_8s": [102.0, 102.5, 103.0, 103.5, 104.5, 106.5, 107.0, 108.0],
            "lower_1_8s": [98.0, 98.5, 99.0, 99.5, 100.5, 101.5, 102.0, 102.5],
            "upper_1_2s": [101.5, 102.0, 102.5, 103.0, 104.0, 106.0, 106.5, 107.5],
            "lower_1_2s": [98.5, 99.0, 99.5, 100.0, 101.0, 102.0, 102.5, 103.0],
            "bw_change_3d": [0.0] * 8,
            "pct_b_1_8s": [0.5, 0.4, 0.6, 0.3, 0.45, 0.55, 0.65, 0.4],
            "bw_1_8s": [4.0] * 8,
            "ma20_slope_3d": [1.0] * 8,
            "pct_b_1_2s": [0.5] * 8,
        },
        index=dates,
    )
    actual = pd.Series([104.0, 106.0, 105.0, 107.0], index=dates[4:], name="actual")
    proposed = pd.Series([104.5, 105.5, 105.5, 106.5], index=dates[4:], name="LSTM-Forest")

    import scripts.generate_paper_experiment_reports as report_script

    monkeypatch.setattr(report_script, "_load_config", lambda: {"data": {"target_col": "avg"}})
    monkeypatch.setattr(report_script, "_load_dataset", lambda: df)
    monkeypatch.setattr(report_script, "_load_proposed_prediction", lambda: (proposed, actual))
    monkeypatch.setattr(
        report_script,
        "build_baseline_predictions",
        lambda dataset, actual_series, config: {"Persistence": actual_series.shift(1).fillna(103.0)},
    )

    paths = generate_reports(tmp_path)

    assert paths["comparison"].exists()
    assert paths["ablation"].exists()
    assert paths["trading"].exists()
    comparison = pd.read_csv(paths["comparison"])
    assert "mae" in comparison.columns
    trading = json.loads(paths["trading"].read_text(encoding="utf-8"))
    assert "outer_signal_strategy" in trading
