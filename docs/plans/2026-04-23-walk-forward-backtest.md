# Walk-Forward Backtest Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a walk-forward backtest framework that compares the trained model against a persistence baseline on the same rolling windows.

**Architecture:** Keep the backtest logic separate from `main.py` in a dedicated training module. Reuse existing lag-aware evaluation so model and baseline share identical metrics, then expose an optional invocation path from the main entrypoint after the framework is verified.

**Tech Stack:** Python, pandas, PyTorch, pytest

---

### Task 1: Define Backtest API

**Files:**
- Create: `src/training/backtest.py`
- Test: `tests/test_backtest.py`

**Step 1: Write the failing test**

Add tests for:
- persistence baseline predicts the previous observed price
- walk-forward aggregation returns per-window rows and average metrics

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_backtest.py -q`
Expected: FAIL because the module and functions do not exist yet

**Step 3: Write minimal implementation**

Implement:
- `persistence_baseline_predict`
- `summarize_backtest_results`
- a minimal `run_walk_forward_backtest`

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_backtest.py -q`
Expected: PASS

### Task 2: Optional Entry Integration

**Files:**
- Modify: `main.py`
- Modify: `configs/config.yaml`
- Test: `tests/test_backtest.py`

**Step 1: Write the failing test**

Extend tests only if CLI/config integration needs dedicated behavior.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_backtest.py -q`

**Step 3: Write minimal implementation**

Add config-gated walk-forward execution from `main.py` so standard training remains unchanged unless enabled.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_backtest.py tests/test_prepare_data.py tests/test_multi_task_loss.py tests/test_lag_metrics.py tests/test_trainer_adaptive_derivative.py -q`
Expected: PASS
