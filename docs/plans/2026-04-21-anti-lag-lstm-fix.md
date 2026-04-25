# Anti-Lag LSTM Fix Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Remove the one-step forecast lag while keeping the current LSTM-Forest model family.

**Architecture:** Keep the LSTM-Forest backbone and multi-task setup, but fix the stale input window and expand the training objective so it supervises next-price level and next-step slope in addition to return and direction. The derivative term is the paper-inspired adaptation: penalize mismatched first differences between consecutive predictions in each chronological batch.

**Tech Stack:** Python, PyTorch, pandas, pytest

---

### Task 1: Lock In Regression Tests

**Files:**
- Modify: `tests/test_prepare_data.py`
- Modify: `tests/test_multi_task_loss.py`

**Step 1: Write the failing test**

Add a `prepare_data` test that asserts the first training window includes the current day's features, not a one-day stale window.

Add a `MultiTaskLoss` test that expects weighted price, return, classification, and derivative terms.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_prepare_data.py tests/test_multi_task_loss.py -q`

Expected: failure because `prepare_data` still uses a stale window and `MultiTaskLoss` does not yet accept price and derivative supervision.

**Step 3: Write minimal implementation**

Update the training pipeline and loss signature to satisfy those tests.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_prepare_data.py tests/test_multi_task_loss.py -q`

Expected: PASS

### Task 2: Fix Data Alignment

**Files:**
- Modify: `src/training/trainer.py`
- Test: `tests/test_prepare_data.py`

**Step 1: Write the failing test**

Covered in Task 1.

**Step 2: Run test to verify it fails**

Covered in Task 1.

**Step 3: Write minimal implementation**

Change each input window from `[i-window_size:i]` to `[i-window_size+1:i+1]` so the latest feature row matches `current_price`.

Expose `target_dates` in `scaler_info` to preserve test visibility into chronological targets.

Disable train-set shuffling so consecutive samples remain adjacent for derivative regularization.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_prepare_data.py -q`

Expected: PASS

### Task 3: Add Anti-Lag Loss Terms

**Files:**
- Modify: `src/models/multi_task_head.py`
- Modify: `src/models/lstm_forest.py`
- Modify: `src/training/trainer.py`
- Modify: `configs/config.yaml`
- Test: `tests/test_multi_task_loss.py`

**Step 1: Write the failing test**

Covered in Task 1.

**Step 2: Run test to verify it fails**

Covered in Task 1.

**Step 3: Write minimal implementation**

Extend `MultiTaskLoss` to accept `price_pred`, `current_price`, and `target_price`.

Compute:
- price loss on `price_pred` vs `target_price`
- return loss on `return_pred` vs `return_target`
- classification loss on direction logits
- derivative loss on first differences of consecutive `price_pred` and `target_price` values in chronological batches

Wire the new arguments through `LSTMForest.forward()` and `Trainer.evaluate()`.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_multi_task_loss.py -q`

Expected: PASS

### Task 4: Verify End-to-End Behavior

**Files:**
- Modify: `src/training/trainer.py`
- Modify: `configs/config.yaml`

**Step 1: Write the failing test**

Use the regression tests from earlier tasks.

**Step 2: Run test to verify it fails**

Not needed if earlier tasks already establish red state.

**Step 3: Write minimal implementation**

Fix validation MAE to compare predicted price against `target_price`, not `current_price`.

Add config knobs for `lambda_price`, `lambda_return`, and `lambda_derivative`.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_prepare_data.py tests/test_multi_task_loss.py -q`

Expected: PASS
