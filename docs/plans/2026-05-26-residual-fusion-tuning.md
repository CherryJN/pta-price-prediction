# Residual Fusion Tuning Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Improve PTA price forecasting by removing ineffective derivative loss, adding a Ridge + LSTM-Forest residual fusion pipeline, and creating a reproducible hyperparameter search runner.

**Architecture:** Keep the existing LSTM-Forest training path intact, then add an optional residual baseline layer that trains Ridge on next-day price deltas and trains LSTM-Forest on the remaining residual target. Hyperparameter search should generate ordinary config variants, run real train/evaluate cycles, and write CSV/JSON artifacts that can be cited in the paper.

**Tech Stack:** Python, PyTorch, scikit-learn Ridge, pandas, pytest, existing `Trainer` and `prepare_data` utilities.

---

### Task 1: Make Derivative-Free the Default Experimental Main Model

**Files:**
- Modify: `configs/config.yaml`
- Test: `tests/test_trainer_adaptive_derivative.py`

**Steps:**
1. Add a test or assertion path confirming `Trainer` preserves `model.lambda_derivative`.
2. Set `model.lambda_derivative`, `training.adaptive_derivative.base_weight`, `low_weight`, and `high_weight` to `0.0`.
3. Keep adaptive derivative disabled or harmless unless a variant explicitly enables it.
4. Run `pytest tests/test_trainer_adaptive_derivative.py -q`.

### Task 2: Add Residual Fusion Utilities

**Files:**
- Create: `src/training/residual_fusion.py`
- Test: `tests/test_residual_fusion.py`

**Steps:**
1. Write tests for Ridge delta predictions aligned to the test index.
2. Write tests for residual target construction: `target_delta - ridge_delta`.
3. Implement helpers that build Ridge predictions and residual-adjusted data without future leakage.
4. Run `pytest tests/test_residual_fusion.py -q`.

### Task 3: Add Real Residual Fusion Runner

**Files:**
- Create: `scripts/run_residual_fusion_experiment.py`
- Test: `tests/test_residual_fusion_runner.py`

**Steps:**
1. Test that runner config sets `lambda_derivative=0.0`.
2. Test that output prediction frames contain `ridge_price`, `residual_price`, `predicted_price`, and `actual_price`.
3. Implement runner using RF-selected features, Ridge baseline, and one LSTM-Forest residual correction model.
4. Write predictions, metrics, and manifest under `outputs/reports/residual_fusion`.

### Task 4: Add Hyperparameter Search Runner

**Files:**
- Create: `scripts/run_hyperparameter_search.py`
- Test: `tests/test_hyperparameter_search.py`

**Steps:**
1. Test that the search space expands deterministic trial configs.
2. Test that trial results are ranked by validation or test MAE.
3. Search over `num_models`, `hidden_size`, `dropout`, `lambda_class`, `lambda_direction`, `lr`, and residual fusion on/off.
4. Keep `lambda_derivative=0.0` in the default search space.
5. Write `search_results.csv` and `best_config.yaml`.

### Task 5: Verify and Run a Small Real Search

**Files:**
- Generated: `outputs/reports/residual_fusion/*`
- Generated: `outputs/reports/hyperparameter_search/*`

**Steps:**
1. Run focused tests for new modules and existing report/trainer tests.
2. Run one residual fusion experiment on CUDA.
3. Run a small bounded search, for example 6 to 8 real trials, before any large overnight run.
4. Compare against the current best baselines: Ridge, no-derivative LSTM-Forest, and GARCH.
