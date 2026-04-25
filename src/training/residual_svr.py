from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.training.lag_metrics import evaluate_lag_metrics


@dataclass
class ScaledLinearSVR:
    C: float = 1.0
    epsilon: float = 0.1
    max_iter: int = 50000

    def __post_init__(self):
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.model = None
        self.constant_target = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScaledLinearSVR":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")

        if len(y) == 0:
            raise ValueError("y must contain at least one sample")

        if np.allclose(y, y[0]):
            self.constant_target = float(y[0])
            return self

        X_scaled = self.x_scaler.fit_transform(X)
        y_scaled = self.y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        self.model = SVR(kernel="linear", C=float(self.C), epsilon=float(self.epsilon), max_iter=int(self.max_iter))
        self.model.fit(X_scaled, y_scaled)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.constant_target is not None:
            return np.full(len(X), self.constant_target, dtype=np.float64)
        if self.model is None:
            raise ValueError("Model must be fitted before predict")

        pred_scaled = self.model.predict(self.x_scaler.transform(X))
        return self.y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()


def evaluate_residual_validation_loss(
    params: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    current_price: np.ndarray,
    base_price: np.ndarray,
    config: Dict,
) -> np.ndarray:
    direction_floor = float(config.get("direction_floor", 0.55))
    lag_penalty_weight = float(config.get("lag_penalty_weight", 0.0))
    cv_splits = max(2, int(config.get("cv_splits", 3)))
    max_iter = int(config.get("max_iter", 50000))

    n_samples = len(X)
    if n_samples < 4:
        cv_splits = max(2, n_samples - 1)
    if cv_splits < 2:
        return np.full(len(params), np.inf, dtype=np.float64)

    splitter = TimeSeriesSplit(n_splits=cv_splits)
    losses = []
    for particle in params:
        log_c, log_epsilon = particle
        C = float(10 ** log_c)
        epsilon = float(10 ** log_epsilon)

        fold_losses = []
        for train_idx, val_idx in splitter.split(X):
            regressor = ScaledLinearSVR(C=C, epsilon=epsilon, max_iter=max_iter)
            regressor.fit(X[train_idx], y[train_idx])

            pred_residual = regressor.predict(X[val_idx])
            corrected_pred = base_price[val_idx] + pred_residual
            actual_price = base_price[val_idx] + y[val_idx]

            mae = float(np.mean(np.abs(corrected_pred - actual_price)))
            pred_dir = np.sign(corrected_pred - current_price[val_idx])
            true_dir = np.sign(actual_price - current_price[val_idx])
            dir_acc = float(np.mean(pred_dir == true_dir))

            loss = mae * (1.0 + max(0.0, direction_floor - dir_acc))
            if lag_penalty_weight > 0:
                lag_metrics = evaluate_lag_metrics(corrected_pred, actual_price)
                loss += lag_penalty_weight * abs(float(lag_metrics["best_phase_offset"]))
            fold_losses.append(loss)

        losses.append(float(np.mean(fold_losses)))

    return np.asarray(losses, dtype=np.float64)


def optimize_linear_svr_with_pso(
    X: np.ndarray,
    y: np.ndarray,
    current_price: np.ndarray,
    base_price: np.ndarray,
    config: Dict | None = None,
) -> Dict[str, float]:
    config = dict(config or {})
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    current_price = np.asarray(current_price, dtype=np.float64)
    base_price = np.asarray(base_price, dtype=np.float64)

    if len(X) < 4:
        return {"C": 1.0, "epsilon": 0.1, "max_iter": int(config.get("max_iter", 50000))}

    lower = np.asarray(config.get("lower_bounds", [-2.0, -4.0]), dtype=np.float64)
    upper = np.asarray(config.get("upper_bounds", [3.0, 0.0]), dtype=np.float64)
    num_particles = int(config.get("num_particles", 20))
    iters = int(config.get("iters", 25))
    inertia = float(config.get("w", 0.7))
    cognitive = float(config.get("c1", 1.5))
    social = float(config.get("c2", 1.5))
    seed = int(config.get("seed", 42))

    rng = np.random.default_rng(seed)
    positions = rng.uniform(lower, upper, size=(num_particles, len(lower)))
    velocities = np.zeros_like(positions)

    scores = evaluate_residual_validation_loss(positions, X, y, current_price, base_price, config)
    personal_best_positions = positions.copy()
    personal_best_scores = scores.copy()
    best_index = int(np.argmin(scores))
    global_best_position = positions[best_index].copy()
    global_best_score = float(scores[best_index])

    for _ in range(iters):
        r1 = rng.random(size=positions.shape)
        r2 = rng.random(size=positions.shape)
        velocities = (
            inertia * velocities
            + cognitive * r1 * (personal_best_positions - positions)
            + social * r2 * (global_best_position - positions)
        )
        positions = np.clip(positions + velocities, lower, upper)

        scores = evaluate_residual_validation_loss(positions, X, y, current_price, base_price, config)
        improved = scores < personal_best_scores
        personal_best_positions[improved] = positions[improved]
        personal_best_scores[improved] = scores[improved]

        best_index = int(np.argmin(personal_best_scores))
        best_score = float(personal_best_scores[best_index])
        if best_score < global_best_score:
            global_best_score = best_score
            global_best_position = personal_best_positions[best_index].copy()

    return {
        "C": float(10 ** global_best_position[0]),
        "epsilon": float(10 ** global_best_position[1]),
        "max_iter": int(config.get("max_iter", 50000)),
    }
