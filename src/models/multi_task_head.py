import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MultiTaskHead(nn.Module):
    """Predict return, reconstructed next price, and direction logits."""

    def __init__(self, input_size: int, hidden_size: int = 32, num_classes: int = 3, target_mode: str = "return"):
        super(MultiTaskHead, self).__init__()
        if target_mode not in {"return", "delta"}:
            raise ValueError("target_mode must be 'return' or 'delta'")
        self.target_mode = target_mode

        self.shared_fc = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_classes),
        )
        self.register_buffer("regression_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("regression_std", torch.tensor(1.0, dtype=torch.float32))
        self._has_regression_stats = False

    def set_regression_stats(self, regression_mean: float, regression_std: float):
        self.regression_mean.fill_(float(regression_mean))
        self.regression_std.fill_(float(regression_std) if float(regression_std) > 0 else 1.0)
        self._has_regression_stats = True

    def denormalize_regression_output(self, prediction: torch.Tensor) -> torch.Tensor:
        if self._has_regression_stats:
            return prediction * self.regression_std + self.regression_mean
        return prediction

    def forward(
        self,
        x: torch.Tensor,
        current_price: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared = self.shared_fc(x)
        return_pred = self.regression_head(shared)
        decoded_pred = self.denormalize_regression_output(return_pred)

        if current_price is not None:
            if self.target_mode == "delta":
                price_pred = current_price.unsqueeze(-1) + decoded_pred
            else:
                price_pred = current_price.unsqueeze(-1) * (1 + decoded_pred)
        else:
            price_pred = decoded_pred

        direction_pred = self.classification_head(shared)
        return return_pred, price_pred, direction_pred


class MultiTaskLoss(nn.Module):
    """Weighted price, return, direction, and derivative supervision."""

    def __init__(
        self,
        lambda_price: float = 1.0,
        lambda_return: float = 1.0,
        lambda_class: float = 0.5,
        lambda_derivative: float = 0.0,
        lambda_direction: float = 0.0,
        lambda_turning: float = 0.0,
        magnitude_weight_mode: str = "none",
        magnitude_weight_high: float = 1.0,
        magnitude_weight_threshold_scale: float = 1.0,
        derivative_mode: str = "price",
        target_mode: str = "return",
        direction_temperature: float = 0.002,
        direction_epsilon: float = 0.001,
        class_weights: torch.Tensor = None,
    ):
        super(MultiTaskLoss, self).__init__()

        self.lambda_price = lambda_price
        self.lambda_return = lambda_return
        self.lambda_class = lambda_class
        self.lambda_derivative = lambda_derivative
        self.lambda_direction = lambda_direction
        self.lambda_turning = lambda_turning
        if magnitude_weight_mode not in {"none", "step"}:
            raise ValueError("magnitude_weight_mode must be 'none' or 'step'")
        self.magnitude_weight_mode = magnitude_weight_mode
        self.magnitude_weight_high = max(float(magnitude_weight_high), 1.0)
        self.magnitude_weight_threshold_scale = max(float(magnitude_weight_threshold_scale), 0.0)
        self.direction_temperature = max(float(direction_temperature), 1e-6)
        self.direction_epsilon = max(float(direction_epsilon), 0.0)
        if derivative_mode not in {"price", "return"}:
            raise ValueError("derivative_mode must be 'price' or 'return'")
        if target_mode not in {"return", "delta"}:
            raise ValueError("target_mode must be 'return' or 'delta'")
        self.derivative_mode = derivative_mode
        self.target_mode = target_mode
        self.price_loss = nn.MSELoss()
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.register_buffer("price_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("price_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("regression_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("regression_std", torch.tensor(1.0, dtype=torch.float32))
        self._has_price_stats = False
        self._has_regression_stats = False

    def set_price_stats(self, price_mean: float, price_std: float):
        self.price_mean.fill_(float(price_mean))
        self.price_std.fill_(float(price_std) if float(price_std) > 0 else 1.0)
        self._has_price_stats = True

    def set_regression_stats(self, regression_mean: float, regression_std: float):
        self.regression_mean.fill_(float(regression_mean))
        self.regression_std.fill_(float(regression_std) if float(regression_std) > 0 else 1.0)
        self._has_regression_stats = True

    def normalize_regression_target(self, target: torch.Tensor) -> torch.Tensor:
        if self._has_regression_stats:
            return (target - self.regression_mean) / self.regression_std
        return target

    def denormalize_regression_output(self, prediction: torch.Tensor) -> torch.Tensor:
        if self._has_regression_stats:
            return prediction * self.regression_std + self.regression_mean
        return prediction

    def _weighted_mse(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor = None,
    ) -> torch.Tensor:
        squared_error = (prediction - target) ** 2
        if weights is None:
            return squared_error.mean()
        return (squared_error * weights).mean()

    def _compute_magnitude_weights(self, raw_target: torch.Tensor) -> torch.Tensor:
        if self.magnitude_weight_mode == "none":
            return torch.ones_like(raw_target)

        if self._has_regression_stats:
            scale = self.regression_std.to(device=raw_target.device, dtype=raw_target.dtype)
        else:
            scale = raw_target.detach().std(unbiased=False)
            if not torch.isfinite(scale) or scale <= 0:
                scale = torch.tensor(1.0, device=raw_target.device, dtype=raw_target.dtype)

        threshold = self.magnitude_weight_threshold_scale * scale.clamp_min(1e-6)
        return torch.where(
            raw_target.abs() >= threshold,
            torch.full_like(raw_target, self.magnitude_weight_high),
            torch.ones_like(raw_target),
        )

    def _to_return_space(
        self,
        regression_value: torch.Tensor,
        current_price: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.target_mode == "delta":
            if current_price is None:
                return regression_value
            safe_price = current_price.clamp_min(1e-6)
            return regression_value / safe_price
        return regression_value

    def forward(
        self,
        return_pred: torch.Tensor,
        return_target: torch.Tensor,
        price_pred: torch.Tensor,
        direction_pred: torch.Tensor,
        direction_target: torch.Tensor,
        price_target: torch.Tensor = None,
        current_price: torch.Tensor = None,
        target_price: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        normalized_return_target = self.normalize_regression_target(return_target)
        target_weights = self._compute_magnitude_weights(return_target)
        loss_return = self._weighted_mse(return_pred.squeeze(-1), normalized_return_target, target_weights)
        loss_price = torch.tensor(0.0, device=return_pred.device)
        loss_derivative = torch.tensor(0.0, device=return_pred.device)
        loss_direction = torch.tensor(0.0, device=return_pred.device)
        loss_turning = torch.tensor(0.0, device=return_pred.device)
        pred_return = return_pred.squeeze(-1)
        pred_price = price_pred.squeeze(-1)
        decoded_pred_return = self.denormalize_regression_output(pred_return)

        if self.lambda_price > 0 and price_target is not None and self._has_price_stats:
            normalized_pred_price = (pred_price - self.price_mean) / self.price_std
            loss_price = self.price_loss(normalized_pred_price, price_target)
        elif self.lambda_price > 0 and target_price is not None:
            loss_price = self.price_loss(pred_price, target_price)

        if self.lambda_derivative > 0 and pred_return.shape[0] > 1:
            if self.derivative_mode == "return":
                pred_diff = pred_return[1:] - pred_return[:-1]
                target_diff = normalized_return_target[1:] - normalized_return_target[:-1]
            elif price_target is not None and self._has_price_stats:
                normalized_pred_price = (pred_price - self.price_mean) / self.price_std
                pred_diff = normalized_pred_price[1:] - normalized_pred_price[:-1]
                target_diff = price_target[1:] - price_target[:-1]
            elif target_price is not None:
                pred_diff = pred_price[1:] - pred_price[:-1]
                target_diff = target_price[1:] - target_price[:-1]
            else:
                pred_diff = None
                target_diff = None

            if pred_diff is not None:
                pair_weights = torch.maximum(target_weights[1:], target_weights[:-1])
                loss_derivative = self._weighted_mse(pred_diff, target_diff, pair_weights)

        pred_direction_view = self._to_return_space(decoded_pred_return, current_price)
        target_direction_view = self._to_return_space(return_target, current_price)
        valid_direction_mask = target_direction_view.abs() > self.direction_epsilon

        if self.lambda_direction > 0 and valid_direction_mask.any():
            direction_sign = torch.sign(target_direction_view[valid_direction_mask])
            signed_logits = pred_direction_view[valid_direction_mask] / self.direction_temperature
            loss_direction = F.softplus(-direction_sign * signed_logits).mean()

        if self.lambda_turning > 0 and pred_direction_view.shape[0] > 1:
            valid_turning_mask = valid_direction_mask[1:] & valid_direction_mask[:-1]
            if valid_turning_mask.any():
                pred_turn_signal = torch.tanh(pred_direction_view / self.direction_temperature)
                target_turn_signal = torch.sign(target_direction_view)
                pred_turn = pred_turn_signal[1:] * pred_turn_signal[:-1]
                target_turn = target_turn_signal[1:] * target_turn_signal[:-1]
                loss_turning = self.mse_loss(pred_turn[valid_turning_mask], target_turn[valid_turning_mask])

        loss_class = self.ce_loss(direction_pred, direction_target)
        total_loss = (
            self.lambda_price * loss_price
            + self.lambda_return * loss_return
            + self.lambda_class * loss_class
            + self.lambda_derivative * loss_derivative
            + self.lambda_direction * loss_direction
            + self.lambda_turning * loss_turning
        )

        loss_dict = {
            "price": loss_price.item(),
            "return": loss_return.item(),
            "classification": loss_class.item(),
            "derivative": loss_derivative.item(),
            "direction": loss_direction.item(),
            "turning": loss_turning.item(),
            "total": total_loss.item(),
        }
        return total_loss, loss_dict