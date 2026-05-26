import pytest

from src.training.trainer import Trainer, resolve_derivative_weight


class _DummyLoss:
    def __init__(self, lambda_derivative):
        self.lambda_derivative = lambda_derivative

    def set_price_stats(self, price_mean, price_std):
        self.price_mean = price_mean
        self.price_std = price_std


class _DummyModel:
    def __init__(self, lambda_derivative):
        import torch

        self.loss_fn = _DummyLoss(lambda_derivative)
        self.param = torch.nn.Parameter(torch.tensor(1.0))

    def to(self, device):
        return self

    def parameters(self):
        return [self.param]


def test_resolve_derivative_weight_uses_configured_volatility_bands():
    adaptive_config = {
        "enabled": True,
        "window": 4,
        "low_volatility_threshold": 3.0,
        "high_volatility_threshold": 8.0,
        "low_weight": 0.01,
        "base_weight": 0.05,
        "high_weight": 0.1,
    }

    assert resolve_derivative_weight([100.0, 101.0, 100.0, 101.0], adaptive_config) == pytest.approx(0.01)
    assert resolve_derivative_weight([100.0, 108.0, 100.0, 108.0], adaptive_config) == pytest.approx(0.05)
    assert resolve_derivative_weight([100.0, 120.0, 95.0, 125.0], adaptive_config) == pytest.approx(0.1)


def test_resolve_derivative_weight_falls_back_to_base_weight_when_disabled():
    adaptive_config = {
        "enabled": False,
        "base_weight": 0.07,
    }

    assert resolve_derivative_weight([100.0, 101.0, 102.0], adaptive_config) == pytest.approx(0.07)


def test_trainer_keeps_model_derivative_weight_when_adaptive_disabled_even_with_base_weight():
    model = _DummyModel(lambda_derivative=0.0)

    trainer = Trainer(
        model=model,
        config={
            "lr": 0.001,
            "weight_decay": 0.0,
            "adaptive_derivative": {
                "enabled": False,
                "base_weight": 5.0,
                "low_weight": 5.0,
                "high_weight": 5.0,
            },
        },
        device="cpu",
    )

    assert trainer.base_derivative_weight == pytest.approx(0.0)
    assert trainer.model.loss_fn.lambda_derivative == pytest.approx(0.0)


def test_trainer_uses_model_lambda_derivative_as_adaptive_base_unless_explicit_override_enabled():
    model = _DummyModel(lambda_derivative=8.0)

    trainer = Trainer(
        model=model,
        config={
            "lr": 0.001,
            "weight_decay": 0.0,
            "adaptive_derivative": {
                "enabled": True,
                "window": 20,
            },
        },
        device="cpu",
    )

    assert trainer.base_derivative_weight == pytest.approx(8.0)
    assert trainer.model.loss_fn.lambda_derivative == pytest.approx(8.0)


def test_trainer_does_not_let_adaptive_base_weight_override_model_lambda_derivative_on_init():
    model = _DummyModel(lambda_derivative=8.0)

    trainer = Trainer(
        model=model,
        config={
            "lr": 0.001,
            "weight_decay": 0.0,
            "adaptive_derivative": {
                "enabled": True,
                "base_weight": 5.0,
                "low_weight": 5.0,
                "high_weight": 5.0,
            },
        },
        device="cpu",
    )

    assert trainer.base_derivative_weight == pytest.approx(8.0)
    assert trainer.model.loss_fn.lambda_derivative == pytest.approx(8.0)
