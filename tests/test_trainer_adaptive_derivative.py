import pytest

from src.training.trainer import resolve_derivative_weight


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
