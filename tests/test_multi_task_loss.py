import pytest
import torch
import torch.nn.functional as F

from src.models.multi_task_head import MultiTaskHead, MultiTaskLoss


def test_multi_task_head_price_prediction_stays_one_dimensional():
    head = MultiTaskHead(input_size=4, hidden_size=4, num_classes=3)
    features = torch.randn(3, 4)
    current_price = torch.tensor([100.0, 101.0, 102.0], dtype=torch.float32)

    _, price_pred, _ = head(features, current_price)

    assert price_pred.shape == (3, 1)


def test_multi_task_head_can_reconstruct_price_from_additive_delta():
    head = MultiTaskHead(input_size=4, hidden_size=4, num_classes=3, target_mode="delta")
    features = torch.randn(3, 4)
    current_price = torch.tensor([100.0, 101.0, 102.0], dtype=torch.float32)

    delta_pred, price_pred, _ = head(features, current_price)

    assert price_pred.shape == (3, 1)
    assert torch.allclose(price_pred.squeeze(-1), current_price + delta_pred.squeeze(-1))


def test_multi_task_loss_matches_price_return_direction_and_derivative_formula():
    loss_fn = MultiTaskLoss(
        lambda_price=1.0,
        lambda_return=2.0,
        lambda_class=0.5,
        lambda_derivative=0.25,
    )

    return_pred = torch.tensor([[0.10], [0.02], [0.01]], dtype=torch.float32)
    return_target = torch.tensor([0.05, 0.01, 0.03], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0], [1.5, 0.0, -0.5]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 2, 0], dtype=torch.long)
    current_price = torch.tensor([100.0, 200.0, 180.0], dtype=torch.float32)
    target_price = torch.tensor([105.0, 202.0, 185.4], dtype=torch.float32)
    price_pred = current_price * (1 + return_pred.squeeze())

    loss, loss_dict = loss_fn(
        return_pred=return_pred,
        return_target=return_target,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
        current_price=current_price,
        target_price=target_price,
    )

    expected_price = ((110.0 - 105.0) ** 2 + (204.0 - 202.0) ** 2 + (181.8 - 185.4) ** 2) / 3.0
    expected_return = ((0.10 - 0.05) ** 2 + (0.02 - 0.01) ** 2 + (0.01 - 0.03) ** 2) / 3.0
    expected_class = F.cross_entropy(direction_pred, direction_target).item()
    expected_derivative = (((204.0 - 110.0) - (202.0 - 105.0)) ** 2 + ((181.8 - 204.0) - (185.4 - 202.0)) ** 2) / 2.0
    expected_total = (
        expected_price
        + 2.0 * expected_return
        + 0.5 * expected_class
        + 0.25 * expected_derivative
    )

    assert loss.item() == pytest.approx(expected_total, abs=1e-4)
    assert loss_dict["price"] == pytest.approx(expected_price, abs=1e-4)
    assert loss_dict["return"] == pytest.approx(expected_return, abs=1e-6)
    assert loss_dict["classification"] == pytest.approx(expected_class, abs=1e-6)
    assert loss_dict["derivative"] == pytest.approx(expected_derivative, abs=1e-4)


def test_multi_task_loss_can_use_delta_targets_as_primary_regression_signal():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=2.0,
        lambda_class=0.0,
        lambda_derivative=1.0,
        derivative_mode="return",
    )

    delta_pred = torch.tensor([[10.0], [15.0], [12.0]], dtype=torch.float32)
    delta_target = torch.tensor([8.0, 10.0, 9.0], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 0, 0], dtype=torch.long)
    price_pred = torch.tensor([1010.0, 1015.0, 1012.0], dtype=torch.float32)

    loss, loss_dict = loss_fn(
        return_pred=delta_pred,
        return_target=delta_target,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
    )

    expected_main = torch.mean((delta_pred.squeeze(-1) - delta_target) ** 2).item()
    expected_derivative = torch.mean(
        (
            (delta_pred.squeeze(-1)[1:] - delta_pred.squeeze(-1)[:-1])
            - (delta_target[1:] - delta_target[:-1])
        ) ** 2
    ).item()

    assert loss.item() == pytest.approx(2.0 * expected_main + expected_derivative, abs=1e-6)
    assert loss_dict["return"] == pytest.approx(expected_main, abs=1e-6)
    assert loss_dict["derivative"] == pytest.approx(expected_derivative, abs=1e-6)


def test_multi_task_loss_can_normalize_delta_targets_before_computing_regression_loss():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=1.0,
        lambda_class=0.0,
        lambda_derivative=1.0,
        derivative_mode="return",
        target_mode="delta",
    )
    loss_fn.set_regression_stats(regression_mean=10.0, regression_std=2.0)

    delta_pred = torch.tensor([[0.0], [1.0], [-1.0]], dtype=torch.float32)
    delta_target = torch.tensor([10.0, 12.0, 8.0], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 0, 0], dtype=torch.long)
    price_pred = torch.tensor([1010.0, 1012.0, 1008.0], dtype=torch.float32)

    loss, loss_dict = loss_fn(
        return_pred=delta_pred,
        return_target=delta_target,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
    )

    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert loss_dict["return"] == pytest.approx(0.0, abs=1e-6)
    assert loss_dict["derivative"] == pytest.approx(0.0, abs=1e-6)


def test_multi_task_loss_can_use_normalized_price_targets_to_keep_loss_scales_consistent():
    loss_fn = MultiTaskLoss(
        lambda_price=1.0,
        lambda_return=0.0,
        lambda_class=0.0,
        lambda_derivative=1.0,
    )
    loss_fn.set_price_stats(price_mean=1000.0, price_std=100.0)

    return_pred = torch.tensor([[0.10], [0.12], [0.11]], dtype=torch.float32)
    return_target = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 0, 0], dtype=torch.long)
    price_pred = torch.tensor([1100.0, 1120.0, 1110.0], dtype=torch.float32)
    price_target = torch.tensor([0.90, 1.00, 1.20], dtype=torch.float32)

    loss, loss_dict = loss_fn(
        return_pred=return_pred,
        return_target=return_target,
        price_pred=price_pred,
        price_target=price_target,
        direction_pred=direction_pred,
        direction_target=direction_target,
    )

    normalized_pred = torch.tensor([1.0, 1.2, 1.1], dtype=torch.float32)
    expected_price = torch.mean((normalized_pred - price_target) ** 2).item()
    expected_derivative = torch.mean(
        ((normalized_pred[1:] - normalized_pred[:-1]) - (price_target[1:] - price_target[:-1])) ** 2
    ).item()

    assert loss.item() == pytest.approx(expected_price + expected_derivative, abs=1e-6)
    assert loss_dict["price"] == pytest.approx(expected_price, abs=1e-6)
    assert loss_dict["derivative"] == pytest.approx(expected_derivative, abs=1e-6)


def test_multi_task_loss_can_regularize_return_dynamics_without_price_level_supervision():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=1.0,
        lambda_class=0.0,
        lambda_derivative=2.0,
        derivative_mode="return",
    )

    return_pred = torch.tensor([[0.10], [0.20], [0.15]], dtype=torch.float32)
    return_target = torch.tensor([0.00, 0.10, 0.05], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 0, 0], dtype=torch.long)
    price_pred = torch.tensor([10000.0, 20000.0, 30000.0], dtype=torch.float32)
    target_price = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

    loss, loss_dict = loss_fn(
        return_pred=return_pred,
        return_target=return_target,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
        target_price=target_price,
    )

    expected_return = torch.mean((return_pred.squeeze(-1) - return_target) ** 2).item()
    expected_derivative = torch.mean(
        (
            (return_pred.squeeze(-1)[1:] - return_pred.squeeze(-1)[:-1])
            - (return_target[1:] - return_target[:-1])
        ) ** 2
    ).item()

    assert loss.item() == pytest.approx(expected_return + 2.0 * expected_derivative, abs=1e-6)
    assert loss_dict["price"] == pytest.approx(0.0, abs=1e-8)
    assert loss_dict["return"] == pytest.approx(expected_return, abs=1e-6)
    assert loss_dict["derivative"] == pytest.approx(expected_derivative, abs=1e-6)


def test_multi_task_loss_adds_direction_penalty_when_regression_sign_is_wrong():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=0.0,
        lambda_class=0.0,
        lambda_derivative=0.0,
        lambda_direction=1.0,
        target_mode="delta",
        direction_temperature=0.001,
    )

    current_price = torch.tensor([100.0, 100.0], dtype=torch.float32)
    target_delta = torch.tensor([5.0, -5.0], dtype=torch.float32)
    direction_pred = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    direction_target = torch.tensor([0, 0], dtype=torch.long)
    price_pred = current_price.clone()

    aligned_loss, aligned_dict = loss_fn(
        return_pred=torch.tensor([[5.0], [-5.0]], dtype=torch.float32),
        return_target=target_delta,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
        current_price=current_price,
    )
    misaligned_loss, misaligned_dict = loss_fn(
        return_pred=torch.tensor([[-5.0], [5.0]], dtype=torch.float32),
        return_target=target_delta,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
        current_price=current_price,
    )

    assert misaligned_loss.item() > aligned_loss.item()
    assert misaligned_dict["direction"] > aligned_dict["direction"]


def test_multi_task_loss_adds_turning_penalty_when_regression_misses_inflections():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=0.0,
        lambda_class=0.0,
        lambda_derivative=0.0,
        lambda_turning=1.0,
        target_mode="delta",
        direction_temperature=0.001,
    )

    current_price = torch.tensor([100.0, 100.0, 100.0], dtype=torch.float32)
    target_delta = torch.tensor([5.0, -5.0, 5.0], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 0, 0], dtype=torch.long)
    price_pred = current_price.clone()

    aligned_loss, aligned_dict = loss_fn(
        return_pred=torch.tensor([[5.0], [-5.0], [5.0]], dtype=torch.float32),
        return_target=target_delta,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
        current_price=current_price,
    )
    misaligned_loss, misaligned_dict = loss_fn(
        return_pred=torch.tensor([[5.0], [5.0], [5.0]], dtype=torch.float32),
        return_target=target_delta,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
        current_price=current_price,
    )

    assert misaligned_loss.item() > aligned_loss.item()
    assert misaligned_dict["turning"] > aligned_dict["turning"]


def test_multi_task_loss_can_upweight_large_delta_regression_errors():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=1.0,
        lambda_class=0.0,
        lambda_derivative=0.0,
        target_mode="delta",
        magnitude_weight_mode="step",
        magnitude_weight_high=4.0,
        magnitude_weight_threshold_scale=0.5,
    )
    loss_fn.set_regression_stats(regression_mean=0.0, regression_std=10.0)

    delta_pred = torch.tensor([[0.0], [0.0]], dtype=torch.float32)
    delta_target = torch.tensor([2.0, 12.0], dtype=torch.float32)
    direction_pred = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    direction_target = torch.tensor([0, 0], dtype=torch.long)
    price_pred = torch.tensor([100.0, 100.0], dtype=torch.float32)

    loss, loss_dict = loss_fn(
        return_pred=delta_pred,
        return_target=delta_target,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
    )

    expected = (((0.0 - 0.2) ** 2) * 1.0 + ((0.0 - 1.2) ** 2) * 4.0) / 2.0
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    assert loss_dict["return"] == pytest.approx(expected, abs=1e-6)


def test_multi_task_loss_can_upweight_large_delta_derivative_errors():
    loss_fn = MultiTaskLoss(
        lambda_price=0.0,
        lambda_return=0.0,
        lambda_class=0.0,
        lambda_derivative=1.0,
        derivative_mode="return",
        target_mode="delta",
        magnitude_weight_mode="step",
        magnitude_weight_high=3.0,
        magnitude_weight_threshold_scale=0.5,
    )
    loss_fn.set_regression_stats(regression_mean=0.0, regression_std=10.0)

    delta_pred = torch.tensor([[0.0], [0.0], [0.0]], dtype=torch.float32)
    delta_target = torch.tensor([1.0, 2.0, 12.0], dtype=torch.float32)
    direction_pred = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    direction_target = torch.tensor([0, 0, 0], dtype=torch.long)
    price_pred = torch.tensor([100.0, 100.0, 100.0], dtype=torch.float32)

    loss, loss_dict = loss_fn(
        return_pred=delta_pred,
        return_target=delta_target,
        price_pred=price_pred,
        direction_pred=direction_pred,
        direction_target=direction_target,
    )

    target_diff = torch.tensor([0.1, 1.0], dtype=torch.float32)
    expected = ((target_diff[0] ** 2) * 1.0 + (target_diff[1] ** 2) * 3.0) / 2.0
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    assert loss_dict["derivative"] == pytest.approx(expected.item(), abs=1e-6)
