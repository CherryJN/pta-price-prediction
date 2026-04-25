import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.trainer import Trainer


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))
        self.loss_fn = type(
            "LossConfig",
            (),
            {
                "lambda_price": 0.0,
                "lambda_return": 1.0,
                "lambda_class": 0.0,
                "lambda_derivative": 0.0,
                "derivative_mode": "return",
                "target_mode": "delta",
                "set_price_stats": lambda self, mean, std: None,
            },
        )()
        self.recorded_targets = []
        self.recorded_derivative_weights = []

    def forward(
        self,
        x,
        current_price=None,
        return_target=None,
        price_target=None,
        direction_target=None,
        target_price=None,
        return_loss=True,
    ):
        del x, price_target, direction_target, target_price, return_loss
        self.recorded_targets.append(return_target.detach().cpu().clone())
        self.recorded_derivative_weights.append(float(self.loss_fn.lambda_derivative))
        batch = current_price.shape[0]
        prediction = self.dummy.expand(batch)
        loss = ((prediction - return_target) ** 2).mean()
        return prediction.unsqueeze(-1), current_price, torch.zeros((batch, 3)), {"loss": loss}


def test_trainer_uses_price_delta_target_when_model_target_mode_is_delta():
    model = RecordingModel()
    trainer = Trainer(
        model=model,
        config={"lr": 0.001, "weight_decay": 0.0, "adaptive_derivative": {"enabled": False, "base_weight": 0.0}},
        device="cpu",
    )

    batch_x = torch.zeros((2, 3, 1), dtype=torch.float32)
    batch_return = torch.tensor([0.1, 0.2], dtype=torch.float32)
    batch_price = torch.zeros(2, dtype=torch.float32)
    batch_direction = torch.zeros(2, dtype=torch.long)
    batch_current = torch.tensor([100.0, 200.0], dtype=torch.float32)
    batch_target = torch.tensor([105.0, 190.0], dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(batch_x, batch_return, batch_price, batch_direction, batch_current, batch_target),
        batch_size=2,
        shuffle=False,
    )

    trainer.train(loader, loader, epochs=1, early_stop_patience=1)

    assert len(model.recorded_targets) >= 1
    assert torch.allclose(model.recorded_targets[0], torch.tensor([5.0, -10.0]))


def test_trainer_resolves_adaptive_derivative_weight_from_delta_targets_in_delta_mode():
    model = RecordingModel()
    trainer = Trainer(
        model=model,
        config={
            "lr": 0.001,
            "weight_decay": 0.0,
            "adaptive_derivative": {
                "enabled": True,
                "base_weight": 2.0,
                "low_volatility_threshold": 20.0,
                "high_volatility_threshold": 40.0,
                "low_weight": 0.5,
                "high_weight": 10.0,
            },
        },
        device="cpu",
    )

    batch_x = torch.zeros((2, 3, 1), dtype=torch.float32)
    batch_return = torch.tensor([0.1, 0.2], dtype=torch.float32)
    batch_price = torch.zeros(2, dtype=torch.float32)
    batch_direction = torch.zeros(2, dtype=torch.long)
    batch_current = torch.tensor([100.0, 200.0], dtype=torch.float32)
    batch_target = torch.tensor([105.0, 190.0], dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(batch_x, batch_return, batch_price, batch_direction, batch_current, batch_target),
        batch_size=2,
        shuffle=False,
    )

    trainer.train(loader, loader, epochs=1, early_stop_patience=1)

    assert len(model.recorded_derivative_weights) >= 1
    assert model.recorded_derivative_weights[0] == 0.5
