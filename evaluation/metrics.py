from __future__ import annotations

import math

import torch


class ForecastMetrics:
    def __init__(self) -> None:
        self.absolute_error = 0.0
        self.squared_error = 0.0
        self.num_values = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Metric shapes differ: {prediction.shape} != {target.shape}"
            )
        error = prediction.detach().to(torch.float64) - target.to(torch.float64)
        self.absolute_error += error.abs().sum().item()
        self.squared_error += error.square().sum().item()
        self.num_values += error.numel()

    def compute(self) -> dict[str, float]:
        if self.num_values == 0:
            raise ValueError("No values were added to metrics")
        return {
            "MAE": self.absolute_error / self.num_values,
            "RMSE": math.sqrt(self.squared_error / self.num_values),
        }
