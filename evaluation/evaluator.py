from __future__ import annotations

from contextlib import nullcontext

import torch

from evaluation.metrics import ForecastMetrics


def _move_to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    precision: str = "fp32",
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    metrics = ForecastMetrics()
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if precision == "bf16" and device.type == "cuda"
        else nullcontext()
    )
    try:
        for inputs, target in data_loader:
            inputs = _move_to_device(inputs, device)
            target = target.to(device, non_blocking=True)
            with autocast:
                prediction = model(inputs)
            metrics.update(prediction, target)
    finally:
        model.train(was_training)
    return metrics.compute()
