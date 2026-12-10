from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import torch

from model import forecasting_loss


def _move_to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader,
        device: torch.device,
        config: dict,
        output_dir: str | Path,
        validation_loader=None,
        scheduler=None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.precision = config.get("precision", "fp32")
        self.epochs = int(config["epochs"])
        self.gradient_clip_norm = config.get("gradient_clip_norm")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.start_epoch = 1
        self.best_validation_loss = float("inf")

    def _autocast(self):
        if self.precision == "bf16" and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _set_epoch(self, epoch: int) -> None:
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        self._set_epoch(epoch)
        loss_sum = 0.0
        for step, (inputs, target) in enumerate(self.train_loader, start=1):
            inputs = _move_to_device(inputs, self.device)
            target = target.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                prediction = self.model(inputs)
                loss = forecasting_loss(prediction, target)
            loss.backward()
            if self.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm
                )
            self.optimizer.step()
            loss_sum += loss.detach().item()
            if step % int(self.config.get("log_interval", 100)) == 0:
                print(
                    f"epoch={epoch} step={step}/{len(self.train_loader)} "
                    f"mse={loss_sum / step:.6f}",
                    flush=True,
                )
        return loss_sum / max(1, len(self.train_loader))

    @torch.no_grad()
    def validation_loss(self) -> float | None:
        if self.validation_loader is None:
            return None
        self.model.eval()
        loss_sum = 0.0
        for inputs, target in self.validation_loader:
            inputs = _move_to_device(inputs, self.device)
            target = target.to(self.device, non_blocking=True)
            with self._autocast():
                loss = forecasting_loss(self.model(inputs), target)
            loss_sum += loss.item()
        return loss_sum / max(1, len(self.validation_loader))

    def save_checkpoint(
        self, epoch: int, name: str = "checkpoint_last.pt"
    ) -> None:
        state = {
            "epoch": epoch,
            "model_config": self.model.config.__dict__,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_validation_loss": self.best_validation_loss,
        }
        if self.scheduler is not None:
            state["scheduler_state"] = self.scheduler.state_dict()
        torch.save(state, self.output_dir / name)

    def resume(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if self.scheduler is not None and "scheduler_state" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.best_validation_loss = checkpoint.get(
            "best_validation_loss", float("inf")
        )
        self.start_epoch = int(checkpoint["epoch"]) + 1

    def fit(self) -> None:
        history = []
        for epoch in range(self.start_epoch, self.epochs + 1):
            train_loss = self.train_epoch(epoch)
            validation_loss = self.validation_loss()
            if self.scheduler is not None:
                self.scheduler.step()
            record = {
                "epoch": epoch,
                "train_mse": train_loss,
                "validation_mse": validation_loss,
            }
            history.append(record)
            print(json.dumps(record), flush=True)

            self.save_checkpoint(epoch)
            if validation_loss is not None and (
                validation_loss < self.best_validation_loss
            ):
                self.best_validation_loss = validation_loss
                self.save_checkpoint(epoch, "checkpoint_best.pt")

        with (self.output_dir / "training_history.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(history, file, indent=2)
