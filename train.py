#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data_loader import build_data_loader
from model import HiSTra, HiSTraConfig
from trainer import Trainer
from utils import configure_precision, load_config, select_device, set_seed


def build_optimizer(model: torch.nn.Module, config: dict):
    optimizer_type = config.get("type", "Adam")
    optimizer_class = getattr(torch.optim, optimizer_type)
    arguments = {key: value for key, value in config.items() if key != "type"}
    return optimizer_class(model.parameters(), **arguments)


def build_scheduler(optimizer, config: dict | None):
    if not config:
        return None
    scheduler_type = config.get("type", "StepLR")
    scheduler_class = getattr(torch.optim.lr_scheduler, scheduler_type)
    arguments = {key: value for key, value in config.items() if key != "type"}
    return scheduler_class(optimizer, **arguments)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HiSTra")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument(
        "--init-checkpoint",
        help="Load pretrained HiSTra weights without restoring optimizer/epoch",
    )
    arguments = parser.parse_args()
    if arguments.resume and arguments.init_checkpoint:
        parser.error("--resume and --init-checkpoint are mutually exclusive")

    config = load_config(arguments.config)
    set_seed(int(config.get("seed", 0)))
    device = select_device(config.get("device", "auto"))
    training_config = config["training"]
    configure_precision(training_config.get("precision", "fp32"))

    model_config = HiSTraConfig.from_dict(config["model"])
    model = HiSTra(model_config).to(device)
    if arguments.init_checkpoint:
        checkpoint = torch.load(
            arguments.init_checkpoint,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state"], strict=True)
    train_loader = build_data_loader(
        config["data"],
        model_config.history_length,
        model_config.forecast_horizon,
        split="train",
    )
    validation_loader = None
    if training_config.get("validate", True):
        validation_loader = build_data_loader(
            config["data"],
            model_config.history_length,
            model_config.forecast_horizon,
            split="val",
        )

    optimizer = build_optimizer(model, config["optimizer"])
    scheduler = build_scheduler(optimizer, config.get("scheduler"))
    output_dir = Path(config.get("output_dir", "checkpoints/histra"))
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        validation_loader=validation_loader,
        scheduler=scheduler,
        device=device,
        config=training_config,
        output_dir=output_dir,
    )
    if arguments.resume:
        trainer.resume(arguments.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
