#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import torch

from data_loader import build_data_loader
from evaluation import evaluate
from model import HiSTra, HiSTraConfig
from utils import configure_precision, load_config, select_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HiSTra")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    set_seed(int(config.get("seed", 0)))
    device = select_device(config.get("device", "auto"))
    precision = config.get("precision", "fp32")
    configure_precision(precision)

    checkpoint = torch.load(
        arguments.checkpoint, map_location=device, weights_only=False
    )
    model_config = HiSTraConfig.from_dict(checkpoint["model_config"])
    model = HiSTra(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)

    results = {}
    for dataset_name, dataset_config in config["datasets"].items():
        loader = build_data_loader(
            dataset_config,
            model_config.history_length,
            model_config.forecast_horizon,
            split=dataset_config.get("split", "test"),
        )
        results[dataset_name] = evaluate(model, loader, device, precision)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
