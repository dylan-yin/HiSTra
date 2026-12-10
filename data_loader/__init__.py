from data_loader.histprior_dataset import HiSTPriorDataset
from data_loader.histprior_loader import build_histprior_loader
from data_loader.spatiotemporal_dataset import (
    SpatioTemporalDataset,
    build_spatiotemporal_loader,
)


def build_data_loader(
    config: dict,
    history_length: int,
    forecast_horizon: int,
    split: str,
):
    dataset_type = config["type"]
    if dataset_type == "histprior":
        return build_histprior_loader(
            config, history_length, forecast_horizon, split
        )
    if dataset_type == "spatiotemporal":
        return build_spatiotemporal_loader(
            config, history_length, forecast_horizon, split
        )
    raise ValueError(f"Unknown dataset type: {dataset_type}")


__all__ = [
    "HiSTPriorDataset",
    "SpatioTemporalDataset",
    "build_data_loader",
    "build_histprior_loader",
    "build_spatiotemporal_loader",
]
