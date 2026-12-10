"""Generic loader for real-world spatio-temporal evaluation/fine-tuning."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data_loader.spatial_graph import (
    laplacian_pe_from_coordinates,
    laplacian_positional_encoding,
)


def _load_array(value):
    if isinstance(value, (str, Path)):
        return np.load(Path(value).expanduser())
    return value


class SpatioTemporalDataset(Dataset):
    """Read a pickle bundle with X/main_data [T,N,C] and spatial metadata."""

    def __init__(
        self,
        data_path: str | Path,
        history_length: int,
        forecast_horizon: int,
        laplacian_pe_dim: int = 16,
        coordinate_graph_k: int = 8,
        window_stride: int = 1,
        fraction: float = 1.0,
    ) -> None:
        data_path = Path(data_path).expanduser().resolve()
        with data_path.open("rb") as file:
            bundle = pickle.load(file)
        values = bundle.get("X", bundle.get("main_data"))
        if values is None:
            raise KeyError(f"{data_path} must contain X or main_data")
        self.values = np.asarray(values, dtype=np.float32)
        if self.values.ndim != 3:
            raise ValueError(f"X must be [T,N,C], got {self.values.shape}")

        adjacency = _load_array(
            bundle.get("adjacency", bundle.get("adjacency_matrix"))
        )
        if adjacency is None and bundle.get("adjacency_path") is not None:
            adjacency_path = Path(bundle["adjacency_path"]).expanduser()
            if not adjacency_path.is_absolute():
                adjacency_path = data_path.parent / adjacency_path
            adjacency = np.load(adjacency_path)
        coordinates = bundle.get("coordinates", bundle.get("coords_obs"))
        if adjacency is not None:
            self.laplacian_pe = laplacian_positional_encoding(
                adjacency, laplacian_pe_dim
            )
        elif coordinates is not None:
            self.laplacian_pe = laplacian_pe_from_coordinates(
                np.asarray(coordinates, dtype=np.float32),
                laplacian_pe_dim,
                coordinate_graph_k,
            )
        else:
            raise KeyError(
                f"{data_path} must provide adjacency or node coordinates"
            )

        self.history_length = int(history_length)
        self.forecast_horizon = int(forecast_horizon)
        self.window_stride = int(window_stride)
        full_count = (
            len(self.values) - self.history_length - self.forecast_horizon
        ) // self.window_stride + 1
        self.window_count = max(0, int(full_count * fraction))

    def __len__(self) -> int:
        return self.window_count

    def __getitem__(self, index: int) -> tuple[dict, torch.Tensor]:
        start = index * self.window_stride
        history_end = start + self.history_length
        future_end = history_end + self.forecast_horizon
        return (
            {
                "history": torch.from_numpy(self.values[start:history_end]),
                "laplacian_pe": self.laplacian_pe,
            },
            torch.from_numpy(self.values[history_end:future_end]),
        )


def _collate(
    batch: list[tuple[dict, torch.Tensor]]
) -> tuple[dict, torch.Tensor]:
    inputs, targets = zip(*batch)
    return (
        {
            "history": torch.stack([item["history"] for item in inputs]),
            "laplacian_pe": inputs[0]["laplacian_pe"],
        },
        torch.stack(targets),
    )


def build_spatiotemporal_loader(
    config: dict,
    history_length: int,
    forecast_horizon: int,
    split: str,
) -> DataLoader:
    data_path = config.get(f"{split}_path") or config.get("data_path")
    if data_path is None:
        raise KeyError(f"No {split}_path or data_path in dataset config")
    dataset = SpatioTemporalDataset(
        data_path=data_path,
        history_length=history_length,
        forecast_horizon=forecast_horizon,
        laplacian_pe_dim=config.get("laplacian_pe_dim", 16),
        coordinate_graph_k=config.get("coordinate_graph_k", 8),
        window_stride=config.get("window_stride", 1),
        fraction=config.get("fraction", 1.0) if split == "train" else 1.0,
    )
    return DataLoader(
        dataset,
        batch_size=config.get("batch_size", 1),
        shuffle=config.get("shuffle", split == "train"),
        num_workers=config.get("num_workers", 0),
        pin_memory=config.get("pin_memory", True),
        collate_fn=_collate,
    )
