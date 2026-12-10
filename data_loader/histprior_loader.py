from __future__ import annotations

from torch.utils.data import DataLoader

from data_loader.histprior_dataset import (
    HiSTPriorDataset,
    TaskBatchSampler,
    histprior_collate_fn,
)


def build_histprior_loader(
    config: dict,
    history_length: int,
    forecast_horizon: int,
    split: str,
) -> DataLoader:
    dataset = HiSTPriorDataset(
        manifest_paths=config["manifest_paths"],
        history_length=history_length,
        forecast_horizon=forecast_horizon,
        split=split,
        window_stride=config.get("window_stride", 1),
        laplacian_pe_dim=config.get("laplacian_pe_dim", 16),
        coordinate_graph_k=config.get("coordinate_graph_k", 8),
        task_cache_size=config.get("task_cache_size", 2),
    )
    is_training = split == "train"
    batch_sampler = TaskBatchSampler(
        dataset,
        batch_size=config.get("batch_size", 4),
        sampling_mode=config.get("sampling_mode", "round_robin"),
        shuffle_tasks=config.get("shuffle_tasks", is_training),
        shuffle_windows=config.get("shuffle_windows", is_training),
        batches_per_task=config.get("batches_per_task"),
        drop_last=config.get("drop_last", False),
        seed=config.get("seed", 0),
    )
    num_workers = config.get("num_workers", 0)
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=histprior_collate_fn,
        num_workers=num_workers,
        pin_memory=config.get("pin_memory", True),
        persistent_workers=bool(
            config.get("persistent_workers", False) and num_workers > 0
        ),
    )
