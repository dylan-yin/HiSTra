"""Dataset and task-aware batching for synthetic HiSTPrior tasks."""

from __future__ import annotations

import bisect
import json
import math
import pickle
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from data_loader.spatial_graph import laplacian_pe_from_coordinates


@dataclass(frozen=True)
class HiSTPriorTask:
    task_id: str
    split_path: Path
    sequence_length: int
    num_nodes: int | None = None
    num_variables: int | None = None
    seed: int | None = None


def _read_manifest(path: str | Path) -> tuple[Path, dict]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    if isinstance(manifest, list):
        manifest = {"tasks": manifest}
    if not isinstance(manifest.get("tasks"), list):
        raise ValueError(f"HiSTPrior manifest has no task list: {path}")
    return path, manifest


def _manifest_split_lengths(manifest: dict) -> dict[str, int]:
    configured = manifest.get("split_lengths")
    if configured:
        return {key: int(value) for key, value in configured.items()}

    sequence_length = manifest.get("prior", {}).get("sequence_length")
    ratios = manifest.get("split_ratios")
    if sequence_length is None or ratios is None or len(ratios) != 3:
        return {}
    ratios = np.asarray(ratios, dtype=np.float64)
    ratios /= ratios.sum()
    train_stop = int(round(sequence_length * ratios[0]))
    val_stop = int(round(sequence_length * ratios[:2].sum()))
    train_stop = max(1, min(int(sequence_length), train_stop))
    val_stop = max(train_stop, min(int(sequence_length), val_stop))
    return {
        "train": train_stop,
        "val": val_stop - train_stop,
        "test": int(sequence_length) - val_stop,
    }


def _default_split_path(
    manifest_path: Path, entry: dict, task_id: str, split: str
) -> Path:
    task_root = Path(entry.get("root", task_id))
    base = task_root if task_root.is_absolute() else manifest_path.parent / task_root
    npz_path = base / f"{split}.npz"
    if npz_path.is_file():
        return npz_path
    return base / f"{split}.pkl"


def _infer_sequence_length(path: Path) -> int:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as raw:
            values = raw["X"]
            if values.ndim != 3:
                raise ValueError(f"{path}: X must be [N,C,T], got {values.shape}")
            return int(values.shape[-1])
    with path.open("rb") as file:
        raw = pickle.load(file)
    values = raw.get("X", raw.get("X_obs"))
    if values is None:
        raise KeyError(f"{path} does not contain X or X_obs")
    return int(len(values))


def load_histprior_tasks(
    manifest_paths: str | Path | list[str | Path], split: str
) -> list[HiSTPriorTask]:
    if isinstance(manifest_paths, (str, Path)):
        manifest_paths = [manifest_paths]
    manifest_paths = list(manifest_paths)
    if not manifest_paths:
        raise ValueError("manifest_paths must contain at least one manifest")

    tasks: list[HiSTPriorTask] = []
    seen_ids: set[str] = set()
    use_namespace = len(manifest_paths) > 1
    for manifest_path in manifest_paths:
        path, manifest = _read_manifest(manifest_path)
        manifest_name = str(
            manifest.get("name")
            or manifest.get("dataset_name")
            or path.parent.name
        )
        manifest_lengths = _manifest_split_lengths(manifest)
        for entry in manifest["tasks"]:
            local_id = str(entry.get("task_id") or entry.get("name") or "").strip()
            if not local_id:
                raise ValueError(f"Task without task_id/name in {path}")
            task_id = f"{manifest_name}:{local_id}" if use_namespace else local_id
            if task_id in seen_ids:
                raise ValueError(f"Duplicate HiSTPrior task_id: {task_id}")
            seen_ids.add(task_id)

            configured_path = (
                entry.get("split_paths", {}).get(split)
                or entry.get(f"{split}_path")
                or entry.get("path")
            )
            if configured_path is None:
                split_path = _default_split_path(path, entry, local_id, split)
            else:
                split_path = Path(configured_path).expanduser()
                if not split_path.is_absolute():
                    split_path = path.parent / split_path
            split_path = split_path.resolve()
            if not split_path.is_file():
                raise FileNotFoundError(
                    f"HiSTPrior {split!r} split not found: {split_path}"
                )

            sequence_length = (
                entry.get("split_lengths", {}).get(split)
                or manifest_lengths.get(split)
                or entry.get("sequence_length")
            )
            if sequence_length is None:
                sequence_length = _infer_sequence_length(split_path)

            tasks.append(
                HiSTPriorTask(
                    task_id=task_id,
                    split_path=split_path,
                    sequence_length=int(sequence_length),
                    num_nodes=(
                        entry.get("num_observed_nodes")
                        or entry.get("num_nodes")
                        or entry.get("num_observed")
                    ),
                    num_variables=entry.get("num_variables"),
                    seed=entry.get("seed"),
                )
            )
    return tasks


class HiSTPriorDataset(Dataset):
    def __init__(
        self,
        manifest_paths: str | Path | list[str | Path],
        history_length: int,
        forecast_horizon: int,
        split: str,
        window_stride: int = 1,
        laplacian_pe_dim: int = 16,
        coordinate_graph_k: int = 8,
        task_cache_size: int = 2,
    ) -> None:
        if window_stride < 1:
            raise ValueError("window_stride must be positive")
        if task_cache_size < 1:
            raise ValueError("task_cache_size must be positive")
        self.tasks = load_histprior_tasks(manifest_paths, split)
        self.history_length = int(history_length)
        self.forecast_horizon = int(forecast_horizon)
        self.split = split
        self.window_stride = int(window_stride)
        self.laplacian_pe_dim = int(laplacian_pe_dim)
        self.coordinate_graph_k = int(coordinate_graph_k)
        self.task_cache_size = int(task_cache_size)
        self._task_cache: OrderedDict[int, dict] = OrderedDict()

        required_length = self.history_length + self.forecast_horizon
        self.task_window_counts = [
            (task.sequence_length - required_length) // self.window_stride + 1
            for task in self.tasks
        ]
        invalid = [
            task.task_id
            for task, count in zip(self.tasks, self.task_window_counts)
            if count <= 0
        ]
        if invalid:
            raise ValueError(
                "Tasks shorter than history_length + forecast_horizon: "
                + ", ".join(invalid)
            )
        self._cumulative_windows = np.cumsum(self.task_window_counts).tolist()

    def __len__(self) -> int:
        return sum(self.task_window_counts)

    def _resolve_index(self, index: int | tuple[int, int]) -> tuple[int, int]:
        if isinstance(index, tuple):
            task_index, window_index = map(int, index)
        else:
            flat_index = int(index)
            if flat_index < 0:
                flat_index += len(self)
            if flat_index < 0 or flat_index >= len(self):
                raise IndexError(flat_index)
            task_index = bisect.bisect_right(
                self._cumulative_windows, flat_index
            )
            previous = (
                0 if task_index == 0 else self._cumulative_windows[task_index - 1]
            )
            window_index = flat_index - previous
        if not 0 <= task_index < len(self.tasks):
            raise IndexError(task_index)
        if not 0 <= window_index < self.task_window_counts[task_index]:
            raise IndexError(window_index)
        return task_index, window_index

    def _load_task(self, task_index: int) -> dict:
        cached = self._task_cache.pop(task_index, None)
        if cached is not None:
            self._task_cache[task_index] = cached
            return cached

        task = self.tasks[task_index]
        if task.split_path.suffix == ".npz":
            with np.load(task.split_path, allow_pickle=False) as raw:
                # Official HiSTPrior output uses [N,C,T].
                values = np.asarray(raw["X"], dtype=np.float32).transpose(2, 0, 1)
                coordinates = np.asarray(
                    raw["node_coordinates"], dtype=np.float32
                )
        else:
            with task.split_path.open("rb") as file:
                raw = pickle.load(file)
            values = raw.get("X", raw.get("X_obs"))
            coordinates = raw.get("coordinates", raw.get("coords_obs"))
        if values is None or coordinates is None:
            raise KeyError(
                f"{task.split_path} must contain X (or X_obs) and "
                "node_coordinates/coordinates (or coords_obs)"
            )
        values = np.asarray(values, dtype=np.float32)
        coordinates = np.asarray(coordinates, dtype=np.float32)
        if values.ndim != 3:
            raise ValueError(f"X must be [T,N,C], got {values.shape}")
        if coordinates.shape != (values.shape[1], 2):
            raise ValueError(
                f"coordinates must be [{values.shape[1]},2], "
                f"got {coordinates.shape}"
            )
        if len(values) != task.sequence_length:
            raise ValueError(
                f"Manifest length {task.sequence_length} != X length {len(values)}"
            )

        loaded = {
            "values": values,
            "laplacian_pe": laplacian_pe_from_coordinates(
                coordinates,
                self.laplacian_pe_dim,
                self.coordinate_graph_k,
            ),
        }
        self._task_cache[task_index] = loaded
        while len(self._task_cache) > self.task_cache_size:
            self._task_cache.popitem(last=False)
        return loaded

    def __getitem__(self, index: int | tuple[int, int]) -> tuple[dict, torch.Tensor]:
        task_index, window_index = self._resolve_index(index)
        task = self.tasks[task_index]
        loaded = self._load_task(task_index)
        start = window_index * self.window_stride
        history_end = start + self.history_length
        future_end = history_end + self.forecast_horizon
        return (
            {
                "history": torch.from_numpy(
                    loaded["values"][start:history_end]
                ),
                "laplacian_pe": loaded["laplacian_pe"],
                "task_id": task.task_id,
            },
            torch.from_numpy(loaded["values"][history_end:future_end]),
        )


class TaskBatchSampler(Sampler[list[tuple[int, int]]]):
    """Keep every batch within one task while mixing tasks between batches."""

    MODES = {"global_batch_shuffle", "sequential_task", "round_robin"}

    def __init__(
        self,
        dataset: HiSTPriorDataset,
        batch_size: int,
        sampling_mode: str = "round_robin",
        shuffle_tasks: bool = True,
        shuffle_windows: bool = True,
        batches_per_task: int | None = None,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if sampling_mode not in self.MODES:
            raise ValueError(f"Unknown sampling_mode: {sampling_mode}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.sampling_mode = sampling_mode
        self.shuffle_tasks = bool(shuffle_tasks)
        self.shuffle_windows = bool(shuffle_windows)
        self.batches_per_task = batches_per_task
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[tuple[int, int]]]:
        rng = random.Random(self.seed + self.epoch)
        batches_by_task = []
        for task_index, window_count in enumerate(
            self.dataset.task_window_counts
        ):
            windows = list(range(window_count))
            if self.shuffle_windows:
                rng.shuffle(windows)
            batches = []
            for start in range(0, window_count, self.batch_size):
                chunk = windows[start : start + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                batches.append([(task_index, item) for item in chunk])
            if self.batches_per_task is not None:
                batches = batches[: self.batches_per_task]
            batches_by_task.append(batches)

        order = list(range(len(batches_by_task)))
        if self.shuffle_tasks:
            rng.shuffle(order)
        if self.sampling_mode == "sequential_task":
            return [batch for index in order for batch in batches_by_task[index]]
        if self.sampling_mode == "global_batch_shuffle":
            batches = [
                batch for index in order for batch in batches_by_task[index]
            ]
            rng.shuffle(batches)
            return batches

        result = []
        max_batches = max(map(len, batches_by_task), default=0)
        for batch_index in range(max_batches):
            for task_index in order:
                if batch_index < len(batches_by_task[task_index]):
                    result.append(batches_by_task[task_index][batch_index])
        return result

    def __iter__(self):
        return iter(self._build_batches())

    def __len__(self) -> int:
        if self.batches_per_task is None:
            return sum(
                (
                    count // self.batch_size
                    if self.drop_last
                    else math.ceil(count / self.batch_size)
                )
                for count in self.dataset.task_window_counts
            )
        return sum(
            min(
                self.batches_per_task,
                count // self.batch_size
                if self.drop_last
                else math.ceil(count / self.batch_size),
            )
            for count in self.dataset.task_window_counts
        )


def histprior_collate_fn(
    batch: list[tuple[dict, torch.Tensor]]
) -> tuple[dict, torch.Tensor]:
    inputs, targets = zip(*batch)
    task_ids = {item["task_id"] for item in inputs}
    if len(task_ids) != 1:
        raise ValueError("A HiSTPrior batch must contain exactly one task")
    return (
        {
            "history": torch.stack([item["history"] for item in inputs]),
            "laplacian_pe": inputs[0]["laplacian_pe"],
            "task_id": inputs[0]["task_id"],
        },
        torch.stack(targets),
    )
