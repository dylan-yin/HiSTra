from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from histprior import HiSTPrior  # noqa: E402


ARRAY_KEYS = (
    "X",
    "X_complete",
    "observation_mask",
    "node_coordinates",
    "complete_node_coordinates",
    "spatial_adjacency",
    "complete_spatial_adjacency",
    "spatial_delay_matrix",
    "spatial_weight_matrix",
    "variable_adjacency",
    "variable_delay_matrix",
    "variable_weight_matrix",
)
TIME_DEPENDENT_KEYS = {"X", "X_complete"}
RANGE_KEYS = {
    "num_nodes_range",
    "spatial_source_ratio_range",
    "root_variable_ratio_range",
    "mixing_coefficient_range",
    "edge_weight_range",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a HiSTPrior dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "default.toml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        config = tomllib.load(file)
    if "dataset" not in config or "prior" not in config:
        raise ValueError("Config must contain [dataset] and [prior] sections.")
    return config


def normalize_prior_config(config: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(config)
    for key in RANGE_KEYS:
        if key in normalized:
            normalized[key] = tuple(normalized[key])
    return normalized


def normalize_split_ratios(values: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    if len(values) != 3:
        raise ValueError("split_ratios must contain train, validation, and test ratios.")
    ratios = np.asarray(values, dtype=np.float64)
    if not np.isfinite(ratios).all() or np.any(ratios < 0.0):
        raise ValueError("split_ratios must be finite and non-negative.")
    if ratios[0] <= 0.0 or ratios.sum() <= 0.0:
        raise ValueError("The training split must have a positive ratio.")
    ratios /= ratios.sum()
    return tuple(float(value) for value in ratios)


def compute_split_bounds(
    sequence_length: int,
    split_ratios: tuple[float, ...],
) -> dict[str, tuple[int, int]]:
    train_stop = int(round(sequence_length * split_ratios[0]))
    val_stop = int(round(sequence_length * sum(split_ratios[:2])))
    train_stop = max(1, min(sequence_length, train_stop))
    val_stop = max(train_stop, min(sequence_length, val_stop))
    return {
        "train": (0, train_stop),
        "val": (train_stop, val_stop),
        "test": (val_stop, sequence_length),
    }


def build_split(task: dict[str, Any], split_name: str, start: int, stop: int) -> dict[str, Any]:
    split: dict[str, Any] = {}
    for key in ARRAY_KEYS:
        values = task[key]
        split[key] = (
            values[..., start:stop].copy()
            if key in TIME_DEPENDENT_KEYS
            else values.copy()
        )
    split["metadata"] = copy.deepcopy(task["metadata"])
    split["metadata"]["split"] = {
        "name": split_name,
        "start": start,
        "stop": stop,
        "length": stop - start,
        "full_sequence_length": int(task["X_complete"].shape[-1]),
    }
    return split


def save_task(path: Path, task: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp.npz")
    payload = {key: task[key] for key in ARRAY_KEYS}
    payload["metadata"] = np.asarray(json.dumps(task["metadata"], ensure_ascii=False))
    np.savez_compressed(temporary_path, **payload)
    os.replace(temporary_path, path)


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["tasks"].sort(key=lambda item: item["name"])
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    os.replace(temporary_path, path)


def generate_one_task(
    index: int,
    task_seed: int,
    prior_config: dict[str, Any],
    split_bounds: dict[str, tuple[int, int]],
    output_dir: str,
    overwrite: bool,
) -> dict[str, Any]:
    task_name = f"task_{index:04d}"
    final_dir = Path(output_dir) / task_name
    temporary_dir = Path(output_dir) / f".{task_name}.tmp"
    if final_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{final_dir} already exists; pass --overwrite.")
        shutil.rmtree(final_dir)
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)

    started = time.perf_counter()
    try:
        prior = HiSTPrior(**prior_config, random_state=task_seed)
        task = prior.sample_task(seed=task_seed)
        for split_name, (start, stop) in split_bounds.items():
            save_task(
                temporary_dir / f"{split_name}.npz",
                build_split(task, split_name, start, stop),
            )
        os.replace(temporary_dir, final_dir)
    except BaseException:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise

    metadata = task["metadata"]
    return {
        "name": task_name,
        "seed": task_seed,
        "num_nodes": int(metadata["num_nodes"]),
        "num_observed_nodes": int(metadata["num_observed_nodes"]),
        "num_variables": int(metadata["num_variables"]),
        "node_variable_count": int(metadata["node_variable_count"]),
        "num_spatial_edges": len(metadata["spatial_edges"]),
        "num_spatial_sources": len(metadata["spatial_sources"]),
        "num_root_variables": len(metadata["root_variables"]),
        "num_masked": len(metadata["masked_nodes"]),
        "sampling_interval": metadata["temporal_spec"]["sampling_interval_name"],
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_config = config["dataset"]
    prior_config = normalize_prior_config(config["prior"])

    num_tasks = args.num_tasks if args.num_tasks is not None else int(dataset_config["num_tasks"])
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(dataset_config["num_workers"])
    )
    seed = args.seed if args.seed is not None else int(dataset_config["seed"])
    if num_tasks < 1 or num_workers < 1:
        raise ValueError("num_tasks and num_workers must be positive.")

    configured_output = Path(dataset_config["output_dir"])
    output_dir = args.output_dir or configured_output
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    split_ratios = normalize_split_ratios(dataset_config["split_ratios"])
    split_bounds = compute_split_bounds(int(prior_config["sequence_length"]), split_ratios)
    master_rng = np.random.default_rng(seed)
    task_seeds = master_rng.integers(
        0,
        np.iinfo(np.int32).max,
        size=num_tasks,
        dtype=np.int64,
    )
    manifest = {
        "generator": "histprior.HiSTPrior",
        "seed": seed,
        "num_tasks": num_tasks,
        "split_ratios": split_ratios,
        "prior": prior_config,
        "tasks": [],
    }
    manifest_path = output_dir / "manifest.json"

    jobs = [
        (index, int(task_seed))
        for index, task_seed in enumerate(task_seeds, start=1)
    ]
    worker_count = min(num_workers, num_tasks)
    if worker_count == 1:
        for index, task_seed in jobs:
            result = generate_one_task(
                index,
                task_seed,
                prior_config,
                split_bounds,
                str(output_dir),
                args.overwrite,
            )
            manifest["tasks"].append(result)
            write_manifest(manifest_path, manifest)
            print(f"Completed {result['name']}")
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    generate_one_task,
                    index,
                    task_seed,
                    prior_config,
                    split_bounds,
                    str(output_dir),
                    args.overwrite,
                ): index
                for index, task_seed in jobs
            }
            for future in as_completed(futures):
                result = future.result()
                manifest["tasks"].append(result)
                write_manifest(manifest_path, manifest)
                print(f"Completed {result['name']}")

    print(f"Saved dataset to {output_dir}")


if __name__ == "__main__":
    main()
