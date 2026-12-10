from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from histprior import HiSTPrior  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one HiSTPrior task.")
    parser.add_argument("--output", type=Path, default=Path("data/histprior_task.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-nodes", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--min-variables", type=int, default=1)
    parser.add_argument("--max-variables", type=int, default=1)
    parser.add_argument(
        "--spatial-motifs",
        nargs="+",
        default=None,
        help="Use 'all' or one or more SpatialMotifBank motif names.",
    )
    parser.add_argument(
        "--generic-spatial-scm-probability",
        type=float,
        default=0.5,
        help=(
            "Probability of sampling the generic spatial SCM instead of an "
            "enabled spatial motif."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prior = HiSTPrior(
        num_nodes_range=(args.num_nodes, args.num_nodes),
        sequence_length=args.sequence_length,
        min_variable_num=args.min_variables,
        max_variable_num=args.max_variables,
        spatial_motifs=args.spatial_motifs,
        generic_spatial_scm_probability=args.generic_spatial_scm_probability,
        random_state=args.seed,
    )
    task = prior.sample_task(seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=task["X"],
        X_complete=task["X_complete"],
        observation_mask=task["observation_mask"],
        node_coordinates=task["node_coordinates"],
        complete_node_coordinates=task["complete_node_coordinates"],
        spatial_adjacency=task["spatial_adjacency"],
        complete_spatial_adjacency=task["complete_spatial_adjacency"],
        spatial_delay_matrix=task["spatial_delay_matrix"],
        spatial_weight_matrix=task["spatial_weight_matrix"],
        variable_adjacency=task["variable_adjacency"],
        variable_delay_matrix=task["variable_delay_matrix"],
        variable_weight_matrix=task["variable_weight_matrix"],
        metadata=np.asarray(json.dumps(task["metadata"], ensure_ascii=False)),
    )
    print(f"Saved {args.output}")
    print(f"X={task['X'].shape}, X_complete={task['X_complete'].shape}")


if __name__ == "__main__":
    main()
