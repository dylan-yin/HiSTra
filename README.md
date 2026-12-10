# HiSTra

Core implementation of **HiSTra: Learning Transferable Spatio-Temporal
Forecasting from a Hierarchical Synthetic Prior**.

HiSTra is pretrained only on synthetic spatio-temporal tasks sampled from
**HiSTPrior**. It supports different numbers of spatial nodes and variables
across tasks by combining:

1. per-series temporal normalization;
2. one token per node-variable history;
3. unified Laplacian positional encoding;
4. spatial self-attention followed by variable self-attention; and
5. a shared multi-horizon prediction head.

The implementation follows the paper notation: `T`/`history_length`,
`tau`/`forecast_horizon`, `N`/`num_nodes`, `C`/`num_variables`,
`D`/`d_model`, `K`/`laplacian_pe_dim`, and `L`/`num_layers`.

This repository contains the HiSTPrior generator, HiSTra model, task loaders,
generic real-world data loader, training/evaluation loops, essential
configurations, and runtime utilities. It intentionally excludes baselines,
plots, experiment outputs, checkpoints, notebooks, and experiment/agent
harnesses.

## Project structure

```text
histra-main/
├── configs/
│   ├── default.toml
│   ├── pretrain_histprior.json
│   ├── finetune_example.json
│   └── evaluate_example.json
├── data_loader/
│   ├── histprior_dataset.py
│   ├── histprior_loader.py
│   ├── spatiotemporal_dataset.py
│   └── spatial_graph.py
├── evaluation/
├── histprior/
│   ├── prior.py
│   └── spatial_motifs.py
├── model/
│   └── histra.py
├── scripts/
│   ├── generate_histprior_task.py
│   └── generate_histprior_dataset.py
├── trainer/
├── utils/
├── train.py
└── evaluate.py
```

## Installation

Python 3.10 or newer and PyTorch 2.1 or newer are required.

```bash
python -m pip install -e .
```

## Data formats

### Generate HiSTPrior tasks

The default generation configuration follows the paper setup of 512 synthetic
tasks with heterogeneous node and variable counts:

```bash
python scripts/generate_histprior_dataset.py --config configs/default.toml
```

Useful overrides can be supplied without editing the configuration:

```bash
python scripts/generate_histprior_dataset.py \
  --config configs/default.toml \
  --output-dir data/histprior \
  --num-tasks 32 \
  --num-workers 4 \
  --seed 20260623
```

To generate a single task:

```bash
python scripts/generate_histprior_task.py \
  --output data/example.npz \
  --seed 42 \
  --num-nodes 16 \
  --sequence-length 128 \
  --spatial-motifs all \
  --generic-spatial-scm-probability 0.5
```

When spatial motifs are enabled, each task uses the generic spatial SCM with
probability 0.5 by default and otherwise samples one enabled motif. The
generator composes the sampled spatial structure, a variable DAG, temporal
processes (compositional Gaussian processes and structured periodic-transition
processes), spatial propagation, cross-variable propagation, a global temporal
factor, observation masking, and local perturbations. Generated data are
ignored by Git.

### HiSTPrior

The pretraining loader reads one or more JSON manifests:

```json
{
  "generator": "histprior.HiSTPrior",
  "split_ratios": [0.8, 0.2, 0.0],
  "prior": {"sequence_length": 1000},
  "tasks": [
    {
      "name": "task_0001",
      "num_observed_nodes": 128,
      "num_variables": 4
    }
  ]
}
```

Each task directory contains `train.npz`, `val.npz`, and `test.npz`. The core
fields used for HiSTra pretraining are:

- `X`: observed values with shape `[N,C,T]`;
- `node_coordinates`: observed node coordinates with shape `[N,2]`.

The loader converts `X` internally to HiSTra's `[T,N,C]` convention. The NPZ
also retains the complete system, observation mask, and sampled spatial and
cross-variable structures. Legacy pickle tasks containing
`X_obs`/`coords_obs` remain supported. Task-aware batching guarantees that one
batch contains windows from one task, while successive batches may have
different `N` and `C`.

### Real-world datasets

The generic real-world loader reads a pickle dictionary containing:

- `X` or `main_data`: `[T, N, C]`;
- either `adjacency`/`adjacency_matrix`: `[N, N]`, or
  `coordinates`: `[N, 2]`.

Coordinates are converted to a binary symmetric k-nearest-neighbor graph.
Provided adjacency matrices are symmetrized. In both cases the loader computes
the symmetric normalized graph Laplacian and retains the `K` lowest-frequency
non-trivial eigenvectors.

## Pretraining

Update `manifest_paths` in
[`configs/pretrain_histprior.json`](configs/pretrain_histprior.json), then run:

```bash
python train.py --config configs/pretrain_histprior.json
```

Resume a stopped run with optimizer and scheduler state:

```bash
python train.py \
  --config configs/pretrain_histprior.json \
  --resume checkpoints/histra_histprior/checkpoint_last.pt
```

## Zero-shot evaluation

Add dataset paths to `configs/evaluate_example.json`, then run:

```bash
python evaluate.py \
  --config configs/evaluate_example.json \
  --checkpoint checkpoints/histra_histprior/checkpoint_last.pt
```

The command prints dataset-level MAE and RMSE calculated over every batch,
forecast step, node, and variable.

## Few-shot adaptation

Set the target train/validation paths and `fraction` in
`configs/finetune_example.json`. Initialize only the pretrained model weights:

```bash
python train.py \
  --config configs/finetune_example.json \
  --init-checkpoint checkpoints/histra_histprior/checkpoint_last.pt
```

`--init-checkpoint` deliberately does not restore the pretraining optimizer,
scheduler, epoch, or validation state.
