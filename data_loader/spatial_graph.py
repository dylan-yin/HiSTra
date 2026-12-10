"""Unified Laplacian positional encoding for coordinates or adjacency."""

from __future__ import annotations

import numpy as np
import torch


def coordinate_knn_adjacency(
    coordinates: np.ndarray, num_neighbors: int = 8
) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"coordinates must be [N,2], got {coordinates.shape}")
    if not np.isfinite(coordinates).all():
        raise ValueError("coordinates contain non-finite values")
    if num_neighbors < 1:
        raise ValueError("num_neighbors must be positive")

    num_nodes = coordinates.shape[0]
    if num_nodes < 2:
        return np.zeros((num_nodes, num_nodes), dtype=np.float32)
    k = min(num_neighbors, num_nodes - 1)
    offsets = coordinates[:, None, :] - coordinates[None, :, :]
    squared_distance = np.sum(offsets * offsets, axis=-1)
    np.fill_diagonal(squared_distance, np.inf)
    neighbors = np.argpartition(squared_distance, kth=k - 1, axis=1)[:, :k]

    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    adjacency[np.arange(num_nodes)[:, None], neighbors] = 1.0
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def laplacian_positional_encoding(
    adjacency: np.ndarray | torch.Tensor, pe_dim: int
) -> torch.Tensor:
    adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"adjacency must be square [N,N], got {adjacency.shape}")
    if pe_dim < 1:
        raise ValueError("pe_dim must be positive")

    # Coordinate graphs are binary; provided weighted graphs retain their
    # weights while being converted to an undirected graph.
    adjacency = (adjacency + adjacency.T) * 0.5
    adjacency = adjacency.clamp_min(0)
    adjacency.fill_diagonal_(0)
    degree = adjacency.sum(dim=1)
    inv_sqrt_degree = torch.where(
        degree > 0, degree.rsqrt(), torch.zeros_like(degree)
    )
    normalized_laplacian = (
        torch.eye(adjacency.shape[0], dtype=adjacency.dtype)
        - inv_sqrt_degree[:, None]
        * adjacency
        * inv_sqrt_degree[None, :]
    )
    _, eigenvectors = torch.linalg.eigh(normalized_laplacian)
    retained = min(pe_dim, max(0, adjacency.shape[0] - 1))
    encoding = eigenvectors[:, 1 : retained + 1]
    if retained < pe_dim:
        encoding = F_pad_last(encoding, pe_dim - retained)
    return encoding.contiguous()


def F_pad_last(tensor: torch.Tensor, amount: int) -> torch.Tensor:
    return torch.cat(
        [tensor, tensor.new_zeros(tensor.shape[0], amount)], dim=-1
    )


def laplacian_pe_from_coordinates(
    coordinates: np.ndarray, pe_dim: int, num_neighbors: int = 8
) -> torch.Tensor:
    return laplacian_positional_encoding(
        coordinate_knn_adjacency(coordinates, num_neighbors), pe_dim
    )
