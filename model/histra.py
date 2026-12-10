"""HiSTra: a transferable spatio-temporal forecasting model.

Tensor convention:
    history:       [B, T, N, C]
    laplacian_pe:  [N, K] or [B, N, K]
    prediction:    [B, tau, N, C]
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class HiSTraConfig:
    history_length: int = 300
    forecast_horizon: int = 96
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.05
    laplacian_pe_dim: int = 16
    normalization_epsilon: float = 1e-5

    @classmethod
    def from_dict(cls, values: dict) -> "HiSTraConfig":
        return cls(**values)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FactorizedEncoderLayer(nn.Module):
    """Spatial attention followed by variable attention and an MLP."""

    def __init__(self, config: HiSTraConfig) -> None:
        super().__init__()
        self.spatial_attention = nn.MultiheadAttention(
            config.d_model,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.variable_attention = nn.MultiheadAttention(
            config.d_model,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.feed_forward = FeedForward(config.d_model, config.d_ff, config.dropout)
        self.spatial_norm = nn.LayerNorm(config.d_model)
        self.variable_norm = nn.LayerNorm(config.d_model)
        self.feed_forward_norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, num_variables, d_model = tokens.shape

        # For every variable, attend across the N spatial nodes.
        spatial_tokens = (
            tokens.permute(0, 2, 1, 3)
            .reshape(batch_size * num_variables, num_nodes, d_model)
        )
        spatial_update, _ = self.spatial_attention(
            spatial_tokens,
            spatial_tokens,
            spatial_tokens,
            need_weights=False,
        )
        spatial_tokens = self.spatial_norm(
            spatial_tokens + self.dropout(spatial_update)
        )
        tokens = (
            spatial_tokens.reshape(batch_size, num_variables, num_nodes, d_model)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        # For every node, attend across the C variables.
        variable_tokens = tokens.reshape(
            batch_size * num_nodes, num_variables, d_model
        )
        variable_update, _ = self.variable_attention(
            variable_tokens,
            variable_tokens,
            variable_tokens,
            need_weights=False,
        )
        variable_tokens = self.variable_norm(
            variable_tokens + self.dropout(variable_update)
        )
        tokens = variable_tokens.reshape(
            batch_size, num_nodes, num_variables, d_model
        )

        return self.feed_forward_norm(
            tokens + self.dropout(self.feed_forward(tokens))
        )


class HiSTra(nn.Module):
    """Encoder-only HiSTra model from the paper."""

    def __init__(self, config: HiSTraConfig | dict) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = HiSTraConfig.from_dict(config)
        self.config = config

        self.series_embedding = nn.Sequential(
            nn.Linear(config.history_length, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.d_model),
        )
        self.laplacian_projection = nn.Sequential(
            nn.Linear(config.laplacian_pe_dim, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.encoder = nn.ModuleList(
            [FactorizedEncoderLayer(config) for _ in range(config.num_layers)]
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.forecast_horizon),
        )

    def _normalize(
        self, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = history.mean(dim=1, keepdim=True).detach()
        centered = history - mean
        std = torch.sqrt(centered.var(dim=1, keepdim=True, unbiased=False))
        scale = torch.where(
            std >= self.config.normalization_epsilon,
            std,
            torch.ones_like(std),
        )
        return centered / scale, mean, scale

    def _spatial_embedding(
        self, laplacian_pe: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        if laplacian_pe.ndim == 2:
            laplacian_pe = laplacian_pe.unsqueeze(0)
        if laplacian_pe.ndim != 3:
            raise ValueError(
                "laplacian_pe must have shape [N,K] or [B,N,K], "
                f"got {tuple(laplacian_pe.shape)}"
            )
        if laplacian_pe.shape[-1] != self.config.laplacian_pe_dim:
            raise ValueError(
                "The Laplacian PE dimension does not match the model: "
                f"{laplacian_pe.shape[-1]} != {self.config.laplacian_pe_dim}"
            )
        if laplacian_pe.shape[0] not in (1, batch_size):
            raise ValueError(
                "The Laplacian PE batch dimension must be 1 or match history."
            )

        laplacian_pe = laplacian_pe.to(
            device=self.series_embedding[0].weight.device,
            dtype=self.series_embedding[0].weight.dtype,
        )
        if self.training:
            sign_shape = (laplacian_pe.shape[0], 1, laplacian_pe.shape[-1])
            signs = torch.empty(
                sign_shape,
                device=laplacian_pe.device,
                dtype=laplacian_pe.dtype,
            ).bernoulli_(0.5).mul_(2).sub_(1)
            laplacian_pe = laplacian_pe * signs
        return self.laplacian_projection(laplacian_pe)

    def forward(
        self,
        history: torch.Tensor | dict[str, torch.Tensor],
        laplacian_pe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(history, dict):
            batch = history
            history = batch["history"]
            laplacian_pe = batch["laplacian_pe"]
        if laplacian_pe is None:
            raise ValueError("HiSTra requires Laplacian positional encodings.")
        if history.ndim != 4:
            raise ValueError(
                f"history must have shape [B,T,N,C], got {tuple(history.shape)}"
            )

        batch_size, history_length, num_nodes, num_variables = history.shape
        if history_length != self.config.history_length:
            raise ValueError(
                f"Expected T={self.config.history_length}, got T={history_length}"
            )

        normalized, mean, scale = self._normalize(history)
        # Each node-variable history becomes one token: [B,N,C,T] -> [B,N,C,D].
        tokens = self.series_embedding(normalized.permute(0, 2, 3, 1))
        spatial = self._spatial_embedding(laplacian_pe, batch_size)
        if spatial.shape[1] != num_nodes:
            raise ValueError(
                f"Laplacian PE has N={spatial.shape[1]}, history has N={num_nodes}"
            )
        tokens = self.embedding_dropout(tokens + spatial.unsqueeze(2))

        for layer in self.encoder:
            tokens = layer(tokens)

        # [B,N,C,tau] -> [B,tau,N,C], followed by inverse normalization.
        prediction = self.prediction_head(tokens).permute(0, 3, 1, 2)
        return prediction * scale + mean


def forecasting_loss(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Mean squared forecasting error from the HiSTra objective."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: "
            f"{tuple(prediction.shape)} != {tuple(target.shape)}"
        )
    return F.mse_loss(prediction, target)
