"""Normalized attention residuals for exchange-correlation hole corrections."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from .attention import ResidualMLP
from .constants import DEFAULT_EPS
from .kernels import pairwise_distances


@dataclass(frozen=True)
class HoleResidualResult:
    """Outputs of the normalized residual XC-hole module."""

    energy: torch.Tensor
    delta_hole: torch.Tensor
    positive_distribution: torch.Tensor
    negative_distribution: torch.Tensor
    amplitude: torch.Tensor
    coulomb_kernel: torch.Tensor


def weighted_normalize_rows(
    positive_scores: torch.Tensor,
    quadrature_weights: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Normalize positive row scores so ``sum_j w_j A_ij = 1``."""

    if torch.any(~torch.isfinite(quadrature_weights)):
        raise ValueError("quadrature_weights must be finite")
    if torch.any(quadrature_weights < 0.0):
        raise ValueError("quadrature_weights must be non-negative")
    if mask is not None:
        positive_scores = positive_scores * mask.to(positive_scores.dtype)
    weighted_norm = torch.sum(
        positive_scores * quadrature_weights.unsqueeze(0),
        dim=-1,
        keepdim=True,
    )
    if torch.any(weighted_norm <= eps):
        raise ValueError(
            "Each residual-hole attention row must contain positive quadrature "
            "weight. Increase the cutoff or remove zero-weight grid rows."
        )
    return positive_scores / weighted_norm


class NormalizedResidualHoleAttention(nn.Module):
    """Attention XC-hole residual with an exact discrete zero-charge sum rule.

    The module constructs

    ``Delta h_ij = g_i (A^+_ij - A^-_ij)``

    with weighted row normalizations

    ``sum_j w_j A^+_ij = sum_j w_j A^-_ij = 1``.

    Therefore ``sum_j w_j Delta h_ij = 0`` up to floating point precision.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        distance_gamma: float = 0.02,
        cutoff: float | None = None,
        coulomb_softening: float = 0.25,
        amplitude_scale: float = 0.05,
        eps: float = DEFAULT_EPS,
    ) -> None:
        super().__init__()
        if cutoff is not None and cutoff < 0.0:
            raise ValueError("cutoff must be non-negative or None")
        if distance_gamma < 0.0:
            raise ValueError("distance_gamma must be non-negative")
        if coulomb_softening <= 0.0:
            raise ValueError("coulomb_softening must be positive")
        if amplitude_scale < 0.0:
            raise ValueError("amplitude_scale must be non-negative")
        self.hidden_dim = hidden_dim
        self.distance_gamma = distance_gamma
        self.cutoff = cutoff
        self.coulomb_softening = coulomb_softening
        self.amplitude_scale = amplitude_scale
        self.eps = eps
        self.encoder = ResidualMLP(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            activation="silu",
        )
        self.q_plus = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_plus = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q_minus = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_minus = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.amplitude = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        final = self.amplitude[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def _weighted_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        distances: torch.Tensor,
        quadrature_weights: torch.Tensor,
    ) -> torch.Tensor:
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        if self.distance_gamma != 0.0:
            logits = logits - self.distance_gamma * distances.pow(3)
        mask = None
        if self.cutoff is not None:
            mask = distances <= self.cutoff
            logits = logits.masked_fill(~mask, -torch.finfo(logits.dtype).max)
        probabilities = torch.softmax(logits, dim=-1)
        return weighted_normalize_rows(
            probabilities,
            quadrature_weights=quadrature_weights,
            mask=mask,
            eps=self.eps,
        )

    def forward(
        self,
        features: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
        return_distributions: bool = True,
    ) -> HoleResidualResult:
        h = self.encoder(features)
        distances = pairwise_distances(grid_positions)
        a_plus = self._weighted_attention(
            q=self.q_plus(h),
            k=self.k_plus(h),
            distances=distances,
            quadrature_weights=quadrature_weights,
        )
        a_minus = self._weighted_attention(
            q=self.q_minus(h),
            k=self.k_minus(h),
            distances=distances,
            quadrature_weights=quadrature_weights,
        )
        amplitude = self.amplitude_scale * torch.tanh(self.amplitude(h).squeeze(-1))
        delta_hole = amplitude.unsqueeze(-1) * (a_plus - a_minus)
        softening = torch.as_tensor(
            self.coulomb_softening,
            dtype=distances.dtype,
            device=distances.device,
        )
        coulomb_kernel = torch.rsqrt(distances.pow(2) + softening.pow(2))
        inner = torch.sum(
            quadrature_weights.unsqueeze(0) * delta_hole * coulomb_kernel,
            dim=-1,
        )
        energy = 0.5 * torch.sum(quadrature_weights * rho * inner)
        if not return_distributions:
            empty = torch.empty(0, dtype=features.dtype, device=features.device)
            a_plus = empty
            a_minus = empty
        return HoleResidualResult(
            energy=energy,
            delta_hole=delta_hole,
            positive_distribution=a_plus,
            negative_distribution=a_minus,
            amplitude=amplitude,
            coulomb_kernel=coulomb_kernel,
        )
