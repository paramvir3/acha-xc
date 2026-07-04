"""Distance kernels and cutoff envelopes."""

from __future__ import annotations

import torch


def pairwise_distances(x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    """Return Euclidean pairwise distances."""

    if y is None:
        y = x
    delta = x.unsqueeze(-2) - y.unsqueeze(-3)
    return torch.linalg.norm(delta, dim=-1)


def exp_cubic_distance_kernel(distances: torch.Tensor, gamma: float = 0.5) -> torch.Tensor:
    """2025 distance kernel ``exp(-gamma * d^3)``."""

    return torch.exp(-gamma * distances.pow(3))


def quintic_cutoff(distances: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Smooth envelope with value and first derivative vanishing at cutoff."""

    x = torch.clamp(distances / cutoff, min=0.0, max=1.0)
    envelope = 1.0 - 10.0 * x.pow(3) + 15.0 * x.pow(4) - 6.0 * x.pow(5)
    return torch.where(distances <= cutoff, envelope, torch.zeros_like(envelope))


def normalized_edge_envelope(
    grid_index: torch.Tensor,
    distances: torch.Tensor,
    n_grid: int,
    cutoff: float,
    floor: float = 0.1,
) -> torch.Tensor:
    """Eq. 11 style per-grid normalization of a distance envelope."""

    nu = quintic_cutoff(distances, cutoff)
    denom = torch.zeros(n_grid, dtype=nu.dtype, device=nu.device)
    denom.scatter_add_(0, grid_index, nu)
    return nu / (denom.index_select(0, grid_index) + floor)
