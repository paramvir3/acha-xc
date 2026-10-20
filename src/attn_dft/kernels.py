"""Distance kernels and cutoff envelopes."""

from __future__ import annotations

import torch


def quintic_cutoff(distances: torch.Tensor, cutoff: float) -> torch.Tensor:
    r"""``1 - 10x^3 + 15x^4 - 6x^5`` with ``x = d/r_c``; zero beyond the cutoff.

    :math:`f'=-30x^2(1-x)^2` and :math:`f''=-60x(1-x)(1-2x)`, so the value and
    the first two derivatives vanish at the cutoff: the envelope is :math:`C^2`.
    """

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
