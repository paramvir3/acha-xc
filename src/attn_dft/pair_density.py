"""Spin-resolved pair-density transport for ACHA-XC v2."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from .attention import ResidualMLP
from .constants import DEFAULT_EPS, PI
from .kernels import pairwise_distances
from .low_rank import coupling_constant_cusp_prior, gauss_legendre_coupling_constants


@dataclass(frozen=True)
class SpinPairDensityResult:
    """Constrained spin-resolved coupling-constant-averaged pair object.

    ``pair_mass[s, i, t, j]`` is the quadrature-weighted ordered pair density

    ``w_i w_j Pbar^{s t}(r_i, r_j)``.
    """

    pair_mass: torch.Tensor
    baseline_pair_mass: torch.Tensor
    pair_density: torch.Tensor
    xc_hole: torch.Tensor
    pair_xc_energy: torch.Tensor
    baseline_pair_xc_energy: torch.Tensor
    residual_pair_xc_energy: torch.Tensor
    sr_pair_xc_energy: torch.Tensor
    lr_pair_xc_energy: torch.Tensor
    grid_xc_energy_density: torch.Tensor
    baseline_grid_xc_energy_density: torch.Tensor
    coulomb_kernel: torch.Tensor
    sr_kernel: torch.Tensor
    lr_kernel: torch.Tensor
    electron_counts: torch.Tensor
    hole_charge_targets: torch.Tensor
    nonuniform_gate: torch.Tensor
    uniform_limit_weight: torch.Tensor
    one_electron_weight: torch.Tensor
    lambda_eff: torch.Tensor
    pair_residual_scale: torch.Tensor
    cusp_residual_scale: torch.Tensor


@dataclass(frozen=True)
class SparseSpinPairEnergyResult:
    """Scalar pair-energy result from sparse-memory spin-pair transport.

    This result intentionally does not expose ``pair_mass`` or ``xc_hole``:
    the point of this backend is to avoid materializing dense ``[2,N,2,N]``
    tensors on molecular grids.  The same discrete spin-block marginals are
    enforced on the screened edge support, and the independent Hartree
    subtraction is evaluated in coordinate chunks.
    """

    pair_xc_energy: torch.Tensor
    baseline_pair_xc_energy: torch.Tensor
    residual_pair_xc_energy: torch.Tensor
    sr_pair_xc_energy: torch.Tensor
    lr_pair_xc_energy: torch.Tensor
    electron_counts: torch.Tensor
    hole_charge_targets: torch.Tensor
    nonuniform_gate: torch.Tensor
    uniform_limit_weight: torch.Tensor
    one_electron_weight: torch.Tensor
    lambda_eff: torch.Tensor
    pair_residual_scale: torch.Tensor
    cusp_residual_scale: torch.Tensor
    n_grid: int
    n_same_spin_edges: int
    n_opposite_spin_edges: int


def spin_channel_masses(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    quadrature_weights: torch.Tensor,
) -> torch.Tensor:
    """Return spin-channel electron masses ``m_{sigma i}=w_i n_{sigma i}``."""

    return torch.stack([rho_up * quadrature_weights, rho_down * quadrature_weights], dim=0)


def ueg_same_spin_exchange_factor(
    rho_sigma: torch.Tensor,
    distances: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Exact same-spin uniform-gas exchange pair factor.

    For a spin component of a uniform electron gas,

    ``g_x^{sigma sigma}(u) = 1 - [3 j_1(k_F u)/(k_F u)]^2``,

    with ``k_F=(6 pi^2 n_sigma)^(1/3)``.  A symmetric local-density average of
    ``k_F`` is used away from the strict uniform limit. The diagonal is set
    exactly to zero, enforcing the Pauli on-top condition.
    """

    rho_clamped = torch.clamp(rho_sigma, min=eps)
    kf = (6.0 * PI**2 * rho_clamped).pow(1.0 / 3.0)
    kf_pair = 0.5 * (kf.unsqueeze(1) + kf.unsqueeze(0))
    x = kf_pair * distances
    x2 = x.pow(2)
    small = x.abs() < 1.0e-3
    f_small = 1.0 - x2 / 10.0 + x2.pow(2) / 280.0
    f_regular = 3.0 * (torch.sin(x) - x * torch.cos(x)) / torch.clamp(x.pow(3), min=eps)
    fermi_amplitude = torch.where(small, f_small, f_regular)
    exchange_factor = torch.clamp(1.0 - fermi_amplitude.pow(2), min=0.0, max=1.0)
    diagonal = torch.eye(distances.shape[0], dtype=torch.bool, device=distances.device)
    return exchange_factor.masked_fill(diagonal, 0.0)


def ueg_opposite_spin_cusp_prior_factor(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    distances: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Analytic no-QMC opposite-spin UEG cusp prior.

    This is a deliberately modest physics prior, not a fitted QMC
    pair-distribution parameterization. It supplies a positive opposite-spin
    short-range depletion factor with the electron-electron cusp slope
    ``dg/du|_0 = g(0)`` before marginal normalization:

    ``g_ud(u)=1-(1-g0) exp(-u/lc)``, with ``lc=(1-g0)/g0``.

    The on-top value ``g0=1/(1+r_s)`` has the correct qualitative limits:
    weak depletion for high density and stronger depletion for low density.
    """

    rho_total = torch.clamp(rho_up + rho_down, min=eps)
    rs = (3.0 / (4.0 * PI * rho_total)).pow(1.0 / 3.0)
    rs_pair = 0.5 * (rs.unsqueeze(1) + rs.unsqueeze(0))
    g0 = torch.reciprocal(1.0 + rs_pair)
    cusp_length = torch.clamp((1.0 - g0) / torch.clamp(g0, min=eps), min=eps)
    factor = 1.0 - (1.0 - g0) * torch.exp(-distances / cusp_length)
    return torch.clamp(factor, min=eps)


def ueg_opposite_spin_coupling_average_prior_factor(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    distances: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Correct no-QMC prior for a coupling-constant-averaged pair factor.

    The legacy ``ueg_opposite_spin_cusp_prior_factor`` is a full-interaction
    (lambda=1) shape.  V2 models an averaged pair density, so it must instead
    use the quadrature average of factors satisfying
    ``g'_lambda(0)=lambda*g_lambda(0)`` at each coupling strength.
    """

    nodes, weights = gauss_legendre_coupling_constants(
        3,
        dtype=distances.dtype,
        device=distances.device,
    )
    average, _on_top, _slope = coupling_constant_cusp_prior(
        rho_up=rho_up,
        rho_down=rho_down,
        distances=distances,
        lambda_nodes=nodes,
        lambda_weights=weights,
        eps=eps,
    )
    return torch.clamp(average, min=eps)


def _ueg_same_spin_exchange_factor_edges(
    rho_sigma: torch.Tensor,
    row_index: torch.Tensor,
    col_index: torch.Tensor,
    edge_distances: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rho_clamped = torch.clamp(rho_sigma, min=eps)
    kf = (6.0 * PI**2 * rho_clamped).pow(1.0 / 3.0)
    kf_pair = 0.5 * (kf[row_index] + kf[col_index])
    x = kf_pair * edge_distances
    x2 = x.pow(2)
    small = x.abs() < 1.0e-3
    f_small = 1.0 - x2 / 10.0 + x2.pow(2) / 280.0
    f_regular = 3.0 * (torch.sin(x) - x * torch.cos(x)) / torch.clamp(x.pow(3), min=eps)
    fermi_amplitude = torch.where(small, f_small, f_regular)
    exchange_factor = torch.clamp(1.0 - fermi_amplitude.pow(2), min=0.0, max=1.0)
    return exchange_factor.masked_fill(row_index == col_index, 0.0)


def _ueg_opposite_spin_cusp_prior_factor_edges(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    row_index: torch.Tensor,
    col_index: torch.Tensor,
    edge_distances: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rho_total = torch.clamp(rho_up + rho_down, min=eps)
    rs = (3.0 / (4.0 * PI * rho_total)).pow(1.0 / 3.0)
    rs_pair = 0.5 * (rs[row_index] + rs[col_index])
    g0 = torch.reciprocal(1.0 + rs_pair)
    cusp_length = torch.clamp((1.0 - g0) / torch.clamp(g0, min=eps), min=eps)
    factor = 1.0 - (1.0 - g0) * torch.exp(-edge_distances / cusp_length)
    return torch.clamp(factor, min=eps)


def _ueg_opposite_spin_coupling_average_prior_factor_edges(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    row_index: torch.Tensor,
    col_index: torch.Tensor,
    edge_distances: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rho_total = torch.clamp(rho_up + rho_down, min=eps)
    rs = (3.0 / (4.0 * PI * rho_total)).pow(1.0 / 3.0)
    rs_pair = 0.5 * (rs[row_index] + rs[col_index])
    g_star = torch.reciprocal(1.0 + rs_pair)
    nodes, weights = gauss_legendre_coupling_constants(
        3,
        dtype=edge_distances.dtype,
        device=edge_distances.device,
    )
    lam = nodes.unsqueeze(-1)
    g0 = 1.0 - lam * (1.0 - g_star.unsqueeze(0))
    beta = lam * g0 / torch.clamp(1.0 - g0, min=eps)
    values = 1.0 - (1.0 - g0) * torch.exp(-beta * edge_distances.unsqueeze(0))
    return torch.clamp(torch.sum(weights.unsqueeze(-1) * values, dim=0), min=eps)


def nonuniformity_gate(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    scale: float = 4.0,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a gate that is exactly zero for the uniform-gas meta-GGA point.

    The gate uses the reduced gradient ``s`` and the iso-orbital indicator
    ``alpha=(tau-tau_W)/tau_unif``. For a uniform electron gas,
    ``s=0`` and ``alpha=1``, hence ``gate=0`` and neural pair reweighting is
    removed architecturally.
    """

    rho = torch.clamp(rho_up + rho_down, min=eps)
    grad_total = grad_rho_up + grad_rho_down
    grad_norm = torch.linalg.norm(grad_total, dim=-1)
    kf = torch.clamp((3.0 * PI**2 * rho).pow(1.0 / 3.0), min=eps)
    reduced_gradient = grad_norm / (2.0 * kf * rho + eps)
    tau_total = torch.clamp(tau_up + tau_down, min=eps)
    tau_w = grad_norm.pow(2) / (8.0 * rho + eps)
    tau_unif = (3.0 / 10.0) * (6.0 * PI**2) ** (2.0 / 3.0) * (
        torch.clamp(rho_up, min=eps).pow(5.0 / 3.0)
        + torch.clamp(rho_down, min=eps).pow(5.0 / 3.0)
    )
    alpha = torch.clamp((tau_total - tau_w) / (tau_unif + eps), min=0.0)
    measure = reduced_gradient.pow(2) + (alpha - 1.0).pow(2)
    gate = 1.0 - torch.exp(-scale * measure)
    return torch.clamp(gate, min=0.0, max=1.0), measure


def block_marginal_error(pair_mass: torch.Tensor, spin_masses: torch.Tensor) -> torch.Tensor:
    """Maximum absolute spin-block marginal error for a pair-mass tensor."""

    counts = spin_masses.sum(dim=-1)
    errors = []
    for source_spin in range(2):
        for target_spin in range(2):
            factor = counts[target_spin]
            if source_spin == target_spin:
                factor = factor - 1.0
            row_target = spin_masses[source_spin] * torch.clamp(factor, min=0.0)
            block = pair_mass[source_spin, :, target_spin, :]
            errors.append((block.sum(dim=-1) - row_target).abs().max())
    return torch.stack(errors).max()


def hole_charge_targets_from_spin_masses(spin_masses: torch.Tensor) -> torch.Tensor:
    """Return the spin-resolved hole charges implied by implemented marginals.

    For ordinary integer-spin systems with ``N_sigma >= 1`` in an occupied same
    spin channel, this is the exact ``-delta_{sigma sigma'}`` target. For
    fractional spin populations below one electron, the implemented finite-grid
    ordered-pair construction has no negative pair counts; the same-spin target
    is therefore ``-N_sigma`` rather than ``-1``. This helper makes that
    restriction explicit.
    """

    counts = spin_masses.sum(dim=-1)
    targets = torch.zeros(2, 2, dtype=spin_masses.dtype, device=spin_masses.device)
    for source_spin in range(2):
        for target_spin in range(2):
            pair_count = counts[target_spin]
            if source_spin == target_spin:
                pair_count = torch.clamp(pair_count - 1.0, min=0.0)
            targets[source_spin, target_spin] = pair_count - counts[target_spin]
    return targets


def hole_charge(
    xc_hole: torch.Tensor,
    quadrature_weights: torch.Tensor,
) -> torch.Tensor:
    """Return spin-resolved integrated hole charges.

    Output shape is ``[2, N, 2]`` with entries
    ``sum_j w_j h_xc^{sigma sigma'}(r_i,r_j)``.
    """

    return torch.sum(xc_hole * quadrature_weights.view(1, 1, 1, -1), dim=-1)


def total_hole_charge(
    xc_hole: torch.Tensor,
    quadrature_weights: torch.Tensor,
) -> torch.Tensor:
    """Return ``sum_{sigma' j} w_j h_xc^{sigma sigma'}(r_i,r_j)``."""

    return hole_charge(xc_hole, quadrature_weights).sum(dim=-1)


def _validate_inputs(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    quadrature_weights: torch.Tensor,
) -> None:
    if rho_up.ndim != 1 or rho_down.ndim != 1 or quadrature_weights.ndim != 1:
        raise ValueError("rho_up, rho_down, and quadrature_weights must be one-dimensional")
    if rho_up.shape != rho_down.shape or rho_up.shape != quadrature_weights.shape:
        raise ValueError("spin densities and quadrature weights must have the same shape")
    if torch.any(~torch.isfinite(quadrature_weights)):
        raise ValueError("quadrature_weights must be finite")
    if torch.any(quadrature_weights <= 0.0):
        raise ValueError("v2 pair-density transport requires strictly positive quadrature weights")
    if torch.any(rho_up < 0.0) or torch.any(rho_down < 0.0):
        raise ValueError("spin densities must be non-negative")


def _support_mask(
    distances: torch.Tensor,
    cutoff: float | None,
    max_neighbors: int | None,
    include_diagonal: bool,
) -> torch.Tensor:
    mask = torch.ones_like(distances, dtype=torch.bool)
    if cutoff is not None:
        mask = mask & (distances <= cutoff)
    if max_neighbors is not None and max_neighbors < distances.shape[0]:
        k = max_neighbors
        if include_diagonal:
            k = max(k, 1)
        else:
            k = max(k, 2)
        nearest = torch.topk(distances, k=min(k, distances.shape[0]), largest=False, dim=-1).indices
        topk_mask = torch.zeros_like(mask)
        topk_mask.scatter_(1, nearest, True)
        mask = mask & topk_mask
    if not include_diagonal:
        diagonal = torch.eye(distances.shape[0], dtype=torch.bool, device=distances.device)
        mask = mask & ~diagonal
    return mask


def _chunked_support_edges(
    grid_positions: torch.Tensor,
    cutoff: float | None,
    max_neighbors: int | None,
    include_diagonal: bool,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a screened directed edge list without forming the full mask."""

    if cutoff is None and max_neighbors is None:
        raise ValueError("sparse pair transport requires pair_cutoff or max_pair_neighbors")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if grid_positions.ndim != 2 or grid_positions.shape[-1] != 3:
        raise ValueError("grid_positions must have shape [n_grid, 3]")

    n_grid = grid_positions.shape[0]
    row_chunks = []
    col_chunks = []
    distance_chunks = []
    all_columns = torch.arange(n_grid, device=grid_positions.device)
    for start in range(0, n_grid, chunk_size):
        stop = min(start + chunk_size, n_grid)
        distances = torch.cdist(grid_positions[start:stop], grid_positions)
        mask = torch.ones_like(distances, dtype=torch.bool)
        if cutoff is not None:
            mask = mask & (distances <= cutoff)
        if max_neighbors is not None and max_neighbors < n_grid:
            k = max_neighbors
            if include_diagonal:
                k = max(k, 1)
            else:
                k = max(k, 2)
            nearest = torch.topk(distances, k=min(k, n_grid), largest=False, dim=-1).indices
            topk_mask = torch.zeros_like(mask)
            topk_mask.scatter_(1, nearest, True)
            mask = mask & topk_mask
        if not include_diagonal:
            local_rows = torch.arange(stop - start, device=grid_positions.device)
            mask[local_rows, start + local_rows] = False
        local_row, local_col = mask.nonzero(as_tuple=True)
        if local_row.numel() > 0:
            row_chunks.append(local_row + start)
            col_chunks.append(all_columns[local_col])
            distance_chunks.append(distances[local_row, local_col])

    if not row_chunks:
        empty_index = torch.empty(0, dtype=torch.long, device=grid_positions.device)
        empty_distance = torch.empty(0, dtype=grid_positions.dtype, device=grid_positions.device)
        return empty_index, empty_index, empty_distance
    return (
        torch.cat(row_chunks),
        torch.cat(col_chunks),
        torch.cat(distance_chunks),
    )


def _edge_scatter_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    output = torch.zeros(size, dtype=values.dtype, device=values.device)
    return output.scatter_add(0, index, values)


def _edge_rectangular_sinkhorn(
    row_index: torch.Tensor,
    col_index: torch.Tensor,
    scores: torch.Tensor,
    row_target: torch.Tensor,
    col_target: torch.Tensor,
    iterations: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse diagonal scaling for non-negative edge scores."""

    if torch.any(row_target < -eps) or torch.any(col_target < -eps):
        raise ValueError("pair-density marginals must be non-negative")
    total = row_target.sum()
    if total <= eps:
        empty = torch.empty(0, dtype=torch.long, device=row_target.device)
        empty_values = torch.empty(0, dtype=row_target.dtype, device=row_target.device)
        return empty, empty, empty_values, empty
    if torch.abs(total - col_target.sum()) > 1.0e-5 * torch.clamp(total.abs(), min=1.0):
        raise ValueError("row and column pair-density marginals have different total mass")

    active = (
        (row_target[row_index] > eps)
        & (col_target[col_index] > eps)
        & torch.isfinite(scores)
        & (scores > 0.0)
    )
    edge_position = active.nonzero(as_tuple=True)[0]
    row = row_index[active]
    col = col_index[active]
    kernel = scores[active]
    if row.numel() == 0:
        raise ValueError("sparse pair-density support has no active edges")

    active_rows = row_target > eps
    active_cols = col_target > eps
    row_kernel_sum = _edge_scatter_sum(kernel, row, row_target.shape[0])
    col_kernel_sum = _edge_scatter_sum(kernel, col, col_target.shape[0])
    if torch.any(row_kernel_sum[active_rows] <= 0.0) or torch.any(col_kernel_sum[active_cols] <= 0.0):
        raise ValueError("sparse pair-density support has an empty active row or column")

    left = torch.zeros_like(row_target)
    right = torch.ones_like(col_target)
    for _ in range(iterations):
        row_denom = _edge_scatter_sum(kernel * right[col], row, row_target.shape[0])
        left = torch.zeros_like(row_target)
        left[active_rows] = row_target[active_rows] / torch.clamp(
            row_denom[active_rows],
            min=eps,
        )
        col_denom = _edge_scatter_sum(kernel * left[row], col, col_target.shape[0])
        right = torch.zeros_like(col_target)
        right[active_cols] = col_target[active_cols] / torch.clamp(
            col_denom[active_cols],
            min=eps,
        )
    values = left[row] * kernel * right[col]
    row_value = _edge_scatter_sum(values, row, row_target.shape[0])
    col_value = _edge_scatter_sum(values, col, col_target.shape[0])
    scale = torch.clamp(torch.maximum(row_target.abs().max(), col_target.abs().max()), min=1.0)
    marginal_error = torch.maximum(
        (row_value - row_target).abs().max(),
        (col_value - col_target).abs().max(),
    )
    if marginal_error > 2.0e-5 * scale:
        raise RuntimeError(
            "sparse pair-density Sinkhorn transport did not satisfy its marginals; "
            "the screened support is infeasible or more iterations are required"
        )
    return row, col, values, edge_position


def _rectangular_sinkhorn(
    scores: torch.Tensor,
    row_target: torch.Tensor,
    col_target: torch.Tensor,
    iterations: int,
    eps: float,
) -> torch.Tensor:
    if torch.any(row_target < -eps) or torch.any(col_target < -eps):
        raise ValueError("pair-density marginals must be non-negative")
    total = row_target.sum()
    if total <= eps:
        return torch.zeros_like(scores)
    if torch.abs(total - col_target.sum()) > 1.0e-5 * torch.clamp(total.abs(), min=1.0):
        raise ValueError("row and column pair-density marginals have different total mass")

    row_active = row_target > eps
    col_active = col_target > eps
    if not bool(row_active.any()) or not bool(col_active.any()):
        return torch.zeros_like(scores)
    kernel = torch.clamp(scores[row_active][:, col_active], min=0.0)
    if torch.any(kernel.sum(dim=-1) <= eps) or torch.any(kernel.sum(dim=0) <= eps):
        raise ValueError("pair-density support has an empty active row or column")
    row = row_target[row_active]
    col = col_target[col_active]
    right = torch.ones_like(col)
    for _ in range(iterations):
        left = row / torch.clamp(kernel @ right, min=eps)
        right = col / torch.clamp(kernel.transpose(0, 1) @ left, min=eps)
    block = left.unsqueeze(-1) * kernel * right.unsqueeze(0)
    output = torch.zeros_like(scores)
    output[row_active.nonzero(as_tuple=True)[0].unsqueeze(1), col_active.nonzero(as_tuple=True)[0]] = block
    row_error = (output.sum(dim=-1) - row_target).abs().max()
    col_error = (output.sum(dim=0) - col_target).abs().max()
    scale = torch.clamp(torch.maximum(row_target.abs().max(), col_target.abs().max()), min=1.0)
    if torch.maximum(row_error, col_error) > 2.0e-5 * scale:
        raise RuntimeError(
            "pair-density Sinkhorn transport did not satisfy its marginals; "
            "the screened support is infeasible or more iterations are required"
        )
    return output


def _symmetric_sinkhorn(
    scores: torch.Tensor,
    target: torch.Tensor,
    iterations: int,
    eps: float,
) -> torch.Tensor:
    output = _rectangular_sinkhorn(
        scores=scores,
        row_target=target,
        col_target=target,
        iterations=iterations,
        eps=eps,
    )
    return 0.5 * (output + output.transpose(0, 1))


def _pair_energy_density(
    pair_mass: torch.Tensor,
    independent_mass: torch.Tensor,
    kernel: torch.Tensor,
    quadrature_weights: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    weighted_difference = pair_mass - independent_mass
    source_contribution = 0.5 * torch.sum(
        weighted_difference * kernel.view(1, kernel.shape[0], 1, kernel.shape[1]),
        dim=(2, 3),
    )
    grid_density = source_contribution.sum(dim=0) / torch.clamp(quadrature_weights, min=eps)
    total = torch.sum(grid_density * quadrature_weights)
    return total, grid_density


def _chunked_independent_energy(
    total_masses: torch.Tensor,
    grid_positions: torch.Tensor,
    coulomb_softening: float,
    range_separation_omega: float,
    kernel_kind: str,
    chunk_size: int,
) -> torch.Tensor:
    """Compute ``1/2 sum_ij m_i m_j K(r_ij)`` without storing ``K``."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    energy = torch.zeros((), dtype=total_masses.dtype, device=total_masses.device)
    for start in range(0, total_masses.shape[0], chunk_size):
        stop = min(start + chunk_size, total_masses.shape[0])
        distances = torch.cdist(grid_positions[start:stop], grid_positions)
        soft_distance = torch.sqrt(distances.pow(2) + coulomb_softening**2)
        kernel = torch.reciprocal(soft_distance)
        if kernel_kind == "sr":
            kernel = torch.erfc(range_separation_omega * distances) * kernel
        elif kernel_kind == "lr":
            kernel = torch.erf(range_separation_omega * distances) * kernel
        elif kernel_kind != "coulomb":
            raise ValueError("kernel_kind must be 'coulomb', 'sr', or 'lr'")
        energy = energy + torch.sum(total_masses[start:stop].unsqueeze(1) * total_masses * kernel)
    return 0.5 * energy


class SpinResolvedPairDensityTransport(nn.Module):
    """Positive spin-resolved pair density with exact discrete marginals.

    The module constructs a positive ordered pair mass
    ``Gamma_{i sigma,j sigma'}`` and enforces the spin-block constraints

    ``sum_j Gamma_{i sigma,j sigma'} = w_i n_{i sigma}(N_{sigma'}-delta)``

    by Sinkhorn-type diagonal scalings. The XC hole is then derived from
    ``Pbar/n - n`` instead of being output directly.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        sinkhorn_iterations: int = 120,
        range_separation_omega: float = 0.3,
        coulomb_softening: float = 0.25,
        distance_gamma: float = 0.02,
        logit_amplitude: float = 0.5,
        cusp_radius: float = 0.5,
        uniform_gate_scale: float = 4.0,
        use_ueg_exchange_baseline: bool = True,
        use_opposite_spin_ueg_prior: bool = True,
        pair_cutoff: float | None = None,
        max_pair_neighbors: int | None = None,
        allow_fractional_spin: bool = True,
        integer_spin_tolerance: float = 2.0e-4,
        eps: float = DEFAULT_EPS,
    ) -> None:
        super().__init__()
        if sinkhorn_iterations <= 0:
            raise ValueError("sinkhorn_iterations must be positive")
        if range_separation_omega < 0.0:
            raise ValueError("range_separation_omega must be non-negative")
        if coulomb_softening <= 0.0:
            raise ValueError("coulomb_softening must be positive")
        if distance_gamma < 0.0:
            raise ValueError("distance_gamma must be non-negative")
        if logit_amplitude < 0.0:
            raise ValueError("logit_amplitude must be non-negative")
        if cusp_radius <= 0.0:
            raise ValueError("cusp_radius must be positive")
        if pair_cutoff is not None and pair_cutoff <= 0.0:
            raise ValueError("pair_cutoff must be positive when provided")
        if max_pair_neighbors is not None and max_pair_neighbors <= 0:
            raise ValueError("max_pair_neighbors must be positive when provided")
        if integer_spin_tolerance <= 0.0:
            raise ValueError("integer_spin_tolerance must be positive")
        self.hidden_dim = hidden_dim
        self.sinkhorn_iterations = sinkhorn_iterations
        self.range_separation_omega = range_separation_omega
        self.coulomb_softening = coulomb_softening
        self.distance_gamma = distance_gamma
        self.logit_amplitude = logit_amplitude
        self.cusp_radius = cusp_radius
        self.uniform_gate_scale = uniform_gate_scale
        self.use_ueg_exchange_baseline = use_ueg_exchange_baseline
        self.use_opposite_spin_ueg_prior = use_opposite_spin_ueg_prior
        self.pair_cutoff = pair_cutoff
        self.max_pair_neighbors = max_pair_neighbors
        self.allow_fractional_spin = allow_fractional_spin
        self.integer_spin_tolerance = integer_spin_tolerance
        self.eps = eps
        self.encoder = ResidualMLP(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            activation="silu",
        )
        self.q_sr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_sr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q_lr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_lr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.sr_scale = nn.Parameter(torch.zeros(()))
        self.lr_scale = nn.Parameter(torch.zeros(()))
        self.lambda_eff_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Residual gates.  These were previously ``clamp(param, 0, 1)`` with the
        # parameter initialized exactly at the lower boundary.  ``clamp_min``
        # backward passes gradient only where ``x >= min``, so the first update
        # that pushed the parameter negative froze the whole neural residual at
        # zero for the remainder of training, silently.  A shifted sigmoid is
        # bounded in ``(0, 1)``, starts at ``sigmoid(-6) ~ 2.5e-3`` (numerically
        # the analytic baseline) and has a strictly positive gradient
        # everywhere, so the branch can never die.
        self.pair_residual_logit = nn.Parameter(torch.full((), -6.0))
        self.cusp_residual_logit = nn.Parameter(torch.full((), -6.0))

    @property
    def pair_residual_scale(self) -> torch.Tensor:
        """Bounded, always-differentiable pair-residual gate in ``(0, 1)``."""

        return torch.sigmoid(self.pair_residual_logit)

    @property
    def cusp_residual_scale(self) -> torch.Tensor:
        """Bounded, always-differentiable cusp-residual gate in ``(0, 1)``."""

        return torch.sigmoid(self.cusp_residual_logit)

    def _spin_features(self, features_up: torch.Tensor, features_down: torch.Tensor) -> torch.Tensor:
        encoded_up = self.encoder(features_up)
        encoded_down = self.encoder(features_down)
        return torch.stack([encoded_up, encoded_down], dim=0)

    def _validate_spin_sector(self, spin_masses: torch.Tensor) -> None:
        """Reject ensembles that the fixed-particle pair construction cannot represent."""

        if self.allow_fractional_spin:
            return
        counts = spin_masses.sum(dim=-1)
        if torch.any((counts - torch.round(counts)).abs() > self.integer_spin_tolerance):
            values = ", ".join(f"{float(value):.8g}" for value in counts.detach().cpu())
            raise ValueError(
                "v2 pair transport is restricted to fixed integer spin sectors; "
                f"received N_up,N_down=({values}). Use an explicit ensemble functional "
                "for fractional-spin calculations."
            )

    def _score_matrix(
        self,
        h_spin: torch.Tensor,
        distances: torch.Tensor,
        nonuniform_gate_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat_h = h_spin.reshape(2 * h_spin.shape[1], self.hidden_dim)
        sr = self.q_sr(flat_h) @ self.k_sr(flat_h).transpose(0, 1)
        lr = self.q_lr(flat_h) @ self.k_lr(flat_h).transpose(0, 1)
        sr = sr / math.sqrt(self.hidden_dim)
        lr = lr / math.sqrt(self.hidden_dim)
        sr = 0.5 * (sr + sr.transpose(0, 1))
        lr = 0.5 * (lr + lr.transpose(0, 1))
        n_grid = distances.shape[0]
        pair_distances = distances.repeat(2, 2)
        sr_envelope = torch.erfc(self.range_separation_omega * pair_distances)
        lr_envelope = torch.erf(self.range_separation_omega * pair_distances)
        gate_flat = nonuniform_gate_values.repeat(2)
        pair_gate = torch.sqrt(torch.clamp(gate_flat.unsqueeze(1) * gate_flat.unsqueeze(0), min=0.0))
        sr_scale = self.logit_amplitude * torch.tanh(self.sr_scale)
        lr_scale = self.logit_amplitude * torch.tanh(self.lr_scale)
        log_factor = pair_gate * (
            sr_scale * torch.tanh(sr) * sr_envelope
            + lr_scale * torch.tanh(lr) * lr_envelope
        )
        if self.distance_gamma != 0.0:
            log_factor = log_factor - pair_gate * self.distance_gamma * pair_distances.pow(2)
        residual_scale = self.pair_residual_scale
        log_factor = residual_scale * log_factor
        return log_factor.reshape(2, n_grid, 2, n_grid), pair_distances

    def _edge_log_factor(
        self,
        h_spin: torch.Tensor,
        source_spin: int,
        source_index: torch.Tensor,
        target_spin: int,
        target_index: torch.Tensor,
        edge_distances: torch.Tensor,
        nonuniform_gate_values: torch.Tensor,
    ) -> torch.Tensor:
        if source_index.numel() == 0:
            return torch.empty(0, dtype=h_spin.dtype, device=h_spin.device)
        n_grid = h_spin.shape[1]
        flat_h = h_spin.reshape(2 * n_grid, self.hidden_dim)
        q_sr = self.q_sr(flat_h)
        k_sr = self.k_sr(flat_h)
        q_lr = self.q_lr(flat_h)
        k_lr = self.k_lr(flat_h)
        source_flat = source_spin * n_grid + source_index
        target_flat = target_spin * n_grid + target_index
        sr_forward = torch.sum(q_sr[source_flat] * k_sr[target_flat], dim=-1)
        sr_reverse = torch.sum(q_sr[target_flat] * k_sr[source_flat], dim=-1)
        lr_forward = torch.sum(q_lr[source_flat] * k_lr[target_flat], dim=-1)
        lr_reverse = torch.sum(q_lr[target_flat] * k_lr[source_flat], dim=-1)
        sr = 0.5 * (sr_forward + sr_reverse) / math.sqrt(self.hidden_dim)
        lr = 0.5 * (lr_forward + lr_reverse) / math.sqrt(self.hidden_dim)
        sr_envelope = torch.erfc(self.range_separation_omega * edge_distances)
        lr_envelope = torch.erf(self.range_separation_omega * edge_distances)
        pair_gate = torch.sqrt(
            torch.clamp(
                nonuniform_gate_values[source_index] * nonuniform_gate_values[target_index],
                min=0.0,
            )
        )
        sr_scale = self.logit_amplitude * torch.tanh(self.sr_scale)
        lr_scale = self.logit_amplitude * torch.tanh(self.lr_scale)
        log_factor = pair_gate * (
            sr_scale * torch.tanh(sr) * sr_envelope
            + lr_scale * torch.tanh(lr) * lr_envelope
        )
        if self.distance_gamma != 0.0:
            log_factor = log_factor - pair_gate * self.distance_gamma * edge_distances.pow(2)
        residual_scale = self.pair_residual_scale
        return residual_scale * log_factor

    def _lambda_eff(self, h_spin: torch.Tensor, nonuniform_gate_values: torch.Tensor) -> torch.Tensor:
        raw = self.lambda_eff_head(h_spin).squeeze(-1)
        lambda_eff = torch.sigmoid(raw)
        gate = nonuniform_gate_values.unsqueeze(0)
        scale = self.cusp_residual_scale
        return scale * gate * lambda_eff

    def _edge_kernel_sums(
        self,
        pair_values: torch.Tensor,
        edge_distances: torch.Tensor,
        ordered_pair_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pair_values.numel() == 0:
            zero = torch.zeros((), dtype=edge_distances.dtype, device=edge_distances.device)
            return zero, zero, zero
        soft_distance = torch.sqrt(edge_distances.pow(2) + self.coulomb_softening**2)
        coulomb_kernel = torch.reciprocal(soft_distance)
        sr_kernel = torch.erfc(self.range_separation_omega * edge_distances) * coulomb_kernel
        lr_kernel = torch.erf(self.range_separation_omega * edge_distances) * coulomb_kernel
        factor = pair_values.new_tensor(ordered_pair_factor)
        return (
            factor * torch.sum(pair_values * coulomb_kernel),
            factor * torch.sum(pair_values * sr_kernel),
            factor * torch.sum(pair_values * lr_kernel),
        )

    def _sparse_pair_kernel_sums(
        self,
        spin_masses: torch.Tensor,
        rho_spin: torch.Tensor,
        h_spin: torch.Tensor,
        nonuniform_gate_values: torch.Tensor,
        lambda_eff: torch.Tensor,
        same_edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cross_edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        include_neural: bool,
        include_cusp: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        counts = spin_masses.sum(dim=-1)
        zero = torch.zeros((), dtype=spin_masses.dtype, device=spin_masses.device)
        pair_coulomb = zero
        pair_sr = zero
        pair_lr = zero
        same_row, same_col, same_distance = same_edges
        cross_row, cross_col, cross_distance = cross_edges

        for spin in range(2):
            same_factor = torch.clamp(counts[spin] - 1.0, min=0.0)
            target = spin_masses[spin] * same_factor
            if target.sum() <= self.eps:
                continue
            scores = spin_masses[spin, same_row] * spin_masses[spin, same_col]
            if self.use_ueg_exchange_baseline:
                scores = scores * _ueg_same_spin_exchange_factor_edges(
                    rho_spin[spin],
                    same_row,
                    same_col,
                    same_distance,
                    eps=self.eps,
                )
            if include_neural:
                scores = scores * torch.exp(
                    self._edge_log_factor(
                        h_spin=h_spin,
                        source_spin=spin,
                        source_index=same_row,
                        target_spin=spin,
                        target_index=same_col,
                        edge_distances=same_distance,
                        nonuniform_gate_values=nonuniform_gate_values,
                    )
                )
            _row, _col, values, edge_position = _edge_rectangular_sinkhorn(
                row_index=same_row,
                col_index=same_col,
                scores=scores,
                row_target=target,
                col_target=target,
                iterations=self.sinkhorn_iterations,
                eps=self.eps,
            )
            coulomb, sr, lr = self._edge_kernel_sums(
                values,
                same_distance[edge_position],
                ordered_pair_factor=0.5,
            )
            pair_coulomb = pair_coulomb + coulomb
            pair_sr = pair_sr + sr
            pair_lr = pair_lr + lr

        row_target = spin_masses[0] * counts[1]
        col_target = spin_masses[1] * counts[0]
        if row_target.sum() > self.eps:
            scores_ud = spin_masses[0, cross_row] * spin_masses[1, cross_col]
            if self.use_opposite_spin_ueg_prior:
                scores_ud = scores_ud * _ueg_opposite_spin_coupling_average_prior_factor_edges(
                    rho_up=rho_spin[0],
                    rho_down=rho_spin[1],
                    row_index=cross_row,
                    col_index=cross_col,
                    edge_distances=cross_distance,
                    eps=self.eps,
                )
            if include_neural:
                log_ud = self._edge_log_factor(
                    h_spin=h_spin,
                    source_spin=0,
                    source_index=cross_row,
                    target_spin=1,
                    target_index=cross_col,
                    edge_distances=cross_distance,
                    nonuniform_gate_values=nonuniform_gate_values,
                )
                if include_cusp:
                    lambda_pair = 0.5 * (lambda_eff[0, cross_row] + lambda_eff[1, cross_col])
                    cusp_shape = cross_distance * torch.exp(-cross_distance / self.cusp_radius)
                    log_ud = log_ud + torch.log1p(lambda_pair * cusp_shape)
                scores_ud = scores_ud * torch.exp(log_ud)
            _row, _col, values_ud, edge_position = _edge_rectangular_sinkhorn(
                row_index=cross_row,
                col_index=cross_col,
                scores=scores_ud,
                row_target=row_target,
                col_target=col_target,
                iterations=self.sinkhorn_iterations,
                eps=self.eps,
            )
            coulomb, sr, lr = self._edge_kernel_sums(
                values_ud,
                cross_distance[edge_position],
                ordered_pair_factor=1.0,
            )
            pair_coulomb = pair_coulomb + coulomb
            pair_sr = pair_sr + sr
            pair_lr = pair_lr + lr
        return pair_coulomb, pair_sr, pair_lr

    def _build_pair_mass(
        self,
        spin_masses: torch.Tensor,
        rho_spin: torch.Tensor,
        log_factor: torch.Tensor,
        distances: torch.Tensor,
        lambda_eff: torch.Tensor,
        include_cusp: bool,
    ) -> torch.Tensor:
        counts = spin_masses.sum(dim=-1)
        pair_mass = torch.zeros(
            2,
            spin_masses.shape[1],
            2,
            spin_masses.shape[1],
            dtype=spin_masses.dtype,
            device=spin_masses.device,
        )
        same_support = _support_mask(
            distances=distances,
            cutoff=self.pair_cutoff,
            max_neighbors=self.max_pair_neighbors,
            include_diagonal=False,
        ).to(spin_masses.dtype)
        cross_support = _support_mask(
            distances=distances,
            cutoff=self.pair_cutoff,
            max_neighbors=self.max_pair_neighbors,
            include_diagonal=True,
        ).to(spin_masses.dtype)
        for spin in range(2):
            same_factor = torch.clamp(counts[spin] - 1.0, min=0.0)
            target = spin_masses[spin] * same_factor
            base = spin_masses[spin].unsqueeze(1) * spin_masses[spin].unsqueeze(0)
            if self.use_ueg_exchange_baseline:
                exchange_factor = ueg_same_spin_exchange_factor(
                    rho_spin[spin],
                    distances,
                    eps=self.eps,
                )
            else:
                exchange_factor = same_support
            exchange_factor = exchange_factor * same_support
            scores = base * torch.exp(log_factor[spin, :, spin, :]) * exchange_factor
            pair_mass[spin, :, spin, :] = _symmetric_sinkhorn(
                scores=scores,
                target=target,
                iterations=self.sinkhorn_iterations,
                eps=self.eps,
            )

        row_target = spin_masses[0] * counts[1]
        col_target = spin_masses[1] * counts[0]
        base_ud = spin_masses[0].unsqueeze(1) * spin_masses[1].unsqueeze(0)
        if self.use_opposite_spin_ueg_prior:
            base_ud = base_ud * ueg_opposite_spin_coupling_average_prior_factor(
                rho_up=rho_spin[0],
                rho_down=rho_spin[1],
                distances=distances,
                eps=self.eps,
            )
        log_ud = log_factor[0, :, 1, :]
        if include_cusp:
            lambda_pair = 0.5 * (lambda_eff[0].unsqueeze(1) + lambda_eff[1].unsqueeze(0))
            cusp_shape = distances * torch.exp(-distances / self.cusp_radius)
            log_ud = log_ud + torch.log1p(lambda_pair * cusp_shape)
        scores_ud = base_ud * torch.exp(log_ud) * cross_support
        pair_ud = _rectangular_sinkhorn(
            scores=scores_ud,
            row_target=row_target,
            col_target=col_target,
            iterations=self.sinkhorn_iterations,
            eps=self.eps,
        )
        pair_mass[0, :, 1, :] = pair_ud
        pair_mass[1, :, 0, :] = pair_ud.transpose(0, 1)
        return pair_mass

    def forward_sparse_energy(
        self,
        features_up: torch.Tensor,
        features_down: torch.Tensor,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        chunk_size: int = 512,
    ) -> SparseSpinPairEnergyResult:
        """Evaluate the pair XC energy with sparse screened transport.

        The screened pair distribution is normalized on edge lists.  The
        independent Hartree reference is still the full-grid quantity, evaluated
        in chunks so memory scales as ``O(chunk_size * N)`` rather than
        ``O(N^2)``.
        """

        _validate_inputs(rho_up, rho_down, quadrature_weights)
        h_spin = self._spin_features(features_up, features_down)
        gate, nonuniform_measure = nonuniformity_gate(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            scale=self.uniform_gate_scale,
            eps=self.eps,
        )
        lambda_eff = self._lambda_eff(h_spin, gate)
        spin_masses = spin_channel_masses(rho_up, rho_down, quadrature_weights)
        self._validate_spin_sector(spin_masses)
        rho_spin = torch.stack([rho_up, rho_down], dim=0)
        hole_charge_targets = hole_charge_targets_from_spin_masses(spin_masses)
        same_edges = _chunked_support_edges(
            grid_positions=grid_positions,
            cutoff=self.pair_cutoff,
            max_neighbors=self.max_pair_neighbors,
            include_diagonal=False,
            chunk_size=chunk_size,
        )
        cross_edges = _chunked_support_edges(
            grid_positions=grid_positions,
            cutoff=self.pair_cutoff,
            max_neighbors=self.max_pair_neighbors,
            include_diagonal=True,
            chunk_size=chunk_size,
        )
        pair_coulomb, pair_sr, pair_lr = self._sparse_pair_kernel_sums(
            spin_masses=spin_masses,
            rho_spin=rho_spin,
            h_spin=h_spin,
            nonuniform_gate_values=gate,
            lambda_eff=lambda_eff,
            same_edges=same_edges,
            cross_edges=cross_edges,
            include_neural=True,
            include_cusp=True,
        )
        baseline_pair_coulomb, _baseline_pair_sr, _baseline_pair_lr = self._sparse_pair_kernel_sums(
            spin_masses=spin_masses,
            rho_spin=rho_spin,
            h_spin=h_spin,
            nonuniform_gate_values=gate,
            lambda_eff=torch.zeros_like(lambda_eff),
            same_edges=same_edges,
            cross_edges=cross_edges,
            include_neural=False,
            include_cusp=False,
        )
        total_masses = spin_masses.sum(dim=0)
        independent_coulomb = _chunked_independent_energy(
            total_masses=total_masses,
            grid_positions=grid_positions,
            coulomb_softening=self.coulomb_softening,
            range_separation_omega=self.range_separation_omega,
            kernel_kind="coulomb",
            chunk_size=chunk_size,
        )
        independent_sr = _chunked_independent_energy(
            total_masses=total_masses,
            grid_positions=grid_positions,
            coulomb_softening=self.coulomb_softening,
            range_separation_omega=self.range_separation_omega,
            kernel_kind="sr",
            chunk_size=chunk_size,
        )
        independent_lr = _chunked_independent_energy(
            total_masses=total_masses,
            grid_positions=grid_positions,
            coulomb_softening=self.coulomb_softening,
            range_separation_omega=self.range_separation_omega,
            kernel_kind="lr",
            chunk_size=chunk_size,
        )
        pair_energy = pair_coulomb - independent_coulomb
        baseline_energy = baseline_pair_coulomb - independent_coulomb
        sr_energy = pair_sr - independent_sr
        lr_energy = pair_lr - independent_lr

        total_electrons = spin_masses.sum()
        density_weight = torch.clamp((rho_up + rho_down) * quadrature_weights, min=0.0)
        if density_weight.sum() > self.eps:
            mean_nonuniformity = torch.sum(density_weight * nonuniform_measure) / density_weight.sum()
        else:
            mean_nonuniformity = torch.zeros((), dtype=rho_up.dtype, device=rho_up.device)
        uniform_limit_weight = torch.exp(-self.uniform_gate_scale * mean_nonuniformity)
        one_electron_weight = torch.exp(-25.0 * (total_electrons - 1.0).pow(2))
        return SparseSpinPairEnergyResult(
            pair_xc_energy=pair_energy,
            baseline_pair_xc_energy=baseline_energy,
            residual_pair_xc_energy=pair_energy - baseline_energy,
            sr_pair_xc_energy=sr_energy,
            lr_pair_xc_energy=lr_energy,
            electron_counts=spin_masses.sum(dim=-1),
            hole_charge_targets=hole_charge_targets,
            nonuniform_gate=gate,
            uniform_limit_weight=uniform_limit_weight,
            one_electron_weight=one_electron_weight,
            lambda_eff=lambda_eff,
            pair_residual_scale=self.pair_residual_scale,
            cusp_residual_scale=self.cusp_residual_scale,
            n_grid=int(rho_up.shape[0]),
            n_same_spin_edges=int(same_edges[0].numel()),
            n_opposite_spin_edges=int(cross_edges[0].numel()),
        )

    def forward(
        self,
        features_up: torch.Tensor,
        features_down: torch.Tensor,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
    ) -> SpinPairDensityResult:
        _validate_inputs(rho_up, rho_down, quadrature_weights)
        h_spin = self._spin_features(features_up, features_down)
        distances = pairwise_distances(grid_positions)
        gate, nonuniform_measure = nonuniformity_gate(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            scale=self.uniform_gate_scale,
            eps=self.eps,
        )
        log_factor, _ = self._score_matrix(h_spin, distances, gate)
        lambda_eff = self._lambda_eff(h_spin, gate)
        spin_masses = spin_channel_masses(rho_up, rho_down, quadrature_weights)
        self._validate_spin_sector(spin_masses)
        hole_charge_targets = hole_charge_targets_from_spin_masses(spin_masses)
        rho_spin = torch.stack([rho_up, rho_down], dim=0)
        pair_mass = self._build_pair_mass(
            spin_masses=spin_masses,
            rho_spin=rho_spin,
            log_factor=log_factor,
            distances=distances,
            lambda_eff=lambda_eff,
            include_cusp=True,
        )
        baseline_pair_mass = self._build_pair_mass(
            spin_masses=spin_masses,
            rho_spin=rho_spin,
            log_factor=torch.zeros_like(log_factor),
            distances=distances,
            lambda_eff=torch.zeros_like(lambda_eff),
            include_cusp=False,
        )
        weights_outer = quadrature_weights.view(1, -1, 1, 1) * quadrature_weights.view(1, 1, 1, -1)
        pair_density = pair_mass / torch.clamp(weights_outer, min=self.eps)
        source_rho = rho_spin.view(2, -1, 1, 1)
        target_rho = rho_spin.view(1, 1, 2, -1)
        xc_hole = pair_density / torch.clamp(source_rho, min=self.eps) - target_rho
        spin_mass_outer = spin_masses.view(2, -1, 1, 1) * spin_masses.view(1, 1, 2, -1)
        soft_distance = torch.sqrt(distances.pow(2) + self.coulomb_softening**2)
        coulomb_kernel = torch.reciprocal(soft_distance)
        sr_kernel = torch.erfc(self.range_separation_omega * distances) * coulomb_kernel
        lr_kernel = torch.erf(self.range_separation_omega * distances) * coulomb_kernel
        pair_energy, grid_energy_density = _pair_energy_density(
            pair_mass,
            spin_mass_outer,
            coulomb_kernel,
            quadrature_weights,
            self.eps,
        )
        baseline_energy, baseline_grid_energy_density = _pair_energy_density(
            baseline_pair_mass,
            spin_mass_outer,
            coulomb_kernel,
            quadrature_weights,
            self.eps,
        )
        sr_energy, _ = _pair_energy_density(
            pair_mass,
            spin_mass_outer,
            sr_kernel,
            quadrature_weights,
            self.eps,
        )
        lr_energy, _ = _pair_energy_density(
            pair_mass,
            spin_mass_outer,
            lr_kernel,
            quadrature_weights,
            self.eps,
        )
        total_electrons = spin_masses.sum()
        density_weight = torch.clamp((rho_up + rho_down) * quadrature_weights, min=0.0)
        if density_weight.sum() > self.eps:
            mean_nonuniformity = torch.sum(density_weight * nonuniform_measure) / density_weight.sum()
        else:
            mean_nonuniformity = torch.zeros((), dtype=rho_up.dtype, device=rho_up.device)
        uniform_limit_weight = torch.exp(-self.uniform_gate_scale * mean_nonuniformity)
        one_electron_weight = torch.exp(-25.0 * (total_electrons - 1.0).pow(2))
        return SpinPairDensityResult(
            pair_mass=pair_mass,
            baseline_pair_mass=baseline_pair_mass,
            pair_density=pair_density,
            xc_hole=xc_hole,
            pair_xc_energy=pair_energy,
            baseline_pair_xc_energy=baseline_energy,
            residual_pair_xc_energy=pair_energy - baseline_energy,
            sr_pair_xc_energy=sr_energy,
            lr_pair_xc_energy=lr_energy,
            grid_xc_energy_density=grid_energy_density,
            baseline_grid_xc_energy_density=baseline_grid_energy_density,
            coulomb_kernel=coulomb_kernel,
            sr_kernel=sr_kernel,
            lr_kernel=lr_kernel,
            electron_counts=spin_masses.sum(dim=-1),
            hole_charge_targets=hole_charge_targets,
            nonuniform_gate=gate,
            uniform_limit_weight=uniform_limit_weight,
            one_electron_weight=one_electron_weight,
            lambda_eff=lambda_eff,
            pair_residual_scale=self.pair_residual_scale,
            cusp_residual_scale=self.cusp_residual_scale,
        )
