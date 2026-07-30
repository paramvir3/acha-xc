"""Low-rank coupling-constant pair transport for ACHA-XC v3.

The transport kernel is represented by positive factors rather than a dense
grid-pair tensor.  It preserves spin-block pair marginals to a checked
numerical tolerance and contracts its energy with the physical Coulomb
operator from :mod:`attn_dft.coulomb`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import (
    AtomCenteredFactorizedAttentionBlock,
    MeasurePreservingLatentAttention,
    ResidualMLP,
)
from .constants import DEFAULT_EPS, PI
from .coulomb import PhysicalCoulombOperator


@dataclass(frozen=True)
class LowRankPairResult:
    """Implicit coupling-constant pair-transport diagnostics."""

    pair_interaction_energy: torch.Tensor
    hartree_energy: torch.Tensor
    xc_energy: torch.Tensor
    lambda_pair_energies: torch.Tensor
    electron_counts: torch.Tensor
    max_marginal_error: torch.Tensor
    cusp_on_top: torch.Tensor
    cusp_slope: torch.Tensor
    lambda_nodes: torch.Tensor
    lambda_weights: torch.Tensor


def gauss_legendre_coupling_constants(
    n_nodes: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre quadrature nodes and weights on ``[0, 1]``."""

    if n_nodes == 1:
        nodes = torch.tensor([0.5], dtype=dtype, device=device)
        weights = torch.tensor([1.0], dtype=dtype, device=device)
    elif n_nodes == 2:
        nodes = torch.tensor(
            [0.2113248654051871, 0.7886751345948129], dtype=dtype, device=device
        )
        weights = torch.tensor([0.5, 0.5], dtype=dtype, device=device)
    elif n_nodes == 3:
        nodes = torch.tensor(
            [0.1127016653792583, 0.5, 0.8872983346207417], dtype=dtype, device=device
        )
        weights = torch.tensor(
            [0.2777777777777778, 0.4444444444444444, 0.2777777777777778],
            dtype=dtype,
            device=device,
        )
    elif n_nodes == 4:
        nodes = torch.tensor(
            [0.0694318442029737, 0.3300094782075719, 0.6699905217924281, 0.9305681557970262],
            dtype=dtype,
            device=device,
        )
        weights = torch.tensor(
            [0.1739274225687269, 0.3260725774312731, 0.3260725774312731, 0.1739274225687269],
            dtype=dtype,
            device=device,
        )
    else:
        raise ValueError("n_nodes must be one of 1, 2, 3, or 4")
    return nodes, weights


def coupling_constant_cusp_prior(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    distances: torch.Tensor,
    lambda_nodes: torch.Tensor,
    lambda_weights: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a no-data, coupling-constant-resolved opposite-spin cusp prior.

    For every coupling strength, the spherical-average pair factor obeys the
    Kato condition for *pair density*

    ``d g_lambda(u) / du |_(u=0) = lambda g_lambda(0)``.

    The finite-density endpoint is ``g_star=1/(1+r_s)``.  We interpolate the
    on-top factor as ``g_lambda(0)=1-lambda*(1-g_star)`` and use

    ``g_lambda(u)=1-(1-g_lambda(0))*exp[-beta_lambda*u]``

    with ``beta_lambda=lambda*g_lambda(0)/(1-g_lambda(0))``.  The returned
    average therefore has the mathematically correct slope
    ``sum_q w_q lambda_q g_lambda_q(0)``, not generally ``g_bar(0)``.
    """

    if lambda_nodes.ndim != 1 or lambda_weights.shape != lambda_nodes.shape:
        raise ValueError("lambda_nodes and lambda_weights must be matching one-dimensional tensors")
    if torch.any(lambda_nodes < 0.0) or torch.any(lambda_nodes > 1.0):
        raise ValueError("coupling-constant nodes must lie in [0, 1]")
    if not torch.allclose(lambda_weights.sum(), torch.ones((), dtype=lambda_weights.dtype, device=lambda_weights.device), atol=1.0e-7, rtol=1.0e-7):
        raise ValueError("coupling-constant weights must sum to one")

    rho = torch.clamp(rho_up + rho_down, min=eps)
    rs = (3.0 / (4.0 * PI * rho)).pow(1.0 / 3.0)
    rs_pair = 0.5 * (rs.unsqueeze(1) + rs.unsqueeze(0))
    g_star = torch.reciprocal(1.0 + rs_pair)
    lam = lambda_nodes.to(dtype=distances.dtype, device=distances.device).view(-1, 1, 1)
    weights = lambda_weights.to(dtype=distances.dtype, device=distances.device).view(-1, 1, 1)
    g0 = 1.0 - lam * (1.0 - g_star.unsqueeze(0))
    denominator = torch.clamp(1.0 - g0, min=eps)
    beta = lam * g0 / denominator
    g_lambda = 1.0 - (1.0 - g0) * torch.exp(-beta * distances.unsqueeze(0))
    g_average = torch.sum(weights * g_lambda, dim=0)
    on_top = torch.sum(weights * g0, dim=0)
    slope = torch.sum(weights * lam * g0, dim=0)
    return g_average, on_top, slope


def _integer_spin_counts(
    spin_masses: torch.Tensor,
    tolerance: float,
) -> torch.Tensor:
    """Validate the fixed-integer-spin sector required by pair transport."""

    counts = spin_masses.sum(dim=-1)
    rounded = torch.round(counts)
    if torch.any((counts - rounded).abs() > tolerance):
        values = ", ".join(f"{float(value):.8g}" for value in counts.detach().cpu())
        raise ValueError(
            "Low-rank pair transport is defined only for fixed integer spin sectors; "
            f"received N_up,N_down=({values}). Use an explicit ensemble functional "
            "for fractional electron or fractional-spin calculations."
        )
    return rounded


class LowRankCouplingConstantTransport(nn.Module):
    """Positive implicit pair transport with coupling-constant quadrature.

    A spin block is represented by a nonnegative rank-``R`` kernel.  For a
    same-spin block the diagonal is removed, implementing the Pauli condition;
    for an opposite-spin block the two factor families are paired directly.
    Sinkhorn scaling acts through matrix-vector products in ``O(N R)`` memory
    and arithmetic per iteration.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        rank: int = 24,
        num_layers: int = 2,
        n_coupling_nodes: int = 3,
        n_latents: int = 16,
        atom_context_cutoff: float | None = 6.0,
        sinkhorn_iterations: int = 300,
        marginal_tolerance: float = 2.0e-6,
        integer_spin_tolerance: float = 1.0e-2,
        coulomb_chunk_size: int = 512,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        if sinkhorn_iterations <= 0:
            raise ValueError("sinkhorn_iterations must be positive")
        if marginal_tolerance <= 0.0 or integer_spin_tolerance <= 0.0:
            raise ValueError("transport tolerances must be positive")
        nodes, weights = gauss_legendre_coupling_constants(n_coupling_nodes)
        self.rank = rank
        self.sinkhorn_iterations = sinkhorn_iterations
        self.marginal_tolerance = marginal_tolerance
        self.integer_spin_tolerance = integer_spin_tolerance
        self.coulomb_chunk_size = coulomb_chunk_size
        self.encoder = ResidualMLP(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            activation="silu",
        )
        self.context = MeasurePreservingLatentAttention(hidden_dim, n_latents=n_latents)
        self.atom_context = (
            AtomCenteredFactorizedAttentionBlock(
                embedding_dim=hidden_dim,
                latent_dim=max(8, hidden_dim // 2),
                cutoff=atom_context_cutoff,
            )
            if atom_context_cutoff is not None
            else None
        )
        self.lambda_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.factor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, rank),
        )
        self.register_buffer("lambda_nodes", nodes)
        self.register_buffer("lambda_weights", weights)

    @staticmethod
    def _same_matvec(phi: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        diagonal = torch.sum(phi.pow(2), dim=-1)
        return phi @ (phi.transpose(0, 1) @ vector) - diagonal * vector

    @staticmethod
    def _cross_matvec(left_phi: torch.Tensor, right_phi: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        return left_phi @ (right_phi.transpose(0, 1) @ vector)

    def _sinkhorn(
        self,
        matvec_row: callable,
        matvec_column: callable,
        row_target: torch.Tensor,
        column_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Scale an implicit positive kernel and verify both marginals.

        The fixed-point sweep runs under ``torch.no_grad`` and only the final
        pair of updates is differentiated.  At a converged Sinkhorn fixed point
        the scalings satisfy ``left = p / K right`` and ``right = q / K^T left``
        exactly, so the one-step gradient coincides with the implicit-function
        derivative of the fixed point to first order, while the autograd graph
        holds two matrix-vector products instead of ``2 * iterations``.
        Unrolling several hundred iterations is both a memory blow-up and an
        ill-conditioned path through a converged fixed point.
        """

        tiny = torch.finfo(row_target.dtype).tiny
        total = row_target.sum()
        if total <= tiny:
            zeros_row = torch.zeros_like(row_target)
            zeros_column = torch.zeros_like(column_target)
            return zeros_row, zeros_column, torch.zeros((), dtype=row_target.dtype, device=row_target.device)
        if torch.abs(total - column_target.sum()) > self.marginal_tolerance * torch.clamp(total, min=1.0):
            raise ValueError("row and column transport targets have different total mass")
        with torch.no_grad():
            left = torch.ones_like(row_target)
            right = torch.ones_like(column_target)
            for _ in range(self.sinkhorn_iterations):
                left = row_target / torch.clamp(matvec_row(right), min=tiny)
                right = column_target / torch.clamp(matvec_column(left), min=tiny)
        # One differentiable refinement from the converged point.
        left = row_target / torch.clamp(matvec_row(right.detach()), min=tiny)
        right = column_target / torch.clamp(matvec_column(left), min=tiny)
        row_value = left * matvec_row(right)
        column_value = right * matvec_column(left)
        scale = torch.clamp(torch.maximum(row_target.abs().max(), column_target.abs().max()), min=1.0)
        error = torch.maximum((row_value - row_target).abs().max(), (column_value - column_target).abs().max()) / scale
        if not torch.isfinite(error) or error > self.marginal_tolerance:
            raise RuntimeError(
                "low-rank Sinkhorn transport did not satisfy its pair marginals; "
                "increase rank/iterations or inspect the density grid"
            )
        return left, right, error

    def _factors(self, h_spin: torch.Tensor, lambda_value: torch.Tensor) -> torch.Tensor:
        lambda_input = lambda_value.reshape(1, 1).to(dtype=h_spin.dtype, device=h_spin.device)
        shift = self.lambda_embedding(lambda_input).reshape(1, 1, -1)
        return F.softplus(self.factor_head(h_spin + shift)) + DEFAULT_EPS

    def forward(
        self,
        features_up: torch.Tensor,
        features_down: torch.Tensor,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        atom_positions: torch.Tensor | None = None,
    ) -> LowRankPairResult:
        if rho_up.ndim != 1 or rho_down.shape != rho_up.shape:
            raise ValueError("rho_up and rho_down must be matching one-dimensional tensors")
        if quadrature_weights.shape != rho_up.shape:
            raise ValueError("quadrature_weights must match the density grid")
        if torch.any(rho_up < 0.0) or torch.any(rho_down < 0.0):
            raise ValueError("spin densities must be non-negative")
        if torch.any(quadrature_weights <= 0.0):
            raise ValueError("low-rank transport requires strictly positive quadrature weights")
        spin_masses = torch.stack([rho_up * quadrature_weights, rho_down * quadrature_weights], dim=0)
        counts = _integer_spin_counts(spin_masses, self.integer_spin_tolerance)
        h_up = self.encoder(features_up)
        h_down = self.encoder(features_down)
        rho_total = rho_up + rho_down
        if self.atom_context is not None and atom_positions is not None:
            h_up = h_up + self.atom_context(
                h=h_up,
                grid_positions=grid_positions,
                atom_positions=atom_positions,
                quadrature_weights=quadrature_weights,
                rho=rho_total,
            )
            h_down = h_down + self.atom_context(
                h=h_down,
                grid_positions=grid_positions,
                atom_positions=atom_positions,
                quadrature_weights=quadrature_weights,
                rho=rho_total,
            )
        h_spin = torch.stack(
            [
                h_up + self.context(h_up, quadrature_weights, rho_total),
                h_down + self.context(h_down, quadrature_weights, rho_total),
            ],
            dim=0,
        )
        coulomb = PhysicalCoulombOperator(
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            chunk_size=self.coulomb_chunk_size,
        )
        total_mass = spin_masses.sum(dim=0)
        hartree = coulomb.hartree(total_mass)
        energies = []
        errors = []
        for lambda_value in self.lambda_nodes.to(dtype=rho_up.dtype, device=rho_up.device):
            phi = self._factors(h_spin, lambda_value)
            # Keep the exact zero-pair one-electron sector connected to the
            # density graph so its generalized-KS derivative is a true zero.
            pair_energy = torch.sum(spin_masses) * 0.0
            for spin in range(2):
                target = spin_masses[spin] * torch.clamp(counts[spin] - 1.0, min=0.0)
                if target.sum() == 0.0:
                    continue
                phi_spin = phi[spin]
                left, right, error = self._sinkhorn(
                    lambda vector, p=phi_spin: self._same_matvec(p, vector),
                    lambda vector, p=phi_spin: self._same_matvec(p, vector),
                    target,
                    target,
                )
                errors.append(error)
                # The same-spin kernel has a vanishing diagonal (Pauli on-top),
                # so the i = j term must be removed from the contraction too.
                pair_energy = pair_energy + 0.5 * coulomb.low_rank_bilinear(
                    left.unsqueeze(-1) * phi_spin,
                    right.unsqueeze(-1) * phi_spin,
                    subtract_diagonal=True,
                )

            row_target = spin_masses[0] * counts[1]
            column_target = spin_masses[1] * counts[0]
            if row_target.sum() > 0.0:
                left, right, error = self._sinkhorn(
                    lambda vector, p0=phi[0], p1=phi[1]: self._cross_matvec(p0, p1, vector),
                    lambda vector, p0=phi[0], p1=phi[1]: self._cross_matvec(p1, p0, vector),
                    row_target,
                    column_target,
                )
                errors.append(error)
                pair_energy = pair_energy + coulomb.low_rank_bilinear(
                    left.unsqueeze(-1) * phi[0],
                    right.unsqueeze(-1) * phi[1],
                )
            energies.append(pair_energy)
        lambda_energies = torch.stack(energies)
        weights = self.lambda_weights.to(dtype=rho_up.dtype, device=rho_up.device)
        pair_interaction = torch.sum(weights * lambda_energies)
        rho = torch.clamp(rho_up + rho_down, min=DEFAULT_EPS)
        rs = (3.0 / (4.0 * PI * rho)).pow(1.0 / 3.0)
        g_star = torch.reciprocal(1.0 + rs)
        lambda_nodes = self.lambda_nodes.to(dtype=rho_up.dtype, device=rho_up.device)
        lambda_view = lambda_nodes.view(-1, 1)
        g0 = 1.0 - lambda_view * (1.0 - g_star.unsqueeze(0))
        cusp_on_top = torch.sum(weights.view(-1, 1) * g0, dim=0)
        cusp_slope = torch.sum(weights.view(-1, 1) * lambda_view * g0, dim=0)
        if errors:
            max_error = torch.stack(errors).max()
        else:
            max_error = torch.zeros((), dtype=rho_up.dtype, device=rho_up.device)
        return LowRankPairResult(
            pair_interaction_energy=pair_interaction,
            hartree_energy=hartree,
            xc_energy=pair_interaction - hartree,
            lambda_pair_energies=lambda_energies,
            electron_counts=counts,
            max_marginal_error=max_error,
            cusp_on_top=cusp_on_top,
            cusp_slope=cusp_slope,
            lambda_nodes=lambda_nodes,
            lambda_weights=weights,
        )
