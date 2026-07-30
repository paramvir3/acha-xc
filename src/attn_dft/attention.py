"""Nonlocal attention blocks for density-functional approximation."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from e3nn import o3

from .constants import PI
from .kernels import (
    exp_cubic_distance_kernel,
    normalized_edge_envelope,
    pairwise_distances,
    quintic_cutoff,
)


def _spherical_harmonics_lmax2(unit_vectors: torch.Tensor) -> list[torch.Tensor]:
    """Real spherical harmonics for l=0,1,2 using e3nn component normalization."""

    y = o3.spherical_harmonics(
        [0, 1, 2],
        unit_vectors,
        normalize=True,
        normalization="component",
    )
    return [y[:, 0:1], y[:, 1:4], y[:, 4:9]]


class ResidualMLP(nn.Module):
    """Small residual MLP used by the functional branches."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int | None = None,
        num_layers: int = 2,
        activation: str = "silu",
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        if out_dim is None:
            out_dim = hidden_dim
        act: nn.Module
        if activation == "softplus":
            act = nn.Softplus()
        elif activation == "silu":
            act = nn.SiLU()
        else:
            raise ValueError("activation must be 'silu' or 'softplus'")
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act]
        for _ in range(max(num_layers - 1, 0)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
        self.skip = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim) if layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x) + self.skip(x))


class DenseDistanceWeightedSelfAttention(nn.Module):
    r"""2025 Eq. 3 dense distance-weighted self-attention.  **Baseline only.**

    ``A_ij = D_ij softmax_j(q_i . k_j / T)``, reproduced literally from the 2025
    paper, including the fact that ``D_ij`` multiplies *after* the softmax and is
    not renormalized.

    Note the physical consequence: the softmax carries **no quadrature weights**,
    so each grid point contributes equally regardless of the volume it
    represents.  Refining the grid therefore changes the operator's value, and
    the resulting functional has no continuum limit -- it is a functional of the
    grid as well as of the density.  It is retained as a faithful reproduction
    baseline.  Use :class:`MeasurePreservingLatentAttention` (which folds
    ``log(w_i n_i)`` into the logits and is refinement invariant) or the
    strictly local :class:`AtomCenteredFactorizedAttentionBlock` for models that
    must be well defined in the continuum.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        temperature: float | None = None,
        distance_gamma: float = 0.5,
        cutoff: float | None = 2.3,
        include_quadrature_weights: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.temperature = temperature if temperature is not None else math.sqrt(self.head_dim)
        self.distance_gamma = distance_gamma
        self.cutoff = cutoff
        self.include_quadrature_weights = include_quadrature_weights
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        positions: torch.Tensor,
        quadrature_weights: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        squeeze_batch = h.dim() == 2
        if squeeze_batch:
            h = h.unsqueeze(0)
            positions = positions.unsqueeze(0)
            if quadrature_weights is not None:
                quadrature_weights = quadrature_weights.unsqueeze(0)

        batch, n_grid, _ = h.shape
        q = self.q_proj(h).view(batch, n_grid, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(batch, n_grid, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(batch, n_grid, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.temperature

        distances = pairwise_distances(positions)
        if self.cutoff is not None:
            mask = distances <= self.cutoff
            scores = scores.masked_fill(~mask.unsqueeze(1), -torch.finfo(scores.dtype).max)
        attention = torch.softmax(scores, dim=-1)
        distance_weights = exp_cubic_distance_kernel(distances, gamma=self.distance_gamma).unsqueeze(1)
        attention = attention * distance_weights
        if self.include_quadrature_weights:
            if quadrature_weights is None:
                raise ValueError("quadrature_weights are required when include_quadrature_weights=True")
            attention = attention * quadrature_weights.unsqueeze(1).unsqueeze(2)
        context = torch.matmul(attention, v)
        context = context.transpose(1, 2).reshape(batch, n_grid, self.dim)
        out = self.out_proj(context)
        if squeeze_batch:
            out = out.squeeze(0)
            attention = attention.squeeze(0)
        if return_attention:
            return out, attention
        return out


class NonlocalIntegralAttention(nn.Module):
    """2026 Eq. 2 dense nonlocal integral operator."""

    def __init__(
        self,
        dim: int,
        value_dim: int | None = None,
        distance_gamma: float = 0.5,
        cutoff: float | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.value_dim = dim if value_dim is None else value_dim
        self.distance_gamma = distance_gamma
        self.cutoff = cutoff
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, self.value_dim, bias=False)
        self.out_proj = nn.Linear(self.value_dim, dim, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        distances = pairwise_distances(positions)
        kernel = exp_cubic_distance_kernel(distances, gamma=self.distance_gamma)
        if self.cutoff is not None:
            kernel = kernel * (distances <= self.cutoff).to(kernel.dtype)
        similarity = torch.matmul(q, k.transpose(-2, -1))
        weights = similarity * kernel * quadrature_weights.unsqueeze(-2)
        return self.out_proj(torch.matmul(weights, v))


class MeasurePreservingLatentAttention(nn.Module):
    """Linear-cost global transformer attention on a quadrature measure.

    Grid values are first compressed into a fixed number of learned latent
    tokens with weights proportional to ``w_i rho_i``.  The denominator is part
    of the attention normalization, so duplicating or refining a quadrature
    cell leaves the continuum limit unchanged.  A second cross-attention pass
    broadcasts the global latent context back to the grid in ``O(NL)`` work.
    """

    def __init__(self, dim: int, n_latents: int = 16) -> None:
        super().__init__()
        if n_latents <= 0:
            raise ValueError("n_latents must be positive")
        self.dim = dim
        self.n_latents = n_latents
        self.latents = nn.Parameter(torch.randn(n_latents, dim) / math.sqrt(dim))
        self.latent_q = nn.Linear(dim, dim, bias=False)
        self.grid_k = nn.Linear(dim, dim, bias=False)
        self.grid_v = nn.Linear(dim, dim, bias=False)
        self.grid_q = nn.Linear(dim, dim, bias=False)
        self.latent_k = nn.Linear(dim, dim, bias=False)
        self.latent_v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        h: torch.Tensor,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
    ) -> torch.Tensor:
        if h.ndim != 2:
            raise ValueError("h must have shape [n_grid, dim]")
        if quadrature_weights.shape != h.shape[:1] or rho.shape != h.shape[:1]:
            raise ValueError("rho and quadrature_weights must have shape [n_grid]")
        measure = quadrature_weights * torch.clamp(rho, min=0.0)
        if torch.sum(measure) <= 0.0:
            return torch.zeros_like(h)
        query = self.latent_q(self.latents)
        key = self.grid_k(h)
        value = self.grid_v(h)
        logits = query @ key.transpose(0, 1) / math.sqrt(self.dim)
        log_measure = torch.log(torch.clamp(measure, min=torch.finfo(h.dtype).tiny))
        gather = torch.softmax(logits + log_measure.unsqueeze(0), dim=-1) @ value
        gather = self.norm(gather + self.latents)
        broadcast = torch.softmax(
            self.grid_q(h) @ self.latent_k(gather).transpose(0, 1) / math.sqrt(self.dim),
            dim=-1,
        ) @ self.latent_v(gather)
        return self.out(broadcast)


class RadialMLP(nn.Module):
    """Radial weights g(d) used in the factorized atom-centered block."""

    def __init__(self, hidden_dim: int, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, channels),
            nn.Softplus(),
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        return self.net(distances.unsqueeze(-1))


class AtomCenteredFactorizedAttentionBlock(nn.Module):
    """2026 AttF-style atom-centered factorized attention for scalar XC outputs.

    The block follows the downsample-gate-upsample structure of Eqs. 6-13. For
    scalar XC energy densities, tensor products are represented by scalar latent
    channels multiplied by l<=2 real spherical channels and contracted back to
    invariant scalar messages.
    """

    def __init__(
        self,
        embedding_dim: int,
        latent_dim: int = 32,
        cutoff: float = 4.0,
        lmax: int = 2,
        damping_mode: str = "fermi_wavelength",
    ) -> None:
        super().__init__()
        if lmax != 2:
            raise ValueError("This compact implementation currently supports lmax=2")
        if damping_mode not in {"fermi_wavelength", "legacy_exp_rho", "none"}:
            raise ValueError(
                "damping_mode must be 'fermi_wavelength', 'legacy_exp_rho', or 'none'"
            )
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim
        self.cutoff = cutoff
        self.damping_mode = damping_mode
        self.down = nn.Linear(embedding_dim, latent_dim)
        self.radial = RadialMLP(hidden_dim=max(8, latent_dim), channels=latent_dim)
        self.post = nn.Linear(latent_dim, latent_dim)
        self.up = nn.Linear(latent_dim, embedding_dim)
        # Trainable reference length for the dimensionless core damping.
        self.log_reference_length = nn.Parameter(torch.zeros(()))

    def dimensionless_damping(self, invariants: dict[str, torch.Tensor]) -> torch.Tensor:
        r"""Return a dimensionless core-damping factor in ``(0, 1]``.

        The original 2026 formulation multiplies the nonlocal message by
        ``exp(-rho)``.  That exponentiates a quantity with units of
        ``bohr^-3``: it is not scaling covariant, and because molecular ``rho``
        spans seven orders of magnitude it acts as a hard on/off switch at the
        nuclei rather than a smooth envelope.

        The replacement damps where the local Fermi wavelength is short compared
        with a trainable reference length ``L``:

        ``damping = 1 / (1 + (k_F L)^2)``,   ``k_F = (3 pi^2 n)^{1/3}``.

        This is dimensionless, smooth, monotonic in the density, and bounded.
        """

        if self.damping_mode == "none":
            return torch.ones_like(invariants["rho"])
        if self.damping_mode == "legacy_exp_rho":
            return torch.exp(-invariants["rho"])
        kf = (3.0 * PI**2 * torch.clamp(invariants["rho"], min=0.0)).pow(1.0 / 3.0)
        length = torch.exp(self.log_reference_length)
        return torch.reciprocal(1.0 + (kf * length).pow(2))

    def forward(
        self,
        h: torch.Tensor,
        grid_positions: torch.Tensor,
        atom_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        damping: torch.Tensor | None = None,
        rho: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if damping is None:
            if rho is None:
                raise ValueError("provide either a dimensionless `damping` or a density `rho`")
            damping = self.dimensionless_damping({"rho": rho})
        n_grid = h.shape[0]
        if atom_positions.numel() == 0:
            return torch.zeros_like(h)

        diff = grid_positions[:, None, :] - atom_positions[None, :, :]
        distances = torch.linalg.norm(diff, dim=-1)
        edge_index = torch.nonzero(distances <= self.cutoff, as_tuple=False)
        if edge_index.numel() == 0:
            return torch.zeros_like(h)

        grid_index = edge_index[:, 0]
        atom_index = edge_index[:, 1]
        edge_dist = distances[grid_index, atom_index].clamp_min(1.0e-12)
        unit = diff[grid_index, atom_index] / edge_dist.unsqueeze(-1)
        harmonics = _spherical_harmonics_lmax2(unit)

        u = F.silu(self.down(h))
        u_edge = u.index_select(0, grid_index)
        radial = self.radial(edge_dist) * quintic_cutoff(edge_dist, self.cutoff).unsqueeze(-1)

        q_blocks = [u_edge.unsqueeze(-1) * y_l.unsqueeze(1) for y_l in harmonics]
        q_blocks = [q_l * radial.unsqueeze(-1) for q_l in q_blocks]

        n_atoms = atom_positions.shape[0]
        h_blocks: list[torch.Tensor] = []
        edge_weights = quadrature_weights.index_select(0, grid_index)
        for q_l in q_blocks:
            block = torch.zeros(
                n_atoms,
                self.latent_dim,
                q_l.shape[-1],
                dtype=h.dtype,
                device=h.device,
            )
            scatter_value = q_l * edge_weights[:, None, None]
            atom_scatter_index = atom_index[:, None, None].expand_as(scatter_value)
            block.scatter_add_(0, atom_scatter_index, scatter_value)
            h_blocks.append(block)

        gate_sum = torch.zeros(edge_index.shape[0], self.latent_dim, dtype=h.dtype, device=h.device)
        z = torch.zeros_like(gate_sum)
        for l, (q_l, h_l, y_l) in enumerate(zip(q_blocks, h_blocks, harmonics)):
            h_edge = h_l.index_select(0, atom_index)
            norm = math.sqrt(2 * l + 1)
            gate_sum = gate_sum + (q_l * h_edge).sum(dim=-1) / norm
            z = z + (h_edge * y_l.unsqueeze(1)).sum(dim=-1) / norm

        p = quintic_cutoff(edge_dist, self.cutoff)
        s = F.silu(p.unsqueeze(-1) * gate_sum)
        w_tilde = normalized_edge_envelope(
            grid_index=grid_index,
            distances=edge_dist,
            n_grid=n_grid,
            cutoff=self.cutoff,
        )
        message = radial * w_tilde.unsqueeze(-1) * s * z
        gathered = torch.zeros(n_grid, self.latent_dim, dtype=h.dtype, device=h.device)
        gathered.scatter_add_(0, grid_index[:, None].expand_as(message), message)
        return self.up(F.silu(self.post(gathered))) * damping.unsqueeze(-1)
