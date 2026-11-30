"""Nonlocal attention blocks for density-functional approximation."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from e3nn import o3

from .constants import PI
from .kernels import normalized_edge_envelope, quintic_cutoff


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
    """Atom-centered factorized attention, specialized to scalar XC outputs.

    This block is a **reimplementation** of the E(3)-equivariant factorized
    attention block (AttF) of

        K. Kulaev, B. Protsenko, A. Ryabov, A. Guda, E. Burnaev and
        V. Vanovskiy, "Towards Data-Driven Nonlocal Density Functionals: Deep
        Learning DFT with Attention to approach Chemical Accuracy",
        AI4X 2026, Singapore (2026), Eqs. (6)-(13),
        https://openreview.net/forum?id=mC818000qd

    and the credit for the architecture belongs there.  Each step below is one
    equation of that work: the down-projection (6), the edge product with the
    radial filter and spherical harmonics (7), the quadrature-weighted atom
    summaries (8), the gate (9), the upsampling (10), the per-point normalized
    envelope (11), the edge message (12) and the output map with core damping
    (13).  That work routes grid--grid interactions through atom-centred
    coarse points in the manner of Skala (G. Luise et al., arXiv:2506.14665),
    from which it also takes the per-point normalization of Eq. (11).  See
    ``docs/methods.tex``, Sec. "Nonlocal context", bibliography entry
    ``Kulaev2026``.  Two things differ here:

    * the tensor products are specialized to scalar outputs -- scalar latent
      channels multiplied by real spherical harmonics with ``l <= 2``, contracted
      back to invariant scalar messages -- because the quantity being predicted
      is a set of scalar radial-hole coefficients;
    * the ``exp(-rho)`` damping of the original is replaced by the dimensionless
      ``1/(1 + (k_F L)^2)``; see :meth:`dimensionless_damping`.

    Because every operation is confined to grid-atom pairs inside the cutoff,
    the block is strictly local and preserves size consistency.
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

        Eq. (13) of Kulaev et al. (2026) multiplies the nonlocal message by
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

        # The edge list is built in blocks of grid points, so no
        # [N_grid, N_atoms, 3] tensor is ever formed -- 40 MB for benzene, but
        # tens of GB for a large system on a device.  Selection uses detached
        # positions; the displacement of each selected edge is recomputed from
        # the live tensors, so gradients are exactly those of the dense form.
        n_atoms = atom_positions.shape[0]
        fixed_grid, fixed_atoms = grid_positions.detach(), atom_positions.detach()
        block = max(1, 4_000_000 // max(n_atoms, 1))
        pieces = []
        for start in range(0, n_grid, block):
            squared = (fixed_grid[start:start + block, None, :] - fixed_atoms[None, :, :]).pow(2).sum(-1)
            local = torch.nonzero(squared <= self.cutoff**2, as_tuple=False)
            local[:, 0] += start
            pieces.append(local)
        edge_index = torch.cat(pieces, dim=0)
        if edge_index.numel() == 0:
            return torch.zeros_like(h)

        grid_index = edge_index[:, 0]
        atom_index = edge_index[:, 1]
        displacement = grid_positions.index_select(0, grid_index) - atom_positions.index_select(0, atom_index)
        edge_dist = torch.linalg.norm(displacement, dim=-1).clamp_min(1.0e-12)
        unit = displacement / edge_dist.unsqueeze(-1)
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
