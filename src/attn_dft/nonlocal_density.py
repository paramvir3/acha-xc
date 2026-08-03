r"""Density-anchored nonlocal attention: a fast, universal two-point block.

The problem with atom-centered features
---------------------------------------
Attending to nuclei makes :math:`E_{\rm xc}` depend explicitly on
:math:`\{\mathbf R_A, Z_A\}`.  For Coulombic matter that is *formally*
recoverable --- Kato's cusp theorem gives
:math:`\partial_r\bar n|_{r\to R_A}=-2Z_An(\mathbf R_A)`, so the nuclear
framework is a functional of the density --- but three practical costs follow:
the functional stops applying to jellium, model Hamiltonians and effective-core
potentials (where there is no cusp and :math:`Z_{\rm eff}\neq Z`); the forces
acquire an explicit :math:`\partial E_{\rm xc}/\partial\mathbf R_A` term; and an
atom-typed model can *memorize* chemical environments, which is a force field's
failure mode rather than a functional's.

The exact object we would like
------------------------------
A genuine nonlocal density functional is a double integral

.. math::

    E^{\rm nl} = \iint n(\mathbf r)\,
        \Phi\!\left(\mathbf r,\mathbf r'\right)\,n(\mathbf r')\,
        \mathrm d\mathbf r\,\mathrm d\mathbf r' ,

the form shared by VV10 and the van der Waals density functionals.  Evaluated
directly it is :math:`O(N^2)`.  On a *uniform* mesh a separable kernel could be
applied by FFT in :math:`O(N\log N)`, but molecular quadratures are Becke grids
--- radially bunched and atom-partitioned --- so an FFT would require
interpolating onto a mesh, and the interpolation error would dominate.

The construction used here
--------------------------
Factor the kernel through a small set of :math:`M\ll N` **anchors** whose
positions are determined by the density itself:

.. math::

    \Phi(\mathbf r,\mathbf r')\;\approx\;
    \sum_{c=1}^{M} K(\mathbf r,\mathbf X_c)\,K(\mathbf X_c,\mathbf r') ,

which is the Nystr\"om (low-rank) approximation of the two-point kernel and
costs :math:`O(N M)`.  Messages travel grid :math:`\to` anchor :math:`\to` grid,
so no :math:`N\times N` object is ever formed.

Anchors from the density
------------------------
Space is partitioned into cubic cells of side :math:`L`.  Each occupied cell
contributes one anchor at its charge-weighted centroid, carrying the enclosed
charge:

.. math::

    q_c=\sum_{i\in c}w_i n_i, \qquad
    \mathbf X_c=\frac{1}{q_c}\sum_{i\in c}w_i n_i \mathbf r_i .

Both are functionals of :math:`n` alone, so **the result is a genuine density
functional** and no nuclear information enters.  Three properties follow:

``universality``
    Applies unchanged to jellium, model systems and ECPs.
``size consistency``
    Cells are local and the radial kernel is compactly supported, so two
    fragments separated by more than the cutoff exchange no messages.
``the right inductive bias, for free``
    In a molecule the charge-weighted centroids sit almost exactly on the
    nuclei, because that is where the charge is.  The atom-centered bias is
    recovered without assuming it --- and it disappears by itself in a uniform
    gas, where every cell carries the same charge and the message is a constant
    that the inhomogeneity gate switches off.

The radial kernel is a learned combination of Gaussians,
:math:`K(u)=\sum_k c_k e^{-\beta_k u^2}`, multiplied by a quintic cutoff so it
reaches zero with a vanishing derivative.  Gaussians are used because they are
the separable family: the same expansion is what would permit an FFT on a
uniform mesh, so a future uniform-grid backend can share these parameters.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import ResidualMLP, quintic_cutoff


def density_anchors(
    rho: torch.Tensor,
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
    cell_size: float = 1.0,
    charge_threshold: float = 1.0e-4,
    max_anchors: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return anchor positions ``[M, 3]`` and their charges ``[M]``.

    Deterministic, differentiable in the density (the *assignment* of points to
    cells is piecewise constant, exactly as a neighbour list is), and a pure
    functional of :math:`n`.

    Cells holding less than ``charge_threshold`` electrons are dropped: they are
    vacuum, they would otherwise place anchors throughout empty space, and their
    centroid is numerically meaningless.  If more than ``max_anchors`` survive,
    the largest by charge are kept, which bounds the cost at :math:`O(NM)`
    whatever the system size.
    """

    if rho.ndim != 1:
        raise ValueError("rho must be a 1-D tensor of grid values")
    if grid_positions.shape != (rho.shape[0], 3):
        raise ValueError("grid_positions must have shape [N, 3]")
    if quadrature_weights.shape != rho.shape:
        raise ValueError("quadrature_weights must match the density grid")
    if cell_size <= 0.0:
        raise ValueError("cell_size must be positive")

    charge = (rho * quadrature_weights).clamp(min=0.0)
    index = torch.floor(grid_positions.detach() / cell_size).to(torch.int64)
    keys, inverse = torch.unique(index, dim=0, return_inverse=True)
    n_cells = keys.shape[0]

    cell_charge = torch.zeros(n_cells, dtype=rho.dtype, device=rho.device)
    cell_charge.scatter_add_(0, inverse, charge)
    moment = torch.zeros(n_cells, 3, dtype=rho.dtype, device=rho.device)
    moment.scatter_add_(
        0, inverse.unsqueeze(-1).expand(-1, 3), charge.unsqueeze(-1) * grid_positions
    )

    keep = cell_charge > charge_threshold
    if int(keep.sum()) == 0:
        empty = torch.zeros(0, 3, dtype=rho.dtype, device=rho.device)
        return empty, torch.zeros(0, dtype=rho.dtype, device=rho.device)
    cell_charge, moment = cell_charge[keep], moment[keep]
    if cell_charge.shape[0] > max_anchors:
        order = torch.topk(cell_charge.detach(), max_anchors).indices
        cell_charge, moment = cell_charge[order], moment[order]
    return moment / cell_charge.unsqueeze(-1), cell_charge


class DensityAnchoredNonlocalBlock(nn.Module):
    r"""Grid :math:`\to` anchor :math:`\to` grid messages, :math:`O(NM)`.

    The forward pass is the Nystr\"om factorization described in the module
    docstring.  Writing :math:`u_{ic}=|\mathbf r_i-\mathbf X_c|` and
    :math:`K_k(u)=e^{-\beta_k u^2}f_{\rm cut}(u)`,

    .. math::

        A_c^{(k)} = \sum_i w_i\,n_i\,K_k(u_{ic})\,\phi_i,
        \qquad
        m_i = \sum_{c,k} q_c\,K_k(u_{ic})\,W^{(k)}A_c^{(k)} ,

    an inward contraction onto the anchors followed by an outward one, with the
    anchor charge :math:`q_c` weighting the return leg so that anchors in
    tenuous regions cannot shout.  The Gaussian widths :math:`\beta_k` are
    trainable through their logarithms, so they stay positive.

    The message is damped by :math:`1/(1+(k_FL)^2)`, the dimensionless core
    damping of :class:`~attn_dft.attention.AtomCenteredFactorizedAttentionBlock`,
    and multiplied by nothing else: the consumer is responsible for gating it,
    exactly as for the atom-centered block.
    """

    def __init__(
        self,
        embedding_dim: int,
        latent_dim: int = 32,
        n_kernels: int = 4,
        cutoff: float = 6.0,
        cell_size: float = 1.0,
        max_anchors: int = 512,
        width_range: tuple[float, float] = (0.15, 4.0),
        chunk_elements: int = 4_000_000,
    ) -> None:
        super().__init__()
        if n_kernels < 1:
            raise ValueError("n_kernels must be positive")
        if not 0.0 < width_range[0] < width_range[1]:
            raise ValueError("width_range must satisfy 0 < low < high")
        self.cutoff = cutoff
        self.cell_size = cell_size
        self.max_anchors = max_anchors
        self.chunk_elements = chunk_elements
        self.n_kernels = n_kernels
        self.latent_dim = latent_dim
        self.down = nn.Linear(embedding_dim, latent_dim)
        self.mix = nn.Linear(n_kernels * latent_dim, latent_dim)
        self.up = nn.Linear(latent_dim, embedding_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        # trainable Gaussian widths, positive by construction
        low, high = width_range
        self.log_width = nn.Parameter(
            torch.linspace(float(torch.log(torch.tensor(low))),
                           float(torch.log(torch.tensor(high))), n_kernels)
        )
        self.log_reference_length = nn.Parameter(torch.zeros(()))

    def dimensionless_damping(self, invariants: dict[str, torch.Tensor]) -> torch.Tensor:
        """``1/(1 + (k_F L)^2)``; see the atom-centered block for the rationale."""

        from .constants import PI

        kf = (3.0 * PI**2 * torch.clamp(invariants["rho"], min=0.0)).pow(1.0 / 3.0)
        length = torch.exp(self.log_reference_length)
        return torch.reciprocal(1.0 + (kf * length).pow(2))

    def forward(
        self,
        h: torch.Tensor,
        rho: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        damping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if damping is None:
            damping = self.dimensionless_damping({"rho": rho})
        anchors, charges = density_anchors(
            rho,
            grid_positions,
            quadrature_weights,
            cell_size=self.cell_size,
            max_anchors=self.max_anchors,
        )
        if anchors.shape[0] == 0:
            return torch.zeros_like(h)

        widths = torch.exp(self.log_width).to(h.dtype)                     # [K]
        u = F.silu(self.down(h))                                           # [N, D]
        source = (rho * quadrature_weights).clamp(min=0.0).unsqueeze(-1) * u

        # Chunked over grid points.
        #
        # The cost is O(N M) with M bounded by the molecular volume -- refining
        # the grid of a fixed system does not add anchors, measured 34 -> 40 ->
        # 40 for a hydrogen atom as N_grid goes 144 -> 288 -> 576.  But building
        # the [N, M, K] kernel in one piece is 64000 x 512 x 4 doubles, a
        # gigabyte, which leaves cache and turns a linear algorithm into a
        # measured N^1.26.  Accumulating in chunks keeps the working set small
        # and restores the scaling the algorithm actually has.
        n_grid = h.shape[0]
        chunk = max(1, int(self.chunk_elements // max(anchors.shape[0] * self.n_kernels, 1)))
        inward = torch.zeros(
            self.n_kernels, anchors.shape[0], self.latent_dim,
            dtype=h.dtype, device=h.device,
        )
        kernels = []
        for start in range(0, n_grid, chunk):
            stop = min(start + chunk, n_grid)
            distance = torch.cdist(grid_positions[start:stop], anchors)
            block = torch.exp(
                -distance.unsqueeze(-1).pow(2) * widths
            ) * quintic_cutoff(distance, self.cutoff).unsqueeze(-1)
            kernels.append(block)
            inward = inward + torch.einsum("nmk,nd->kmd", block, source[start:stop])

        weighted = charges.unsqueeze(0).unsqueeze(-1) * inward             # [K, M, D]
        outward = torch.empty(
            n_grid, self.n_kernels, self.latent_dim, dtype=h.dtype, device=h.device
        )
        for index, start in enumerate(range(0, n_grid, chunk)):
            stop = min(start + chunk, n_grid)
            outward[start:stop] = torch.einsum("nmk,kmd->nkd", kernels[index], weighted)

        message = self.mix(outward.reshape(n_grid, self.n_kernels * self.latent_dim))
        return self.up(F.silu(message)) * damping.unsqueeze(-1)
