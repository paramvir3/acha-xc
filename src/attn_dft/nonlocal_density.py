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
Space carries a cubic lattice of spacing :math:`L`.  Each grid point spreads its
charge :math:`a_i=w_in_i` over the 27 nearest lattice vertices with the
quadratic B-spline weights :math:`b_{ic}`, which sum to one, and each vertex
becomes an anchor carrying the charge and charge-weighted centroid it receives:

.. math::

    q_c=\sum_i a_i b_{ic}, \qquad
    \mathbf X_c=\frac{1}{q_c}\sum_i a_i b_{ic}\,\mathbf r_i .

Both are functionals of :math:`n` alone, so **the result is a genuine density
functional** and no nuclear information enters.

An earlier version assigned each point wholly to the cell containing it and
kept the 512 heaviest cells.  Both choices were wrong.  The hard assignment
makes :math:`q_c` and :math:`\mathbf X_c` jump whenever a grid point crosses a
cell face, so the energy was discontinuous in the density and in the nuclear
positions (measured: :math:`1.5\times10^{-11}\,E_h` across one face for a
displacement of :math:`2\times10^{-9}` bohr); the B-spline weights are
:math:`C^1`, so now the energy is too.  And the top-512 selection was a
*global* ranking: once a system had more occupied cells than that -- benzene
has 1400 -- the anchors kept for one fragment depended on the charges of every
other, breaking size consistency.  There is no cap now.  The cost is bounded
instead by locality: the kernel vanishes identically beyond the cutoff, so
each block of grid points is contracted only against the anchors within reach
of it, which is exact rather than approximate.

Three properties follow:

``universality``
    Applies unchanged to jellium, model systems and ECPs.
``size consistency``
    Vertices are local, there is no global selection, and the radial kernel is
    compactly supported, so two fragments separated by more than the cutoff
    exchange no messages, for any number of anchors.
``the right inductive bias, for free``
    In a molecule the charge-weighted centroids cluster on the nuclei, because
    that is where the charge is.  The atom-centered bias is recovered without
    assuming it --- and it disappears by itself in a uniform gas, where every
    vertex carries the same charge and the message is a constant that the
    inhomogeneity gate switches off.

What is **not** exact is invariance under a rigid translation by a fraction
of :math:`L`: the lattice is fixed in space, so the anchors are not carried
along with the molecule.  Translation by a lattice vector is exact; other
displacements change the energy smoothly.  The change is not small.  Measured
with unsaturated weights on N\ :sub:`2` (B3LYP density, level-2 grid), the
energy varies by :math:`5.8\times10^{-5}\,E_h` (0.04 kcal/mol) over one
lattice spacing, 3 % of the block's own contribution; hard cells gave
:math:`2.8\times10^{-4}\,E_h`.  (With every weight drawn at scale 1.5 the same
quantity measures :math:`10^{-10}`, because the downstream ``tanh`` saturates
and the energy stops responding to the message -- a regime in which no
artefact of this kind can be seen.)  The defect is intrinsic to any lattice
fixed in space, and removing it needs anchors that move with the density.
Until that exists, the exactly invariant atom-centred block
(``nonlocal_mode="attf"``) remains the default.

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


def _quadratic_bspline(offset: torch.Tensor) -> torch.Tensor:
    r"""Weights of the quadratic B-spline on the vertices ``-1, 0, +1``.

    ``offset`` is the position relative to the nearest vertex, in
    :math:`[-\tfrac12,\tfrac12]`.  The three weights are non-negative, sum to
    one, and are continuously differentiable as the nearest vertex changes,
    which is what makes the anchors :math:`C^1` in the grid positions.
    """

    return torch.stack(
        [0.5 * (0.5 - offset).pow(2), 0.75 - offset.pow(2), 0.5 * (0.5 + offset).pow(2)],
        dim=-1,
    )


def _birth_switch(charge: torch.Tensor, threshold: float) -> torch.Tensor:
    r""":math:`C^1` switch from 0 at ``threshold`` to 1 at ``2 threshold``.

    An anchor whose charge crosses the threshold must enter the energy
    continuously, or the functional jumps.  ``3t^2 - 2t^3`` has zero value and
    zero slope at ``t = 0`` and unit value and zero slope at ``t = 1``.
    """

    t = ((charge - threshold) / threshold).clamp(min=0.0, max=1.0)
    return t * t * (3.0 - 2.0 * t)


def density_anchors(
    rho: torch.Tensor,
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
    cell_size: float = 1.0,
    charge_threshold: float = 1.0e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return anchor positions ``[M, 3]`` and their effective charges ``[M]``.

    A pure functional of :math:`n`, continuously differentiable in the density
    and in the grid positions, and local: every anchor is built from the grid
    points within 1.5 lattice spacings of its vertex.

    Vertices receiving less than ``charge_threshold`` electrons are vacuum and
    are dropped; above it the charge is multiplied by a :math:`C^1` switch that
    reaches one at twice the threshold, so an anchor enters the energy
    smoothly.  The default, :math:`10^{-5}`, is lower than the :math:`10^{-4}`
    the hard cells used, because spreading each point over 27 vertices leaves
    more of them thinly charged: at :math:`10^{-4}` a hydrogen atom kept 99.4 %
    of its charge, at :math:`10^{-5}` 99.96 %.  The returned charge is the
    switched one.

    There is deliberately **no** cap on the number of anchors: any rule that
    keeps "the largest :math:`M`" ranks anchors globally and so breaks size
    consistency.
    """

    if rho.ndim != 1:
        raise ValueError("rho must be a 1-D tensor of grid values")
    if grid_positions.shape != (rho.shape[0], 3):
        raise ValueError("grid_positions must have shape [N, 3]")
    if quadrature_weights.shape != rho.shape:
        raise ValueError("quadrature_weights must match the density grid")
    if cell_size <= 0.0:
        raise ValueError("cell_size must be positive")

    dtype, device = rho.dtype, rho.device
    charge = (rho * quadrature_weights).clamp(min=0.0)
    scaled = grid_positions / cell_size
    nearest = torch.round(scaled.detach())
    weights = _quadratic_bspline(scaled - nearest)                       # [N, 3, 3]

    steps = torch.tensor([-1, 0, 1], device=device)
    ox, oy, oz = torch.meshgrid(steps, steps, steps, indexing="ij")
    offsets = torch.stack([ox.reshape(-1), oy.reshape(-1), oz.reshape(-1)], dim=-1)  # [27, 3]
    spline = (
        weights[:, 0, offsets[:, 0] + 1]
        * weights[:, 1, offsets[:, 1] + 1]
        * weights[:, 2, offsets[:, 2] + 1]
    )                                                                    # [N, 27]
    vertex = nearest.to(torch.int64).unsqueeze(1) + offsets.unsqueeze(0)  # [N, 27, 3]
    vertex = vertex.reshape(-1, 3)
    vertex = vertex - vertex.min(dim=0).values
    extent = vertex.max(dim=0).values + 1
    key = (vertex[:, 0] * extent[1] + vertex[:, 1]) * extent[2] + vertex[:, 2]
    _, inverse = torch.unique(key, return_inverse=True)
    n_vertices = int(inverse.max()) + 1 if inverse.numel() else 0

    share = (charge.unsqueeze(-1) * spline).reshape(-1)                  # [N * 27]
    vertex_charge = torch.zeros(n_vertices, dtype=dtype, device=device)
    vertex_charge = vertex_charge.index_add(0, inverse, share)
    moment = torch.zeros(n_vertices, 3, dtype=dtype, device=device)
    moment = moment.index_add(
        0, inverse,
        share.unsqueeze(-1) * grid_positions.unsqueeze(1).expand(-1, 27, -1).reshape(-1, 3),
    )

    keep = vertex_charge > charge_threshold
    if int(keep.sum()) == 0:
        return (torch.zeros(0, 3, dtype=dtype, device=device),
                torch.zeros(0, dtype=dtype, device=device))
    vertex_charge, moment = vertex_charge[keep], moment[keep]
    positions = moment / vertex_charge.unsqueeze(-1)
    return positions, vertex_charge * _birth_switch(vertex_charge, charge_threshold)


def _spatial_order(positions: torch.Tensor, cell: float) -> torch.Tensor:
    r"""A permutation putting nearby grid points next to each other.

    Points are sorted along a Morton (Z-order) curve through cells of side
    ``cell``, so a contiguous block of the permuted grid occupies a compact
    region and can be contracted against only the anchors near it.  Only the
    grouping depends on this order; the result does not.
    """

    cells = torch.floor(positions.detach() / cell).to(torch.int64)
    cells = (cells - cells.min(dim=0).values).clamp(max=(1 << 21) - 1)

    def spread(value: torch.Tensor) -> torch.Tensor:
        value = value & 0x1FFFFF
        value = (value | (value << 32)) & 0x1F00000000FFFF
        value = (value | (value << 16)) & 0x1F0000FF0000FF
        value = (value | (value << 8)) & 0x100F00F00F00F00F
        value = (value | (value << 4)) & 0x10C30C30C30C30C3
        value = (value | (value << 2)) & 0x1249249249249249
        return value

    key = spread(cells[:, 0]) | (spread(cells[:, 1]) << 1) | (spread(cells[:, 2]) << 2)
    return torch.argsort(key)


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
        width_range: tuple[float, float] = (0.15, 4.0),
        chunk_elements: int = 4_000_000,
        cache_elements: int = 250_000_000,
    ) -> None:
        super().__init__()
        if n_kernels < 1:
            raise ValueError("n_kernels must be positive")
        if not 0.0 < width_range[0] < width_range[1]:
            raise ValueError("width_range must satisfy 0 < low < high")
        self.cutoff = cutoff
        self.cell_size = cell_size
        self.chunk_elements = chunk_elements
        # Kernel blocks are kept for the return pass while their total size is
        # below this many elements (2 GB in float64), and recomputed beyond it.
        # Under autograd they are kept regardless, because backward needs them.
        self.cache_elements = cache_elements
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
            rho, grid_positions, quadrature_weights, cell_size=self.cell_size
        )
        if anchors.shape[0] == 0:
            return torch.zeros_like(h)

        widths = torch.exp(self.log_width).to(h.dtype)                     # [K]
        u = F.silu(self.down(h))                                           # [N, D]
        source = (rho * quadrature_weights).clamp(min=0.0).unsqueeze(-1) * u

        # Chunked over spatially compact blocks of grid points.
        #
        # The kernel is exactly zero beyond the cutoff, so a block needs only the
        # anchors within `cutoff` of its bounding box.  Restricting to them is
        # exact, keeps the cost O(N M_local) with M_local set by the cutoff
        # volume rather than by the system, and bounds the working set.  It is
        # what makes removing the old 512-anchor cap affordable.  The Morton
        # order makes contiguous blocks compact; it changes only the grouping.
        n_grid, n_anchors = h.shape[0], anchors.shape[0]
        chunk = max(1, int(self.chunk_elements // max(n_anchors * self.n_kernels, 1)))
        order = _spatial_order(grid_positions, self.cutoff)
        fixed_anchors = anchors.detach()
        cached = 0
        pieces = []
        inward = torch.zeros(
            self.n_kernels, n_anchors, self.latent_dim, dtype=h.dtype, device=h.device
        )

        def kernel(points: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
            distance = torch.cdist(grid_positions[points], anchors[near])
            return torch.exp(-distance.unsqueeze(-1).pow(2) * widths) * quintic_cutoff(
                distance, self.cutoff
            ).unsqueeze(-1)                                                # [n, m, K]

        for start in range(0, n_grid, chunk):
            points = order[start:start + chunk]
            box = grid_positions[points].detach()
            gap = (fixed_anchors - box.max(dim=0).values).clamp(min=0.0) + (
                box.min(dim=0).values - fixed_anchors
            ).clamp(min=0.0)
            near = torch.nonzero(torch.linalg.norm(gap, dim=-1) <= self.cutoff).squeeze(-1)
            if near.numel() == 0:
                pieces.append((points, near, None))
                continue
            block = kernel(points, near)
            inward = inward.index_add(
                1, near, torch.einsum("nmk,nd->kmd", block, source[points])
            )
            keep = torch.is_grad_enabled() or cached + block.numel() <= self.cache_elements
            cached += block.numel() if keep else 0
            pieces.append((points, near, block if keep else None))

        weighted = charges.unsqueeze(0).unsqueeze(-1) * inward             # [K, M, D]
        returned = []
        for points, near, block in pieces:
            if near.numel() == 0:
                returned.append(torch.zeros(
                    points.shape[0], self.n_kernels, self.latent_dim,
                    dtype=h.dtype, device=h.device,
                ))
                continue
            if block is None:
                block = kernel(points, near)
            returned.append(torch.einsum("nmk,kmd->nkd", block, weighted[:, near]))
        # The blocks partition `order` contiguously, so one scatter restores
        # the original grid order.
        outward = torch.zeros(
            n_grid, self.n_kernels, self.latent_dim, dtype=h.dtype, device=h.device
        ).index_copy(0, order, torch.cat(returned, dim=0))

        message = self.mix(outward.reshape(n_grid, self.n_kernels * self.latent_dim))
        return self.up(F.silu(message)) * damping.unsqueeze(-1)
