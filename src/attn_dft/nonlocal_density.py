r"""Density attention: an exact, local, quadrature-consistent two-point block.

The object
----------
A nonlocal density functional needs information carried between points.  The
form shared by VV10 and the van der Waals density functionals is a two-point
integral over the density.  This block evaluates one, with attention weights:

.. math::

    \mathbf o^{h}(\mathbf r)=
    \frac{\displaystyle\int n(\mathbf r')\,f(u^2)\,
          e^{\mathbf q^h(\mathbf r)\cdot\mathbf k^h(\mathbf r')/\sqrt d
             -\gamma_h u^2}\,\mathbf v^h(\mathbf r')\,d\mathbf r'}
         {\displaystyle\varepsilon+\int n(\mathbf r')\,f(u^2)\,
          e^{\mathbf q^h(\mathbf r)\cdot\mathbf k^h(\mathbf r')/\sqrt d
             -\gamma_h u^2}\,d\mathbf r'},
    \qquad u=\lvert\mathbf r-\mathbf r'\rvert ,

for heads :math:`h=1\ldots H`, with queries, keys and values linear in the
local embedding, a learned width :math:`\gamma_h>0` per head, and the envelope

.. math::  f(u^2)=\left(1-u^2/r_c^2\right)^3\ \ (u<r_c),\qquad 0\ \ (u\ge r_c).

On the quadrature grid :math:`\int d\mathbf r'\,n(\mathbf r')\,F(\mathbf r')
\to\sum_jw_jn_jF(\mathbf r_j)`, so the attention weights are

.. math::

    A^h_{ij}=\mu_j\,f(u_{ij}^2)\,
    \exp\!\left(\mathbf q^h_i\cdot\mathbf k^h_j/\sqrt d-\gamma_hu_{ij}^2\right),
    \qquad \mu_j=w_jn_j ,

the number of electrons in cell :math:`j` times a learned affinity, and
:math:`\mathbf o^h_i=\sum_jA^h_{ij}\mathbf v^h_j/(\varepsilon+\sum_jA^h_{ij})`.

Properties, each exact rather than approximate
----------------------------------------------
``translation and rotation invariance``
    Only distances :math:`u_{ij}` and rotation-invariant scalar features enter,
    so a rigid motion of the density and its grid leaves every weight and every
    output unchanged, to rounding.  This is the property the previous
    construction lacked: it factored the kernel through anchors on a lattice
    fixed in space, so a rigid translation by a fraction of the lattice spacing
    changed the energy (measured 5.8e-5 Eh, 0.04 kcal/mol, on N2).  No
    anchoring on a fixed lattice can avoid that; evaluating the integral itself
    does.
``size consistency``
    :math:`f` vanishes identically beyond :math:`r_c` and nothing is ranked or
    selected globally, so two fragments further apart than :math:`r_c` exchange
    nothing, for any number of grid points.
``a functional of the density, convergent in the grid``
    The weights carry the quadrature measure :math:`w_j`, so the sums are
    quadratures of the continuum integrals above and converge as the grid is
    refined.  A softmax over raw grid points, without :math:`w_j`, has no
    continuum limit at all -- refining the grid near a nucleus would reweight
    that region -- which is one reason grid-wide softmax attention was removed
    from earlier versions; the other is that a softmax over the whole grid is not
    size consistent.
``smoothness``
    :math:`f` is a polynomial in :math:`u^2` whose value and first two
    derivatives vanish at :math:`r_c`, so the energy is :math:`C^2` in the grid
    positions and the density.  Writing everything in :math:`u^2` also avoids the
    :math:`\sqrt{u^2}` singularity of a distance at :math:`u=0`, which the
    self-pair always hits.
``vacuum``
    :math:`\varepsilon` (in electrons) acts as an attention sink with value
    zero: where the neighbourhood holds far fewer than :math:`\varepsilon`
    electrons the output goes smoothly to zero, and where it holds many the
    output is a normalized, intensive average.
``no nuclear information``
    Nuclear positions never enter, so the functional applies unchanged to
    jellium, model systems and effective-core potentials.

What is not claimed
-------------------
The block is not covariant under uniform coordinate scaling: :math:`r_c` and
:math:`\gamma_h` are lengths in bohr.  It therefore feeds the correlation branch
only, exactly as the atom-centred block does; see
:class:`~attn_dft.radial_hole.LocalRadialHoleTransport`.  A softmax over
physical space is also not new as an idea.  Kulaev et al. applied softmax
self-attention between grid points with the weights scaled by a function of
their distance (AI4X 2025, Eq. (3), https://openreview.net/forum?id=WCKeq3QW3k),
and wrote the nonlocal operator as a quadrature-weighted, distance-gated sum
over the grid (AI4X 2026, Eq. (2), https://openreview.net/forum?id=mC818000qd).
Treating attention as a quadrature of an integral operator is also not new:
it is the view of the neural-operator literature (Kovachki et al., JMLR 24, 89
(2023); Cao, NeurIPS 2021).  What is specific here is the combination that
makes it a legitimate piece of an exchange--correlation functional:
  * each cell is weighted by its electron count, :math:`\mu_j = w_j n_j`, not by
    its volume alone;
  * the distance enters the logit, so the kernel is a positive Gaussian times
    a compact envelope, rather than a factor applied after the softmax;
  * the support is compact in :math:`|\mathbf r_i-\mathbf r_j|` itself, so
    neighbours are found without grouping points by atom and the block needs
    no nuclear positions;
  * the sink.

Cost
----
:math:`O(N N_c)` with :math:`N_c` the grid points within :math:`r_c`: quadratic
for molecules smaller than :math:`r_c`, linear beyond.  Points are processed in
spatially compact blocks (Morton order) against only the keys within reach,
which is exact because :math:`f` vanishes beyond :math:`r_c`.  Under autograd
each block is checkpointed, so memory stays :math:`O(\text{block}\times N_c)`
rather than :math:`O(N N_c)`.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .constants import PI


def _spatial_order(positions: torch.Tensor, cell: float) -> torch.Tensor:
    r"""A permutation putting nearby grid points next to each other.

    Points are sorted along a Morton (Z-order) curve through cells of side
    ``cell``, so a contiguous block of the permuted grid occupies a compact
    region and needs only the keys within reach of it.  Only the grouping
    depends on this order; the result does not.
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


def envelope(squared_distance: torch.Tensor, cutoff: float) -> torch.Tensor:
    r"""``(1 - u^2/r_c^2)^3`` inside the cutoff, zero outside.

    A polynomial in :math:`u^2`: its value and first two derivatives vanish at
    :math:`u=r_c`, so it is :math:`C^2` there, and it is smooth at :math:`u=0`
    with no square root.
    """

    x = (1.0 - squared_distance / cutoff**2).clamp(min=0.0)
    return x * x * x


class DensityAttentionBlock(nn.Module):
    r"""Local multi-head attention over the electrons near each grid point.

    See the module docstring for the definition and its exact properties.  The
    output projection is zero-initialized, so an untrained block returns zero
    and the host functional is unchanged until training moves it.
    """

    def __init__(
        self,
        embedding_dim: int,
        n_heads: int = 4,
        head_dim: int = 8,
        cutoff: float = 4.0,
        width_range: tuple[float, float] = (0.05, 2.0),
        sink: float = 1.0e-6,
        chunk_elements: int = 32_000_000,
    ) -> None:
        super().__init__()
        if n_heads < 1 or head_dim < 1:
            raise ValueError("n_heads and head_dim must be positive")
        if not 0.0 < width_range[0] < width_range[1]:
            raise ValueError("width_range must satisfy 0 < low < high")
        if cutoff <= 0.0 or sink <= 0.0:
            raise ValueError("cutoff and sink must be positive")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.cutoff = cutoff
        self.sink = sink
        self.chunk_elements = chunk_elements
        width = n_heads * head_dim
        self.query = nn.Linear(embedding_dim, width, bias=False)
        self.key = nn.Linear(embedding_dim, width, bias=False)
        self.value = nn.Linear(embedding_dim, width)
        self.out = nn.Linear(width, embedding_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # gamma_h = exp(log_width_h) > 0, geometrically spaced at initialization
        # so the heads start at different ranges (u_1/2 from ~0.6 to ~3.7 bohr)
        self.log_width = nn.Parameter(
            torch.linspace(math.log(width_range[0]), math.log(width_range[1]), n_heads)
        )
        self.log_reference_length = nn.Parameter(torch.zeros(()))

    def dimensionless_damping(self, invariants: dict[str, torch.Tensor]) -> torch.Tensor:
        r"""``1/(1 + (k_F L)^2)``, as in the atom-centred block."""

        kf = (3.0 * PI**2 * torch.clamp(invariants["rho"], min=0.0)).pow(1.0 / 3.0)
        length = torch.exp(self.log_reference_length)
        return torch.reciprocal(1.0 + (kf * length).pow(2))

    # ------------------------------------------------------------------
    def _attend(
        self,
        query: torch.Tensor,        # [n, H, d]
        query_positions: torch.Tensor,  # [n, 3]
        key: torch.Tensor,          # [m, H, d]
        value: torch.Tensor,        # [m, H, d]
        key_positions: torch.Tensor,    # [m, 3]
        measure: torch.Tensor,      # [m]
        widths: torch.Tensor,       # [H]
    ) -> torch.Tensor:
        r"""Attention of a block of queries over the keys within reach of it.

        The distance term is folded into the dot product.  With positions
        measured from the block's own centroid :math:`\mathbf c` (which moves
        with the molecule, so nothing here depends on the origin),
        :math:`\mathbf a=\mathbf r_i-\mathbf c`, :math:`\mathbf b=\mathbf r_j-\mathbf c`,

        .. math::

            \frac{\mathbf q\cdot\mathbf k}{\sqrt d}-\gamma u^2
            =\tilde{\mathbf q}\cdot\tilde{\mathbf k},\quad
            \tilde{\mathbf q}=\Big[\tfrac{\mathbf q}{\sqrt d},\,2\gamma\mathbf a,\,
                 -\gamma|\mathbf a|^2,\,1\Big],\quad
            \tilde{\mathbf k}=\Big[\mathbf k,\,\mathbf b,\,1,\,-\gamma|\mathbf b|^2\Big],

        an identity, so every logit is one matrix product.  Centring keeps the
        cancellation in :math:`|\mathbf a|^2+|\mathbf b|^2-2\mathbf a\cdot\mathbf b`
        at the 1e-13 level for molecular extents.  This replaced explicit
        coordinate differences and a separate subtraction of
        :math:`\gamma u^2`, which together took a third of the block's time.
        """

        n, heads, _ = query.shape
        m = key.shape[0]
        centre = query_positions.detach().mean(dim=0)
        a = query_positions - centre                                         # [n, 3]
        b = key_positions - centre                                           # [m, 3]
        a2, b2 = a.pow(2).sum(-1), b.pow(2).sum(-1)
        squared = (a2.unsqueeze(1) + b2.unsqueeze(0) - 2.0 * a @ b.T).clamp(min=0.0)
        support = envelope(squared, self.cutoff) * measure.unsqueeze(0)      # [n, m]

        gamma = widths.view(1, heads, 1)
        ones_q = torch.ones(n, heads, 1, dtype=query.dtype, device=query.device)
        ones_k = torch.ones(m, heads, 1, dtype=key.dtype, device=key.device)
        q_aug = torch.cat([
            query / math.sqrt(self.head_dim),
            2.0 * gamma * a.unsqueeze(1),
            -gamma * a2.view(n, 1, 1),
            ones_q,
        ], dim=-1)                                                           # [n, H, d+5]
        k_aug = torch.cat([
            key,
            b.unsqueeze(1).expand(m, heads, 3),
            ones_k,
            -gamma * b2.view(m, 1, 1),
        ], dim=-1)                                                           # [m, H, d+5]
        logits = torch.matmul(q_aug.transpose(0, 1), k_aug.permute(1, 2, 0)).transpose(0, 1)
        # Stabilizer.  It cancels between numerator and denominator, so it can
        # be detached; clamping it at zero keeps the sink term finite.
        shift = logits.detach().amax(dim=-1, keepdim=True).clamp(min=0.0)
        weights = support.unsqueeze(1) * torch.exp(logits - shift)          # [n, H, m]
        numerator = torch.matmul(weights.transpose(0, 1), value.transpose(0, 1)).transpose(0, 1)
        denominator = self.sink * torch.exp(-shift) + weights.sum(-1, keepdim=True)
        return numerator / denominator                                       # [n, H, d]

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
        n_grid = h.shape[0]
        measure = (rho * quadrature_weights).clamp(min=0.0)
        if not bool((measure > 0.0).any()):
            return torch.zeros_like(h)

        shape = (n_grid, self.n_heads, self.head_dim)
        query = self.query(h).view(shape)
        key = self.key(h).view(shape)
        value = self.value(h).view(shape)
        widths = torch.exp(self.log_width).to(h.dtype)

        # Every point is a key.  A key with no electrons has zero weight, but
        # dropping it would also drop its contribution to dE/dn at that point,
        # which the potential needs.
        fixed_keys = grid_positions.detach()

        order = _spatial_order(grid_positions, self.cutoff)
        # Working set per query: logits and weights for each head plus the
        # squared distance and support, per key.  chunk_elements bounds the
        # block, 32M elements ~ 256 MB in float64.
        per_query = max(1, n_grid * (2 * self.n_heads + 2))
        chunk = max(1, int(self.chunk_elements // per_query))
        outputs = []
        for start in range(0, n_grid, chunk):
            points = order[start:start + chunk]
            box = grid_positions[points].detach()
            gap = (fixed_keys - box.max(dim=0).values).clamp(min=0.0) + (
                box.min(dim=0).values - fixed_keys
            ).clamp(min=0.0)
            near = torch.nonzero(gap.pow(2).sum(-1) < self.cutoff**2).squeeze(-1)
            if near.numel() == 0:
                outputs.append(torch.zeros(points.shape[0], self.n_heads, self.head_dim,
                                           dtype=h.dtype, device=h.device))
                continue
            keys = near
            arguments = (
                query[points], grid_positions[points],
                key[keys], value[keys], grid_positions[keys], measure[keys], widths,
            )
            if torch.is_grad_enabled():
                # Recomputed in backward: memory O(block x N_c), not O(N x N_c).
                outputs.append(checkpoint(self._attend, *arguments, use_reentrant=False))
            else:
                outputs.append(self._attend(*arguments))
        attended = torch.zeros(shape, dtype=h.dtype, device=h.device).index_copy(
            0, order, torch.cat(outputs, dim=0)
        )
        message = self.out(attended.reshape(n_grid, self.n_heads * self.head_dim))
        return message * damping.unsqueeze(-1)
