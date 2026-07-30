"""Physical Coulomb quadrature operators.

The continuum Coulomb interaction is always ``1 / |r-r'|``.  A point
quadrature needs a finite prescription only for its diagonal cell.  We use the
exact double-cell average for a uniform sphere with the same volume as the
quadrature weight; this is a numerical quadrature rule, not a softened
interaction.
"""

from __future__ import annotations

import torch

from .constants import PI


def _validate_grid(grid_positions: torch.Tensor, quadrature_weights: torch.Tensor) -> None:
    if grid_positions.ndim != 2 or grid_positions.shape[-1] != 3:
        raise ValueError("grid_positions must have shape [n_grid, 3]")
    if quadrature_weights.ndim != 1 or quadrature_weights.shape[0] != grid_positions.shape[0]:
        raise ValueError("quadrature_weights must have shape [n_grid]")
    if torch.any(~torch.isfinite(quadrature_weights)) or torch.any(quadrature_weights <= 0.0):
        raise ValueError("physical Coulomb quadrature requires strictly positive finite weights")


def cell_averaged_coulomb_diagonal(quadrature_weights: torch.Tensor) -> torch.Tensor:
    """Return the physical Coulomb self-cell average for each grid weight.

    Associate quadrature point ``i`` with a sphere of volume ``w_i`` and radius
    ``R_i=(3 w_i / 4 pi)^(1/3)``.  For two unit-normalized uniform charges in
    this sphere,

    ``(1 / w_i**2) int_{V_i} int_{V_i} dr dr' / |r-r'| = 6 / (5 R_i)``.

    This is the exact Coulomb cell integral for that volume-equivalent sphere.
    It replaces the nonphysical ``1 / sqrt(r**2 + a**2)`` regularization.
    """

    if quadrature_weights.ndim != 1:
        raise ValueError("quadrature_weights must be one-dimensional")
    if torch.any(~torch.isfinite(quadrature_weights)) or torch.any(quadrature_weights <= 0.0):
        raise ValueError("cell averages require strictly positive finite weights")
    radius = (3.0 * quadrature_weights / (4.0 * PI)).pow(1.0 / 3.0)
    return 6.0 / (5.0 * radius)


def physical_coulomb_kernel(
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
) -> torch.Tensor:
    """Materialize the physical cell-integrated Coulomb quadrature kernel."""

    _validate_grid(grid_positions, quadrature_weights)
    distances = torch.cdist(grid_positions, grid_positions)
    diagonal = torch.eye(distances.shape[0], dtype=torch.bool, device=distances.device)
    kernel = torch.zeros_like(distances)
    kernel[~diagonal] = torch.reciprocal(distances[~diagonal])
    kernel.diagonal().copy_(cell_averaged_coulomb_diagonal(quadrature_weights))
    return kernel


class PhysicalCoulombOperator:
    """Matrix-free physical Coulomb contractions on a positive quadrature grid.

    ``bilinear(source_mass, target_mass)`` evaluates
    ``sum_ij source_i K_ij target_j``.  The inputs are integrated charge masses,
    not point densities.  The direct implementation is exact for the selected
    cell-integrated quadrature and has ``O(BN)`` memory for chunk size ``B``.
    """

    def __init__(
        self,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        chunk_size: int = 512,
    ) -> None:
        _validate_grid(grid_positions, quadrature_weights)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.grid_positions = grid_positions
        self.quadrature_weights = quadrature_weights
        self.chunk_size = chunk_size
        self._diagonal = cell_averaged_coulomb_diagonal(quadrature_weights)

    @property
    def n_grid(self) -> int:
        return int(self.grid_positions.shape[0])

    def bilinear(self, source_mass: torch.Tensor, target_mass: torch.Tensor) -> torch.Tensor:
        """Evaluate a physical Coulomb bilinear form without storing ``N^2`` data."""

        if source_mass.shape != (self.n_grid,) or target_mass.shape != (self.n_grid,):
            raise ValueError("source_mass and target_mass must have shape [n_grid]")
        result = torch.zeros((), dtype=source_mass.dtype, device=source_mass.device)
        for start in range(0, self.n_grid, self.chunk_size):
            stop = min(start + self.chunk_size, self.n_grid)
            distances = torch.cdist(self.grid_positions[start:stop], self.grid_positions)
            kernel = torch.zeros_like(distances)
            nonzero = distances > 0.0
            kernel[nonzero] = torch.reciprocal(distances[nonzero])
            local_rows = torch.arange(stop - start, device=distances.device)
            kernel[local_rows, start + local_rows] = self._diagonal[start:stop]
            potential = kernel @ target_mass
            result = result + torch.sum(source_mass[start:stop] * potential)
        return result

    def hartree(self, mass: torch.Tensor) -> torch.Tensor:
        """Return ``1/2 mass^T K mass`` for the physical quadrature operator."""

        return 0.5 * self.bilinear(mass, mass)

    def low_rank_bilinear(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        subtract_diagonal: bool = False,
    ) -> torch.Tensor:
        r"""Contract matching columns of two low-rank integrated-mass factors.

        For ``left=[N,R]`` and ``right=[N,R]`` this returns
        ``sum_p left[:,p]^T K right[:,p]`` without forming either a pair tensor
        or a Coulomb matrix.

        ``subtract_diagonal`` removes the ``i = j`` term
        ``sum_i (sum_p L_ip R_ip) K_ii``.  **Same-spin blocks must set it.**
        The same-spin transport kernel is defined with a vanishing diagonal,

        ``K^{sigma sigma}(i,j) = (1 - delta_ij) sum_p Phi_ip Phi_jp``,

        which is the finite-grid Pauli on-top condition ``Gamma_{i sigma, i
        sigma} = 0``.  The Sinkhorn scaling already respects that; contracting
        the resulting factors against the full Coulomb kernel would silently put
        the diagonal back, weighted by the largest kernel entry
        ``K_ii = 6/(5 R_i)``.
        """

        if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
            raise ValueError("left and right must have matching shape [n_grid, rank]")
        if left.shape[0] != self.n_grid:
            raise ValueError("low-rank factors have inconsistent grid size")
        result = torch.zeros((), dtype=left.dtype, device=left.device)
        for start in range(0, self.n_grid, self.chunk_size):
            stop = min(start + self.chunk_size, self.n_grid)
            distances = torch.cdist(self.grid_positions[start:stop], self.grid_positions)
            kernel = torch.zeros_like(distances)
            nonzero = distances > 0.0
            kernel[nonzero] = torch.reciprocal(distances[nonzero])
            local_rows = torch.arange(stop - start, device=distances.device)
            kernel[local_rows, start + local_rows] = self._diagonal[start:stop]
            potential = kernel @ right
            result = result + torch.sum(left[start:stop] * potential)
        if subtract_diagonal:
            result = result - torch.sum(torch.sum(left * right, dim=-1) * self._diagonal)
        return result
