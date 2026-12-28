r"""The one-particle density matrix averaged over the length of the exchange hole.

A nonlocal input of :class:`~attn_dft.bounded_mgga.BoundedMetaGGA`.  For each spin

.. math::

    \gamma^{\rm av}_\sigma(\mathbf r)=\int\gamma_\sigma(\mathbf r,\mathbf r')\,
        G_{p}(\mathbf r-\mathbf r')\,d^3r',\qquad
    G_p(\mathbf u)=(p/\pi)^{3/2}e^{-pu^2},\qquad p=\tfrac12k_{F\sigma}(\mathbf r)^2,

a Gaussian of width :math:`1/k_{F\sigma}`, with
:math:`k_{F\sigma}=(6\pi^2n_\sigma)^{1/3}`.  The ratio
:math:`Q_\sigma=\gamma^{\rm av}_\sigma/n_\sigma` does not change under uniform scaling of the
coordinates, and in a uniform gas it is the constant :data:`UNIFORM_RATIO`.

It is linear in the density matrix, with no integrals over pairs of electrons, so it is not
exact exchange.  In a Gaussian basis the average acts on one basis function,

.. math::

    \gamma^{\rm av}_\sigma(\mathbf r)=\sum_{\mu\nu}D^\sigma_{\mu\nu}\,
        \chi_\mu(\mathbf r)\,\bar\chi_\nu(\mathbf r;p(\mathbf r)),\qquad
    \overline{r^lY_{lm}e^{-ar^2}}=\Bigl(\frac p{a+p}\Bigr)^{l+3/2}
        r^lY_{lm}\,e^{-\frac{ap}{a+p}r^2},

which is again a Gaussian and costs as much as the function itself, although :math:`p`
changes from point to point (:class:`AveragedBasis`).
"""

from __future__ import annotations

from typing import Any

import torch

from .constants import PI

#: :math:`Q` of the uniform gas, :math:`3\int_0^1k^2e^{-k^2/2}dk`.
UNIFORM_RATIO = 3.0 * ((PI / 2.0) ** 0.5 * torch.erf(torch.tensor(0.5, dtype=torch.float64).sqrt()).item()
                       - 2.718281828459045**-0.5)
#: :math:`d\ln p/d\ln n_\sigma`.
WIDTH_POWER = 2.0 / 3.0
#: Spin densities below this give no average; no functional sees them.
SMALLEST_DENSITY = 1.0e-10
#: Exponent beyond which a basis function is taken as zero at a point.
CUTOFF = 32.0


def width_exponent(rho_sigma: Any) -> Any:
    r""":math:`p=\frac12(6\pi^2n_\sigma)^{2/3}` of a spin density (array or tensor)."""

    return 0.5 * (6.0 * PI**2 * rho_sigma) ** (2.0 / 3.0)


class AveragedBasis:
    r"""Basis functions of a PySCF molecule, averaged with a Gaussian of any width at each point.

    ``basis(points, p)`` returns :math:`\bar\chi_\nu` and :math:`\partial\bar\chi_\nu/\partial\ln p`,
    ``[points, nao]`` each, in the order of ``mol.ao_labels()``.  Real spherical functions
    without effective core potentials.
    """

    def __init__(self, mol: Any) -> None:
        import numpy as np
        from pyscf import gto

        if mol.cart:
            raise NotImplementedError("the averages need spherical basis functions")
        self.nao = int(mol.nao)
        self.centers = torch.as_tensor(np.array(mol.atom_coords()), dtype=torch.float64)
        offsets = mol.ao_loc_nr()
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for shell, row in enumerate(mol._bas):
            groups.setdefault((int(row[5]), int(row[6])), []).append((shell, int(row[0])))
        #: Shells with the same radial functions: l, exponents, coefficients, atoms, columns.
        self.groups = []
        for (at_exponent, at_coefficient), members in groups.items():
            _, l, primitives, contracted = (int(x) for x in mol._bas[members[0][0]][:4])
            exponents = torch.tensor(mol._env[at_exponent : at_exponent + primitives])
            coefficients = torch.tensor(
                mol._env[at_coefficient : at_coefficient + primitives * contracted]
            ).reshape(contracted, primitives)
            atoms = torch.tensor([atom for _, atom in members])
            first = torch.tensor([int(offsets[shell]) for shell, _ in members])
            columns = first[:, None] + torch.arange(contracted * (2 * l + 1))
            self.groups.append((l, exponents, coefficients, atoms, columns))
        self.angular = {}
        for l in {group[0] for group in self.groups}:
            if l < 2:
                # PySCF orders p functions as x, y, z and normalizes s and p apart
                self.angular[l] = ((2 * l + 1) / (4.0 * PI)) ** 0.5
            else:
                powers = [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]
                self.angular[l] = powers, torch.tensor(gto.mole.cart2sph(l, normalized="sp"))

    def _harmonics(self, l: int, x: torch.Tensor) -> torch.Tensor:
        """``[atoms, 2l+1, points]`` from the displacements ``[atoms, 3, points]``."""

        if l == 0:
            return torch.full((len(x), 1, x.shape[2]), self.angular[0], dtype=torch.float64)
        if l == 1:
            return self.angular[1] * x
        powers, transform = self.angular[l]
        power = [torch.ones_like(x)]
        for _ in range(l):
            power.append(power[-1] * x)
        monomials = torch.stack([power[i][:, 0] * power[j][:, 1] * power[k][:, 2] for i, j, k in powers], dim=1)
        return transform.T @ monomials

    def __call__(self, points: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(points)
        value = torch.zeros(self.nao, count, dtype=torch.float64)
        slope = torch.zeros(self.nao, count, dtype=torch.float64)
        if not count:
            return value.T, slope.T
        shift = points.T[None, :, :] - self.centers[:, :, None]
        square = shift.pow(2).sum(dim=1)
        nearest, widest = square.amin(dim=1), float(p.min())
        harmonics: dict[int, torch.Tensor] = {}
        for l, exponents, coefficients, atoms, columns in self.groups:
            least = float(exponents.min())
            near = least * widest / (least + widest) * nearest[atoms] < CUTOFF
            if not bool(near.any()):
                continue
            atoms, columns = atoms[near], columns[near].reshape(-1)
            if l not in harmonics:
                harmonics[l] = self._harmonics(l, shift)
            share = p / (exponents[:, None] + p)  # [primitives, points]
            weight = share * share.sqrt()
            for _ in range(l):
                weight = weight * share
            reach = (exponents[:, None] * share)[None] * square[atoms][:, None, :]
            each = torch.exp(-reach).mul_(weight)
            change = (reach.neg_().add_(l + 1.5)).mul_(each).mul_(1.0 - share)
            angular = harmonics[l][atoms][:, None]
            value[columns] = ((coefficients @ each)[:, :, None] * angular).reshape(-1, count)
            slope[columns] = ((coefficients @ change)[:, :, None] * angular).reshape(-1, count)
        return value.T, slope.T


def spin_average(
    averaged: AveragedBasis, points: Any, rho_sigma: Any, value: Any, occupied: Any
) -> tuple[Any, Any, Any, Any]:
    r""":math:`\gamma^{\rm av}_\sigma`, its total derivative by :math:`n_\sigma` through the width, and
    the averaged basis with that derivative.

    NumPy arrays: ``rho_sigma`` ``[N]``, the occupied orbitals ``occupied`` ``[nao, i]`` and
    their values ``value`` ``[N, i]`` at the points.  Points under :data:`SMALLEST_DENSITY`
    get the width of that density.
    """

    import numpy as np

    rho = np.maximum(rho_sigma, SMALLEST_DENSITY)
    basis, slope = averaged(torch.as_tensor(np.ascontiguousarray(points), dtype=torch.float64),
                            torch.as_tensor(width_exponent(rho), dtype=torch.float64))
    basis, slope = basis.numpy(), slope.numpy()
    gamma = np.einsum("pi,pi->p", value, basis @ occupied)
    by_width = np.einsum("pi,pi->p", value, slope @ occupied) * WIDTH_POWER / rho
    return gamma, by_width, basis, slope


def occupied_orbitals(dm: Any) -> list[Any]:
    """Orbitals :math:`c_i` with :math:`D=\\sum_ic_ic_i^T` for each spin of a density matrix.

    One entry, for either spin, if ``dm`` is that of a closed shell.  Uses the orbitals PySCF
    attaches to its density matrices; without them ``dm`` must be positive.
    """

    import numpy as np

    restricted = np.ndim(dm) == 2
    share = 0.5 if restricted else 1.0
    if getattr(dm, "mo_coeff", None) is not None:
        coefficients, occupation = np.asarray(dm.mo_coeff), np.asarray(dm.mo_occ)
        pairs = [(coefficients, occupation)] if restricted else list(zip(coefficients, occupation))
        return [c[:, f > 0.0] * np.sqrt(share * f[f > 0.0]) for c, f in pairs]
    found = []
    for matrix in [np.asarray(dm)] if restricted else np.asarray(dm):
        values, vectors = np.linalg.eigh(share * matrix)
        size = np.abs(values).max(initial=0.0)
        if values.min(initial=0.0) < -1.0e-8 * max(size, 1.0):
            raise ValueError("the averaged density matrix needs a positive density matrix")
        keep = values > 1.0e-14 * size
        found.append(vectors[:, keep] * np.sqrt(values[keep]))
    return found


def averaged_numint(model: torch.nn.Module) -> Any:
    r"""A PySCF ``NumInt`` that evaluates ``model`` with its averaged density matrix.

    PySCF hands a functional the density, its gradient and :math:`\tau`.  The average also
    changes the potential, by a term that is not a multiplication,

    .. math::

        V_{\mu\nu}\mathrel{+}=\int\tfrac12\frac{\partial e_{\rm xc}}{\partial\gamma^{\rm av}_\sigma}
            \bigl(\chi_\mu\bar\chi_\nu+\bar\chi_\mu\chi_\nu\bigr)\,d^3r,

    and through :math:`p(n_\sigma)` the derivative by the density.  So this class forms the
    energy and the matrices itself.  Energies and potentials only, no second derivatives.
    """

    import numpy as np
    from pyscf import dft

    class AveragedNumInt(dft.numint.NumInt):
        def __init__(self) -> None:
            super().__init__()
            self.eval_xc_eff = self._refuse
            self._basis: tuple[Any, AveragedBasis] | None = None

        @staticmethod
        def _refuse(*args: Any, **kwargs: Any) -> None:
            raise NotImplementedError("this functional gives energies and potentials only")

        def _integrate(self, mol: Any, grids: Any, dm: Any, max_memory: float) -> tuple:
            orbitals = occupied_orbitals(dm)
            restricted = np.ndim(dm) == 2
            if self._basis is None or self._basis[0] is not mol:
                self._basis = mol, AveragedBasis(mol)
            averaged = self._basis[1]
            electrons, energy = np.zeros(2), 0.0
            matrices = np.zeros((len(orbitals), mol.nao, mol.nao))
            for ao, _, weights, points in self.block_loop(mol, grids, mol.nao, 1, max_memory=max_memory):
                densities = []
                for c in orbitals:
                    value = ao[:4] @ c
                    densities.append((value, np.concatenate((
                        np.einsum("pi,pi->p", value[0], value[0])[None],
                        2.0 * np.einsum("pi,xpi->xp", value[0], value[1:]),
                        0.5 * np.einsum("xpi,xpi->p", value[1:], value[1:])[None],
                    ))))
                total = sum(rho[0] for _, rho in densities) * (2.0 if restricted else 1.0)
                used = np.flatnonzero(total > SMALLEST_DENSITY)
                if not len(used):
                    continue
                ao, weights, points = ao[:4, used], weights[used], points[used]
                parts, fields = [], []
                for (value, rho), c in zip(densities, orbitals):
                    gamma, by_width, basis, _ = spin_average(
                        averaged, points, rho[0, used], value[0][used], c)
                    parts.append((by_width, basis))
                    fields.append(np.concatenate((rho[:, used], gamma[None])))
                x = torch.tensor(np.stack(fields if not restricted else fields * 2), requires_grad=True)
                with torch.enable_grad():
                    density = model(
                        rho_up=x[0, 0], rho_down=x[1, 0], grad_rho_up=x[0, 1:4].T,
                        grad_rho_down=x[1, 1:4].T, tau_up=x[0, 4], tau_down=x[1, 4],
                        gamma_up=x[0, 5], gamma_down=x[1, 5],
                        quadrature_weights=torch.ones(len(used), dtype=torch.float64),
                    ).xc_energy_density
                    slope = torch.autograd.grad(density.sum(), x)[0].numpy()
                energy += float(density.detach().numpy() @ weights)
                electrons += np.array([f[0] @ weights for f in (fields if not restricted else fields * 2)])
                for s, (by_width, basis) in enumerate(parts):
                    v = slope[s] * weights
                    side = (0.5 * (v[0] + v[5] * by_width))[:, None] * ao[0] + (0.5 * v[5])[:, None] * basis
                    for k in (1, 2, 3):
                        side += v[k, :, None] * ao[k]
                        matrices[s] += ao[k].T @ (0.25 * v[4, :, None] * ao[k])
                    matrices[s] += ao[0].T @ side
            return electrons, energy, matrices + matrices.transpose(0, 2, 1)

        def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
            electrons, energy, matrices = self._integrate(mol, grids, dms, max_memory)
            return electrons.sum(), energy, matrices[0]

        def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
            return self._integrate(mol, grids, dms, max_memory)

    return AveragedNumInt()
