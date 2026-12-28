r"""Staged objectives for constraint, frozen-density, and SCF supervision.

Stage 1 rewrite
---------------
The previous analytic stage built two cases on **eight collinear points**
spanning 2.4 bohr:

* a "one electron" case whose target was evaluated with the same grid Coulomb
  operator the model uses, so the loss was identically zero and produced no
  gradient at all;
* a "uniform gas" case that was in fact a two-electron 1-D chain fitted to a
  thermodynamic-limit LSDA number;
* both passing ``grad_rho = 0`` while ``rho`` varied over the grid, which is not
  a density.

This module replaces them with genuine three-dimensional cases carrying
analytically known targets, and separates conditions that must be **fitted**
from conditions that the v4 architecture satisfies **exactly** and should
therefore only be **verified**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
from typing import Any

import torch

from .constants import PI
from .energy import spin_lda_xc_energy_density

#: Octahedral angular quadrature: exact for spherical harmonics through l = 3.
_OCTAHEDRON = (
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
)


@dataclass(frozen=True)
class AnalyticConditionCase:
    """An analytic density case with a known exact XC energy.

    ``role`` is ``"fit"`` for conditions the architecture does not satisfy by
    construction, and ``"verify"`` for conditions it does.  Training on a
    condition that is exact by construction wastes capacity and can only inject
    noise, so those are asserted rather than optimized.
    """

    kind: str
    inputs: dict[str, torch.Tensor]
    target_xc_energy: torch.Tensor
    role: str = "fit"
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelfConsistentTargets:
    """Optional reference observables for final self-consistent fitting.

    The public TAE25 labels provide only ``energy``.  Density and force fields
    are optional because they cannot be inferred from an energy-only dataset.
    """

    energy: torch.Tensor
    density: torch.Tensor | None = None
    forces: torch.Tensor | None = None


def _radial_quadrature(
    n_radial: int,
    scale: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Gauss-Legendre radial grid under ``r = a t/(1-t)``, ``t \in (0,1)``.

    The Jacobian is ``dr = a/(1-t)^2 dt``, so the spherical volume weight of
    shell ``i`` is ``4 pi r_i^2 a/(1-t_i)^2 g_i``.  For exponential densities
    this converges geometrically in ``n_radial``.
    """

    # Gauss-Legendre nodes on (0, 1) via the Golub-Welsch tridiagonal problem.
    index = torch.arange(1, n_radial, dtype=torch.float64)
    off = index / torch.sqrt(4.0 * index.pow(2) - 1.0)
    companion = torch.diag(off, 1) + torch.diag(off, -1)
    nodes, vectors = torch.linalg.eigh(companion)
    weights = 2.0 * vectors[0, :].pow(2)
    t = (0.5 * (nodes + 1.0)).to(dtype=dtype, device=device)
    gl = (0.5 * weights).to(dtype=dtype, device=device)
    radius = scale * t / (1.0 - t)
    jacobian = scale / (1.0 - t).pow(2)
    return radius, 4.0 * PI * radius.pow(2) * jacobian * gl


def _spherical_grid(
    radius: torch.Tensor,
    shell_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine a radial grid with the octahedral angular rule."""

    directions = torch.tensor(_OCTAHEDRON, dtype=radius.dtype, device=radius.device)
    positions = (radius.view(-1, 1, 1) * directions.view(1, -1, 3)).reshape(-1, 3)
    weights = (shell_weight.view(-1, 1) / len(_OCTAHEDRON)).expand(-1, len(_OCTAHEDRON))
    return positions, weights.reshape(-1)


def hydrogenic_one_electron_density(
    atomic_number: float,
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    r"""Exact hydrogenic 1s one-electron density on a spherical quadrature.

    .. math::

        n(r) = \frac{Z^3}{\pi}e^{-2Zr},\qquad
        |\nabla n| = 2Z n,\qquad
        \tau = \tau_W = \frac{|\nabla n|^2}{8n},

    so the iso-orbital indicator is ``alpha = 0`` exactly -- the correct
    signature of a single-orbital region.  Unlike the previous stage-1 case the
    gradient and kinetic energy density are *consistent* with the density.
    """

    device = torch.device(device)
    z = float(atomic_number)
    if z <= 0.0:
        raise ValueError("atomic_number must be positive")
    radius, shell_weight = _radial_quadrature(n_radial, 1.0 / z, dtype, device)
    positions, weights = _spherical_grid(radius, shell_weight)
    r = torch.linalg.norm(positions, dim=-1)
    rho = (z**3 / PI) * torch.exp(-2.0 * z * r)
    unit = positions / torch.clamp(r.unsqueeze(-1), min=1.0e-30)
    grad = -2.0 * z * rho.unsqueeze(-1) * unit
    # tau = tau_W = |grad n|^2/(8n) exactly for a single orbital.  Evaluate
    # it in closed form rather than as a ratio: with |grad n| = 2Zn the
    # ratio is 4Z^2 n^2/(8n) = Z^2 n/2, which needs no division and is
    # therefore exactly zero wherever the tail underflows to zero.  The
    # previous guard clamped at 1e-300, which is itself zero in float32,
    # so the ratio became 0/0 = NaN on the outermost points of the grid.
    tau = 0.5 * z**2 * rho
    zero = torch.zeros_like(grad)
    return {
        "rho_up": rho,
        "rho_down": torch.zeros_like(rho),
        "grad_rho_up": grad,
        "grad_rho_down": zero,
        "tau_up": tau,
        "tau_down": torch.zeros_like(tau),
        "grid_positions": positions,
        "quadrature_weights": weights,
    }


#: Two-electron singlets fitted jointly with fractional spin: (name, zeta, E_c).
#: The density is the doubly occupied hydrogenic 1s orbital of exponent zeta
#: (the variationally optimal single exponent: 27/16 for He, 11/16 for H-), and
#: E_c the exact correlation energy of the real system (He -0.0420, H- -0.0398
#: Eh).  Correlation is insensitive to these small density differences.
TWO_ELECTRON_SINGLETS: tuple[tuple[str, float, float], ...] = (
    ("He", 27.0 / 16.0, -0.0420),
    ("H-", 11.0 / 16.0, -0.0398),
)


def two_electron_singlet_density(
    zeta: float,
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    r"""One electron of each spin in the hydrogenic 1s orbital of exponent ``zeta``.

    ``alpha_sigma = 0`` and ``zeta_spin = 0``.  The exchange energy is exact in
    closed form, ``E_x = -E_H/2 = -5 zeta/8``.
    """

    one = hydrogenic_one_electron_density(zeta, n_radial=n_radial, dtype=dtype, device=device)
    return dict(
        one,
        rho_down=one["rho_up"].clone(),
        grad_rho_down=one["grad_rho_up"].clone(),
        tau_down=one["tau_up"].clone(),
    )


#: Two-electron singlets at their Hartree-Fock densities: (name, geometry in
#: bohr, charge, E_c).  E_c is the conventional correlation energy, exact
#: nonrelativistic minus Hartree-Fock limit: He -2.903724 - (-2.861680),
#: H- -0.527751 - (-0.487930), H2 at R = 1.4011 -1.174475 - (-1.133630).
HF_SINGLETS: tuple[tuple[str, str, int, float], ...] = (
    ("He", "He 0 0 0", 0, -0.042044),
    ("H-", "H 0 0 0", -1, -0.039821),
    ("H2", "H 0 0 0; H 0 0 1.4011", 0, -0.040845),
)


@functools.lru_cache(maxsize=4)
def _hf_singlet_arrays(basis: str, grid_level: int) -> tuple:
    """RHF densities on PySCF grids, as numpy arrays (cached: a few seconds)."""

    import numpy as np
    from pyscf import dft, gto, scf

    from .pyscf_interface import pyscf_mgga_grid_inputs

    results = []
    for name, atom, charge, correlation in HF_SINGLETS:
        mol = gto.M(atom=atom, basis=basis, charge=charge, spin=0, unit="Bohr", verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1.0e-10
        mf.kernel()
        dm = mf.make_rdm1()
        hartree = 0.5 * float(np.einsum("ij,ji->", dm, mf.get_j(dm)))
        grids = dft.gen_grid.Grids(mol)
        grids.level = grid_level
        grids.build()
        inputs = pyscf_mgga_grid_inputs(mol, grids, np.stack([0.5 * dm, 0.5 * dm]))
        fields = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
                  "quadrature_weights", "grid_positions")
        arrays = {key: inputs[key].numpy() for key in fields}
        arrays["atom_positions"] = mol.atom_coords()
        # one doubly occupied spatial orbital: E_x = -E_H/2 exactly
        results.append((name, arrays, -0.5 * hartree, correlation))
    return tuple(results)


def hf_singlet_cases(
    basis: str = "aug-cc-pvqz",
    grid_level: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    systems: tuple[str, ...] | None = None,
) -> tuple["AnalyticConditionCase", ...]:
    r"""He, H- and H2 at their Hartree-Fock densities; empty without PySCF.

    For any two-electron singlet in one spatial orbital the exact exchange is
    ``E_x = -E_H/2``, so the target ``E_xc = -E_H/2 + E_c`` is exact up to the
    small difference between the HF and exact densities.  Unlike the
    hydrogenic singlets these densities are not hydrogenic, so they constrain
    the learned single-orbital exchange ``F(s)`` as well as the correlation,
    and H2 adds the bonded case.
    """

    try:
        arrays = _hf_singlet_arrays(basis, grid_level)
    except ImportError:
        return ()
    device = torch.device(device)
    cases = []
    for name, data, exchange, correlation in arrays:
        if systems is not None and name not in systems:
            continue
        inputs = {key: torch.as_tensor(value, dtype=dtype, device=device)
                  for key, value in data.items()}
        cases.append(
            AnalyticConditionCase(
                kind="two_electron_hf",
                inputs=inputs,
                target_xc_energy=torch.tensor(exchange + correlation, dtype=dtype, device=device),
                role="fit",
                metadata={"system": f"{name} (HF)", "exchange": exchange,
                          "correlation": correlation, "electrons": 2, "basis": basis,
                          "exact": "E_x = -E_H/2 at the HF density; conventional E_c"},
            )
        )
    return tuple(cases)


#: Atoms He-Ar and cations Li+ - Ar+: ``species: (2S, E_exact, E_UHF, E_c)`` in
#: hartree, as printed in Table 1 of Hai, Candido, Brito and Liu,
#: arXiv:2404.16759 (2024).
#: ``E_exact`` is the nonrelativistic fixed-nucleus energy of Chakravorty and
#: Davidson; ``E_UHF`` is the complete-basis (cc-pVQZ/5Z/6Z) unrestricted
#: Hartree-Fock energy computed by Hai et al.; and
#:
#: .. math:: E_c = E_{\rm exact} - E_{\rm UHF},
#:
#: the conventional correlation energy with the unrestricted reference, which
#: is the reference of the densities used here.  ``E_exact - E_UHF``
#: reproduces the printed ``E_c`` to its last printed digit (1e-4 Eh; Cl, C+,
#: P+ and Ar+ differ by that rounding); the printed ``E_c`` is used.
#:
#: Its accuracy is lower than its digits: ``E_UHF`` is off by up to about
#: 0.4 mEh (Ne lies 0.4 below the numerical HF limit, -128.54710; Na 0.3 above
#: UHF in a large even-tempered basis), and ``E_exact`` of Al-Ar and Al+ - Ar+
#: has only three decimals, i.e. 1 mEh.  Both are one to two orders below the
#: errors being fitted (r2SCAN's ``E_c`` is off by 19 mEh RMS).
ATOMIC_REFERENCES: dict[str, tuple[int, float, float, float]] = {
    "He": (0, -2.903724, -2.861739, -0.041985),
    "Li": (1, -7.478060, -7.432774, -0.045286),
    "Be": (0, -14.66739, -14.57302, -0.09437),
    "B": (1, -24.65390, -24.53319, -0.12071),
    "C": (2, -37.8450, -37.6938, -0.1512),
    "N": (3, -54.5893, -54.4047, -0.1846),
    "O": (2, -75.0674, -74.8192, -0.2482),
    "F": (1, -99.7341, -99.4166, -0.3175),
    "Ne": (0, -128.9383, -128.5475, -0.3908),
    "Na": (1, -162.2554, -161.8586, -0.3968),
    "Mg": (0, -200.0540, -199.6150, -0.4390),
    "Al": (1, -242.3470, -241.8809, -0.4661),
    "Si": (2, -289.3600, -288.8590, -0.5010),
    "P": (3, -341.2600, -340.7194, -0.5406),
    "S": (2, -398.1110, -397.5136, -0.5974),
    "Cl": (1, -460.1500, -459.4902, -0.6599),
    "Ar": (0, -527.5440, -526.8177, -0.7263),
    "Li+": (0, -7.279913, -7.236388, -0.043525),
    "Be+": (1, -14.32476, -14.27749, -0.04727),
    "B+": (0, -24.34889, -24.23760, -0.11129),
    "C+": (1, -37.43095, -37.29691, -0.1340),
    "N+": (2, -54.0546, -53.8941, -0.1605),
    "O+": (3, -74.5669, -74.3773, -0.1896),
    "F+": (2, -99.0930, -98.8414, -0.2516),
    "Ne+": (1, -128.1437, -127.8251, -0.3186),
    "Na+": (0, -162.0667, -161.6767, -0.3900),
    "Mg+": (1, -199.7732, -199.3722, -0.4010),
    "Al+": (0, -242.1270, -241.6747, -0.4523),
    "Si+": (1, -289.0600, -288.5784, -0.4816),
    "P+": (2, -340.8720, -340.3555, -0.5166),
    "S+": (3, -397.7310, -397.1741, -0.5569),
    "Cl+": (2, -459.6730, -459.0579, -0.6151),
    "Ar+": (1, -526.9610, -526.2833, -0.6778),
}
#: Fitted by default: every neutral atom.  Open-p-shell atoms have UHF
#: densities that are not spherical, but the reference is the UHF energy of
#: the same kind of solution: our UHF/aug-cc-pVQZ energies lie up to 3.7 mEh
#: above the table's complete-basis values, as basis incompleteness puts them.
#: Only Na lies below, by 0.12 mEh: a finite basis cannot go below the limit,
#: so there the table's value is too high.
NEUTRAL_ATOMS = ("He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
                 "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar")
#: Held out by default: the cations, with other electron counts and densities.
#: He+ is left out: a one-electron density, whose correlation is zero for every
#: parameter value and whose exchange is r2SCAN's.
CATIONS = ("Li+", "Be+", "B+", "C+", "N+", "O+", "F+", "Ne+",
           "Na+", "Mg+", "Al+", "Si+", "P+", "S+", "Cl+", "Ar+")


@functools.lru_cache(maxsize=8)
def _hf_atom_arrays(
    symbols: tuple[str, ...], basis: str, grid_level: int, density_cutoff: float,
    axial: bool = False, averaged: bool = False,
) -> tuple:
    r"""UHF densities of atoms, and their exact exchange.

    On PySCF grids, or with ``axial`` on the points of
    :func:`attn_dft.reaction_tables.axial_atom_inputs`.

    For each atom the UHF solution is followed through internal instabilities
    to a local minimum, and the exchange energy of that determinant is

    .. math::

        E_x^{\rm HF}=-\frac12\sum_\sigma\sum_{\mu\nu\kappa\lambda}
            D^\sigma_{\mu\nu}D^\sigma_{\kappa\lambda}(\mu\kappa|\nu\lambda)
            =-\frac12\sum_\sigma{\rm Tr}\,D^\sigma K[D^\sigma],

    evaluated from the same density matrices as the grid density, so target
    and density are consistent in any basis.  Grid points whose total density
    is below ``density_cutoff`` are dropped; at the default 1e-12 that changed
    ``E_xc`` of Li, Ne, Na and Ar by at most 1e-13 Eh.
    """

    import numpy as np
    from pyscf import dft, gto, scf

    from .pyscf_interface import pyscf_mgga_grid_inputs
    from .reaction_tables import axial_atom_inputs

    results = []
    for symbol in symbols:
        two_s, _exact, _uhf, correlation = ATOMIC_REFERENCES[symbol]
        element, charge = symbol.rstrip("+"), symbol.count("+")
        mol = gto.M(atom=f"{element} 0 0 0", basis=basis, charge=charge, spin=two_s, verbose=0)
        mf = scf.UHF(mol)
        mf.conv_tol = 1.0e-10
        mf.max_cycle = 200
        mf.kernel()
        for _ in range(3):
            orbitals, _, stable, _ = mf.stability(return_status=True)
            if stable:
                break
            mf.kernel(mf.make_rdm1(orbitals, mf.mo_occ))
        dm = mf.make_rdm1()
        k_up, k_down = mf.get_k(dm=dm)
        exchange = -0.5 * float(
            np.einsum("ij,ji->", dm[0], k_up) + np.einsum("ij,ji->", dm[1], k_down)
        )
        if axial:
            points = axial_atom_inputs(mol, dm, density_cutoff=density_cutoff, averaged=averaged)
            arrays = {key: value.numpy() for key, value in points.items()}
        else:
            grids = dft.gen_grid.Grids(mol)
            grids.level = grid_level
            grids.build()
            inputs = pyscf_mgga_grid_inputs(mol, grids, dm)
            keep = (inputs["rho_up"] + inputs["rho_down"]) > density_cutoff
            fields = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
                      "quadrature_weights", "grid_positions")
            arrays = {key: inputs[key][keep].numpy() for key in fields}
            arrays["atom_positions"] = mol.atom_coords()
        results.append((symbol, arrays, exchange, correlation, mol.nelectron, float(mf.e_tot)))
    return tuple(results)


def hf_atom_cases(
    symbols: tuple[str, ...] = NEUTRAL_ATOMS,
    role: str = "fit",
    basis: str = "aug-cc-pvqz",
    grid_level: int = 3,
    density_cutoff: float = 1.0e-12,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    axial: bool = False,
    averaged: bool = False,
) -> tuple["AnalyticConditionCase", ...]:
    r"""Atoms and cations at their UHF densities with exchange and correlation targets.

    The target is :math:`E_{\rm xc}=E_x^{\rm HF}+E_c` with :math:`E_x^{\rm HF}`
    from :func:`_hf_atom_arrays` and :math:`E_c` from
    :data:`ATOMIC_REFERENCES`; the two parts are kept in ``metadata`` so that
    :func:`reference_energy_loss` fits them separately.  Empty without PySCF.

    Level 3 grids (about 14 000 points per atom): against level 5, ``E_x`` and
    ``E_c`` of Li, O, Ne, Na and Ar were within 0.07 mEh for a trained model;
    level 2 was off by up to 1.1 mEh.  With ``axial`` the density is evaluated on about
    a thousand points instead, using its axis of symmetry; ``grid_level`` is then unused.
    r2SCAN's and a trained model's ``E_x`` and ``E_c`` of the neutral atoms He-Ar were
    within 0.021 mEh of level 5 (0.033 for Ar).  ``averaged`` adds the averaged density
    matrix (:mod:`attn_dft.averaged_density_matrix`) and needs ``axial``.
    """

    if averaged and not axial:
        raise ValueError("the averaged density matrix is tabulated on the axial points only")
    try:
        arrays = _hf_atom_arrays(tuple(symbols), basis, grid_level, density_cutoff, axial, averaged)
    except ImportError:
        return ()
    device = torch.device(device)
    cases = []
    for symbol, data, exchange, correlation, electrons, uhf_energy in arrays:
        inputs = {key: torch.as_tensor(value, dtype=dtype, device=device)
                  for key, value in data.items()}
        cases.append(
            AnalyticConditionCase(
                kind="atom_hf",
                inputs=inputs,
                target_xc_energy=torch.tensor(exchange + correlation, dtype=dtype, device=device),
                role=role,
                metadata={"system": symbol, "exchange": exchange, "correlation": correlation,
                          "electrons": electrons, "uhf_energy": uhf_energy,
                          "reference_uhf_energy": ATOMIC_REFERENCES[symbol][2], "basis": basis,
                          "exact": "E_x of the UHF determinant; E_c = E_exact - E_UHF"},
            )
        )
    return tuple(cases)


def uniform_gas_cell(
    rho_up: float,
    rho_down: float,
    n_side: int = 5,
    box: float = 4.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """A genuinely uniform three-dimensional cell: ``s = 0`` and ``alpha = 1``."""

    device = torch.device(device)
    axis = torch.arange(n_side, dtype=dtype, device=device) * (box / n_side)
    positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    n_grid = positions.shape[0]
    weights = torch.full((n_grid,), (box / n_side) ** 3, dtype=dtype, device=device)
    up = torch.full((n_grid,), float(rho_up), dtype=dtype, device=device)
    down = torch.full((n_grid,), float(rho_down), dtype=dtype, device=device)
    prefactor = 0.3 * (6.0 * PI**2) ** (2.0 / 3.0)
    return {
        "rho_up": up,
        "rho_down": down,
        "grad_rho_up": torch.zeros(n_grid, 3, dtype=dtype, device=device),
        "grad_rho_down": torch.zeros(n_grid, 3, dtype=dtype, device=device),
        "tau_up": prefactor * up.pow(5.0 / 3.0),
        "tau_down": prefactor * down.pow(5.0 / 3.0),
        "grid_positions": positions,
        "quadrature_weights": weights,
    }


def make_analytic_condition_cases(
    atomic_numbers: tuple[float, ...] = (1.0, 2.0, 4.0),
    fractional_spins: tuple[float, ...] = (0.25, 0.5),
    two_electron: tuple[tuple[str, float, float], ...] = TWO_ELECTRON_SINGLETS,
    hf_singlets: bool = True,
    uniform_cells: tuple[tuple[float, float], ...] = ((0.0625, 0.0625), (0.05, 0.01)),
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    fractional_spin_role: str = "fit",
) -> tuple[AnalyticConditionCase, ...]:
    r"""Build analytic cases with exactly known XC energies.

    ``one_electron``
        Hydrogenic 1s densities.  A one-electron system has no correlation and
        its exchange cancels its self-repulsion exactly, so

        .. math:: E_{\rm xc}[n_{1s}^{Z}] = -E_{\rm H}[n_{1s}^{Z}] = -\tfrac{5}{16}Z .

        Sweeping ``Z`` simultaneously enforces the self-interaction condition
        and uniform coordinate scaling, because
        :math:`n^{Z}(\mathbf r)=Z^3n^{1}(Z\mathbf r)` and the target is linear
        in ``Z``.  Role: **fit** -- a hole that is local in ``u`` cannot satisfy
        this by construction.

    ``fractional_spin``
        The same one-electron density split as ``((1-x)n, x n)``.  The exact
        functional is independent of ``x``: this is the fractional-spin
        constancy condition whose violation *is* static-correlation error.
        Role: **fit**, against the target ``-5/16``.  (``x = 0`` is the
        one-electron case and is parameter independent, so it is not repeated.)

    ``two_electron``
        Doubly occupied hydrogenic 1s orbitals (He, H-), target
        ``-5 zeta/8 + E_c``.  Role: **fit**, jointly with fractional spin.
        Fractional-spin H and a two-electron hydrogenic singlet have identical
        semilocal variables point by point (``n_FS(r) = 2 n_1s(r + ln2/2)``,
        both with ``alpha = 0`` and ``zeta = 0``), yet fractional spin needs
        ``E_c = -65 mEh`` there and the singlets about ``-40 mEh``.  Fitted
        alone, fractional spin deepens correlation in every 1s^2 core; fitted
        jointly, the optimizer has to trade the two.

    ``two_electron_hf``
        He, H- and H2 at their Hartree-Fock densities (``hf_singlets``; needs
        PySCF, skipped without it).  See :func:`hf_singlet_cases`.

    ``uniform_gas``
        Genuinely uniform 3-D cells with ``s = 0``, ``alpha = 1``.  Role:
        **verify** -- v4 satisfies the LSDA limit by construction, so fitting it
        would only inject noise.
    """

    cases: list[AnalyticConditionCase] = []
    for z in atomic_numbers:
        inputs = hydrogenic_one_electron_density(z, n_radial=n_radial, dtype=dtype, device=device)
        cases.append(
            AnalyticConditionCase(
                kind="one_electron",
                inputs=inputs,
                target_xc_energy=torch.tensor(-5.0 * z / 16.0, dtype=dtype, device=device),
                # Verified, not fitted.  Since the same-spin prior is calibrated
                # to ONE_ELECTRON_ENHANCEMENT and everything the network drives
                # -- the hole scale as well as the shape deviation -- is gated
                # by (1 - theta_1), this energy no longer depends on the
                # parameters at all: randomizing them moves it by less than
                # 1e-6 mEh.  Its gradient is therefore zero by construction, and
                # optimizing an identity can only inject noise.
                role="verify",
                metadata={"atomic_number": z, "exact": "-5Z/16 = -E_H[n_1s]"},
            )
        )
    base = hydrogenic_one_electron_density(1.0, n_radial=n_radial, dtype=dtype, device=device)
    for fraction in fractional_spins:
        inputs = dict(base)
        total = base["rho_up"]
        inputs["rho_up"] = (1.0 - fraction) * total
        inputs["rho_down"] = fraction * total
        inputs["grad_rho_up"] = (1.0 - fraction) * base["grad_rho_up"]
        inputs["grad_rho_down"] = fraction * base["grad_rho_up"]
        inputs["tau_up"] = (1.0 - fraction) * base["tau_up"]
        inputs["tau_down"] = fraction * base["tau_up"]
        cases.append(
            AnalyticConditionCase(
                kind="fractional_spin",
                inputs=inputs,
                target_xc_energy=torch.tensor(-5.0 / 16.0, dtype=dtype, device=device),
                role=fractional_spin_role,
                metadata={"fraction": fraction, "exact": "independent of the spin fraction"},
            )
        )
    for name, zeta, correlation in two_electron:
        cases.append(
            AnalyticConditionCase(
                kind="two_electron",
                inputs=two_electron_singlet_density(
                    zeta, n_radial=n_radial, dtype=dtype, device=device
                ),
                target_xc_energy=torch.tensor(
                    -5.0 * zeta / 8.0 + correlation, dtype=dtype, device=device
                ),
                role="fit",
                metadata={"system": name, "zeta": zeta, "correlation": correlation,
                          "exact": "E_x = -5 zeta/8, E_c of the real system"},
            )
        )
    if hf_singlets:
        cases.extend(hf_singlet_cases(dtype=dtype, device=device))
    for up, down in uniform_cells:
        inputs = uniform_gas_cell(up, down, dtype=dtype, device=device)
        target = torch.sum(
            spin_lda_xc_energy_density(inputs["rho_up"], inputs["rho_down"])
            * inputs["quadrature_weights"]
        )
        cases.append(
            AnalyticConditionCase(
                kind="uniform_gas",
                inputs=inputs,
                target_xc_energy=target.detach(),
                role="verify",
                metadata={"rho_up": up, "rho_down": down, "exact": "LSDA (Slater + PW92)"},
            )
        )
    return tuple(cases)


#: Molecules whose atomization energies Stage 1 keeps at r2SCAN's (geometries in
#: angstrom).  The last three are held out of the penalty and only reported, as in
#: ``experiments/build_mini_tae.py``.
ATOMIZATION_MOLECULES: dict[str, str] = {
    "NH3": "N 0 0 0.1127; H 0 0.9377 -0.2630; H 0.8121 -0.4689 -0.2630; H -0.8121 -0.4689 -0.2630",
    "CH4": "C 0 0 0; H 0.6276 0.6276 0.6276; H -0.6276 -0.6276 0.6276; "
           "H -0.6276 0.6276 -0.6276; H 0.6276 -0.6276 -0.6276",
    "CO": "C 0 0 0; O 0 0 1.1283",
    "F2": "F 0 0 0; F 0 0 1.4119",
    "HF": "F 0 0 0; H 0 0 0.9168",
    "HCN": "C 0 0 0; N 0 0 1.1532; H 0 0 -1.0655",
    "LiH": "Li 0 0 0; H 0 0 1.5949",
    "H2O": "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    "N2": "N 0 0 0; N 0 0 1.0977",
    "C2H2": "C 0 0 0.6013; C 0 0 -0.6013; H 0 0 1.6644; H 0 0 -1.6644",
}
ATOMIZATION_HELD_OUT = ("H2O", "N2", "C2H2")
#: Ground-state ``2S`` of the free atoms the molecules dissociate into.
_ATOM_SPIN = {"H": 1, "Li": 1, "C": 2, "N": 3, "O": 2, "F": 1}
KCAL_PER_HARTREE = 627.5094740631


@functools.lru_cache(maxsize=4)
def _atomization_arrays(names: tuple[str, ...], basis: str, grid_level: int) -> tuple:
    """PBE densities of molecules (RKS) and their atoms (UKS), as numpy arrays."""

    from collections import Counter

    from pyscf import dft, gto

    from .pyscf_interface import pyscf_mgga_grid_inputs

    def density(geometry: str, spin: int) -> tuple[dict, list[str]]:
        mol = gto.M(atom=geometry, basis=basis, spin=spin, verbose=0)
        mf = dft.UKS(mol, xc="PBE")
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-10
        mf.kernel()
        inputs = pyscf_mgga_grid_inputs(mol, mf.grids, mf.make_rdm1())
        fields = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
                  "quadrature_weights", "grid_positions")
        arrays = {key: inputs[key].numpy() for key in fields}
        arrays["atom_positions"] = mol.atom_coords()
        return arrays, [mol.atom_symbol(i) for i in range(mol.natm)]

    molecules = []
    elements: set[str] = set()
    for name in names:
        arrays, symbols = density(ATOMIZATION_MOLECULES[name], 0)
        molecules.append((name, arrays, dict(Counter(symbols))))
        elements.update(symbols)
    atoms = [(symbol, density(f"{symbol} 0 0 0", _ATOM_SPIN[symbol])[0])
             for symbol in sorted(elements)]
    return tuple(molecules), tuple(atoms)


def atomization_anchor_cases(
    names: tuple[str, ...] = tuple(ATOMIZATION_MOLECULES),
    held_out: tuple[str, ...] = ATOMIZATION_HELD_OUT,
    basis: str = "def2-tzvp",
    grid_level: int = 3,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[AnalyticConditionCase, ...]:
    r"""Molecules and free atoms at fixed PBE densities, for :func:`atomization_drift`.

    Molecules are ``kind="atomization_molecule"`` with their composition in
    ``metadata``, role ``"fit"`` or, for ``held_out``, ``"validate"``; atoms are
    ``kind="atomization_atom"``, role ``"fit"``.  There is no energy target:
    the quantity constrained is the change of the atomization energy from
    r2SCAN.  Empty without PySCF.
    """

    try:
        molecules, atoms = _atomization_arrays(tuple(names), basis, grid_level)
    except ImportError:
        return ()
    device = torch.device(device)

    def tensors(arrays: dict) -> dict[str, torch.Tensor]:
        return {key: torch.as_tensor(value, dtype=dtype, device=device) for key, value in arrays.items()}

    nan = torch.tensor(float("nan"), dtype=dtype, device=device)
    cases = [
        AnalyticConditionCase(
            kind="atomization_molecule", inputs=tensors(arrays), target_xc_energy=nan,
            role="validate" if name in held_out else "fit",
            metadata={"system": name, "composition": composition, "basis": basis},
        )
        for name, arrays, composition in molecules
    ]
    cases.extend(
        AnalyticConditionCase(
            kind="atomization_atom", inputs=tensors(arrays), target_xc_energy=nan, role="fit",
            metadata={"system": symbol, "basis": basis},
        )
        for symbol, arrays in atoms
    )
    return tuple(cases)


def atomization_drift(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
) -> dict[str, tuple[str, torch.Tensor]]:
    r"""Change of each atomization energy from r2SCAN, in kcal/mol: ``{name: (role, dTAE)}``.

    With every energy on a fixed density,
    :math:`\mathrm{TAE}=\sum_A E(A)-E(M)` changes from the anchor to the model
    by

    .. math::

        \Delta\mathrm{TAE}_M=\sum_A c_{MA}\,\Delta E_{\rm xc}[n_A]
            -\Delta E_{\rm xc}[n_M],\qquad
        \Delta E_{\rm xc}=E_{\rm xc}^\theta-E_{\rm xc}^{\rm r2SCAN},

    where :math:`c_{MA}` counts atom :math:`A` in :math:`M`.  The anchor is
    read from the same forward pass (``anchor_*_energy_density``), so only
    models that expose it, i.e. ``bounded-mgga``, are supported.
    """

    def change(case: AnalyticConditionCase) -> torch.Tensor:
        output = model(**case.inputs)
        anchor = output.anchor_exchange_energy_density + output.anchor_correlation_energy_density
        return torch.sum(case.inputs["quadrature_weights"] * (output.xc_energy_density - anchor))

    atoms = {case.metadata["system"]: change(case)
             for case in cases if case.kind == "atomization_atom"}
    drift = {}
    for case in cases:
        if case.kind != "atomization_molecule":
            continue
        separated = sum(count * atoms[symbol] for symbol, count in case.metadata["composition"].items())
        drift[case.metadata["system"]] = (case.role, KCAL_PER_HARTREE * (separated - change(case)))
    return drift


def make_reference_energy_cases(
    fit_atoms: tuple[str, ...] = NEUTRAL_ATOMS,
    validation_atoms: tuple[str, ...] = CATIONS,
    singlets: tuple[str, ...] = ("H-", "H2"),
    basis: str = "aug-cc-pvqz",
    grid_level: int = 3,
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    atomization_basis: str | None = None,
) -> tuple[AnalyticConditionCase, ...]:
    r"""Stage 1 for the r2SCAN-anchored functional (architecture ``bounded-mgga``).

    ``fit``
        The neutral atoms He-Ar at their UHF densities (:func:`hf_atom_cases`),
        and H- and H2 at their RHF densities (:func:`hf_singlet_cases`; He is
        among the atoms), each with an exchange and a correlation target,
        fitted separately by :func:`reference_energy_loss`.
    ``validate``
        The cations Li+ - Ar+, reported and never fitted.  A first trial that
        fitted only the nine spherical atoms and held out the open-p-shell ones
        reduced the held-out exchange error (RMS 9.4 to 5.4 mEh) but not the
        correlation error (16.3 to 15.0 mEh): it over-corrected open-shell
        correlation it had seen only in Li, N, Na and P.
    ``atomization_molecule`` / ``atomization_atom``
        With ``atomization_basis`` set: :func:`atomization_anchor_cases`, for
        the penalty on :func:`atomization_drift` in
        :func:`train_reference_energy_epoch`.  Fitted alone, the atoms raised
        the atomization energies of the ten molecules by 4-39 kcal/mol (mean
        19, three seeds) from r2SCAN: the closed-shell atoms needed the largest correlation
        boost (Ne 7 %, against 1 % for N), so the network boosted correlation
        where the density is unpolarized, as it is in bonds.
    ``verify``
        The hydrogenic one-electron densities and uniform-gas cells, exact by
        construction for every parameter value; and fractional-spin H, now a
        diagnostic.  Its exact value, :math:`-5/16` at every spin fraction, is
        out of reach of any semilocal functional: fitted, it deepened
        correlation in every :math:`1s^2` core.

    Without PySCF only the ``verify`` cases are returned.
    """

    cases: list[AnalyticConditionCase] = list(
        hf_atom_cases(fit_atoms, "fit", basis, grid_level, dtype=dtype, device=device)
    )
    if validation_atoms:
        cases.extend(
            hf_atom_cases(validation_atoms, "validate", basis, grid_level, dtype=dtype, device=device)
        )
    if singlets:
        cases.extend(hf_singlet_cases(basis, grid_level, dtype, device, systems=singlets))
    if atomization_basis is not None:
        cases.extend(atomization_anchor_cases(basis=atomization_basis, dtype=dtype, device=device))
    cases.extend(
        make_analytic_condition_cases(
            two_electron=(), hf_singlets=False, n_radial=n_radial, dtype=dtype, device=device,
            fractional_spin_role="verify",
        )
    )
    return tuple(cases)


def _exchange_and_correlation(
    model: torch.nn.Module, case: AnalyticConditionCase
) -> tuple[torch.Tensor, torch.Tensor]:
    """The model's ``(E_x, E_c)`` on a case; ``E_c = E_xc - E_x`` if not exposed."""

    output = model(**case.inputs)
    weights = case.inputs["quadrature_weights"]
    exchange = torch.sum(weights * output.exchange_energy_density)
    correlation_density = getattr(output, "correlation_energy_density", None)
    if correlation_density is None:
        return exchange, output.total_xc_energy - exchange
    return exchange, torch.sum(weights * correlation_density)


def reference_energy_loss(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
    unit: float = 1.0e-3,
) -> torch.Tensor:
    r"""Separate exchange and correlation errors per electron, squared.

    Over the ``fit`` cases :math:`a` that carry both references,

    .. math::

        L(\theta)=\frac1{|A|}\sum_{a\in A}w_a\left[
            \left(\frac{E_x^\theta[n_a]-E_{x,a}^{\rm ref}}{N_a\,u}\right)^2+
            \left(\frac{E_c^\theta[n_a]-E_{c,a}^{\rm ref}}{N_a\,u}\right)^2\right],

    with :math:`u` = ``unit`` (1 mEh), :math:`N_a` the electron count and
    :math:`w_a` the case weight.  Per electron, because both errors grow about
    linearly with :math:`N`, and each atom should count once whatever its size.
    Separately, because a total-only fit lets correlation absorb exchange
    error: ``semilocal-ac``, fitted to r2SCAN's total, did so by up to 0.5 Eh.
    """

    terms = []
    for case in cases:
        if case.role != "fit" or "exchange" not in case.metadata or "correlation" not in case.metadata:
            continue
        exchange, correlation = _exchange_and_correlation(model, case)
        scale = case.metadata.get("electrons", 2) * unit
        terms.append(case.weight * (
            ((exchange - case.metadata["exchange"]) / scale).pow(2)
            + ((correlation - case.metadata["correlation"]) / scale).pow(2)
        ))
    if not terms:
        raise ValueError("no fit case carries exchange and correlation references")
    return torch.stack(terms).mean()


@torch.no_grad()
def reference_energy_errors(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
) -> list[tuple[str, str, float, float]]:
    """``(system, role, E_x - E_x^ref, E_c - E_c^ref)`` in mEh for every referenced case."""

    rows = []
    for case in cases:
        if "exchange" not in case.metadata or "correlation" not in case.metadata:
            continue
        exchange, correlation = _exchange_and_correlation(model, case)
        rows.append((
            str(case.metadata["system"]), case.role,
            1.0e3 * float(exchange - case.metadata["exchange"]),
            1.0e3 * float(correlation - case.metadata["correlation"]),
        ))
    return rows


def train_reference_energy_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cases: tuple[AnalyticConditionCase, ...],
    grad_clip: float | None = 1.0,
    atomization_weight: float = 0.0,
) -> float:
    r"""One full-batch update of

    .. math::

        L = L_{\rm ref}(\theta) + w\,\frac1{|M|}\sum_{M\in\rm fit}
            \left(\frac{\Delta\mathrm{TAE}_M}{1\ {\rm kcal/mol}}\right)^2,

    :func:`reference_energy_loss` plus ``atomization_weight`` :math:`w` times
    the mean squared :func:`atomization_drift` of the fitted molecules.
    """

    model.train()
    loss = reference_energy_loss(model, cases)
    if atomization_weight > 0.0:
        # held-out molecules are only reported: leave them out of the graph
        fitted = tuple(case for case in cases
                       if case.kind != "atomization_molecule" or case.role == "fit")
        drifts = [value for _, value in atomization_drift(model, fitted).values()]
        if drifts:
            loss = loss + atomization_weight * torch.stack(drifts).pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu())


def _spin_swapped(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    swapped = dict(inputs)
    swapped["rho_up"], swapped["rho_down"] = inputs["rho_down"], inputs["rho_up"]
    swapped["grad_rho_up"], swapped["grad_rho_down"] = (
        inputs["grad_rho_down"],
        inputs["grad_rho_up"],
    )
    swapped["tau_up"], swapped["tau_down"] = inputs["tau_down"], inputs["tau_up"]
    return swapped


def exact_condition_loss(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
    spin_swap_weight: float = 1.0,
    feasibility_weight: float = 0.1,
    include_verify_cases: bool = False,
    monotonicity_weight: float = 1.0,
    exchange_weight: float = 1.0,
) -> torch.Tensor:
    r"""Fit the conditions the architecture does not satisfy by construction.

    ``verify``-role cases are excluded by default; use
    :func:`verify_exact_conditions` to assert them instead.

    ``feasibility_weight`` adds ``(1 - s)^2`` on the positivity line-search step
    ``s``.  The hard projection alone is not enough for reliable optimization:
    once the raw deviation saturates its ``tanh`` the step clips towards zero,
    the effective gradient nearly vanishes and the run can stall.  Measured over
    600 epochs on the analytic cases, a learning rate of ``1e-3`` left 78 % of
    grid points with ``s < 0.05`` and the one-electron error stuck at 283 mHa,
    while ``3e-4`` and ``3e-3`` both converged to ~5 mHa.  The penalty steers
    the optimizer away from that regime; it is a *soft* term and never relaxes
    the hard constraint.

    ``monotonicity_weight`` penalizes any increase of the functional's own
    coupling-constant curve ``W_lambda`` on the two-electron cases (see
    :mod:`attn_dft.adiabatic`).  It is zero for the untrained functional;
    random parameters of size 2 broke it in 2 of 36 curves.

    ``exchange_weight`` fits the model's own exchange to the exact
    ``-E_H/2`` of the Hartree-Fock singlets, for models that expose
    ``exchange_energy_density``.  Without it the total is fitted mostly through
    correlation and the single-orbital exchange barely moves.
    """

    losses: list[torch.Tensor] = []
    for case in cases:
        if case.role != "fit" and not include_verify_cases:
            continue
        output = model(**case.inputs)
        losses.append(case.weight * (output.total_xc_energy - case.target_xc_energy).pow(2))
        if spin_swap_weight > 0.0:
            swapped = model(**_spin_swapped(case.inputs)).total_xc_energy
            losses.append(spin_swap_weight * (output.total_xc_energy - swapped).pow(2))
        exchange = getattr(output, "exchange_energy_density", None)
        if exchange_weight > 0.0 and exchange is not None and "exchange" in case.metadata \
                and case.kind == "two_electron_hf":
            model_exchange = torch.sum(exchange * case.inputs["quadrature_weights"])
            losses.append(exchange_weight * (model_exchange - case.metadata["exchange"]).pow(2))
        if feasibility_weight > 0.0 and output.feasible_step is not None:
            losses.append(feasibility_weight * (1.0 - output.feasible_step).pow(2).mean())
        # on the small hydrogenic grids only: through second derivatives on the
        # 5-10k-point HF grids it made an epoch 25x slower
        if monotonicity_weight > 0.0 and case.kind == "two_electron":
            from .adiabatic import ac_monotonicity_penalty

            losses.append(monotonicity_weight * ac_monotonicity_penalty(model, case.inputs))
    if not losses:
        raise ValueError("no fittable analytic conditions were supplied")
    return torch.stack(losses).mean()


@torch.no_grad()
def verify_exact_conditions(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
) -> dict[str, float]:
    """Return the absolute residual of every analytic condition, in Hartree.

    Conditions the architecture enforces exactly should return values at the
    level of floating-point round-off; the rest are honest training diagnostics.
    """

    residuals: dict[str, float] = {}
    counters: dict[str, int] = {}
    for case in cases:
        energy = model(**case.inputs).total_xc_energy
        index = counters.get(case.kind, 0)
        counters[case.kind] = index + 1
        residuals[f"{case.kind}[{index}]"] = float((energy - case.target_xc_energy).abs())
        swapped = model(**_spin_swapped(case.inputs)).total_xc_energy
        residuals[f"{case.kind}[{index}].spin_swap"] = float((energy - swapped).abs())
    return residuals


@torch.no_grad()
def two_electron_correlation(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
) -> dict[str, float]:
    """``E_c = E_xc - E_x^model`` for each ``two_electron`` case, in Hartree.

    Needs a model whose output carries ``exchange_energy_density`` (the
    adiabatic-connection functional).  Report it before and after Stage 1: a
    fractional-spin fit that deepens two-electron correlation shows up here.
    """

    report: dict[str, float] = {}
    for case in cases:
        if case.kind not in ("two_electron", "two_electron_hf"):
            continue
        output = model(**case.inputs)
        exchange = getattr(output, "exchange_energy_density", None)
        if exchange is None:
            continue
        weights = case.inputs["quadrature_weights"]
        report[case.metadata["system"]] = float(
            output.total_xc_energy - torch.sum(exchange * weights)
        )
    return report


@torch.no_grad()
def size_consistency_error(
    model: torch.nn.Module,
    fragment_a: dict[str, torch.Tensor],
    fragment_b: dict[str, torch.Tensor],
    separation: float = 1000.0,
) -> float:
    r"""Return ``E_xc(A + B) - E_xc(A) - E_xc(B)`` at large separation.

    Any functional benchmarked on atomization energies must return zero here.
    A grid-pair transport whose marginals use the *global* electron count does
    not: an electron on ``A`` is forced to pair with electrons on ``B``, and the
    error saturates at a finite value instead of decaying.
    """

    shifted = dict(fragment_b)
    offset = torch.zeros(3, dtype=fragment_b["grid_positions"].dtype)
    offset[0] = separation
    shifted["grid_positions"] = fragment_b["grid_positions"] + offset
    if "atom_positions" in fragment_b and fragment_b["atom_positions"] is not None:
        shifted["atom_positions"] = fragment_b["atom_positions"] + offset
    combined = {}
    for key in fragment_a:
        if key == "atom_positions" and fragment_a.get(key) is None:
            combined[key] = None
            continue
        combined[key] = torch.cat([fragment_a[key], shifted[key]], dim=0)
    total = model(**combined).total_xc_energy
    return float(total - model(**fragment_a).total_xc_energy - model(**shifted).total_xc_energy)


def train_exact_condition_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cases: tuple[AnalyticConditionCase, ...],
    grad_clip: float | None = 1.0,
) -> float:
    """Run one analytic exact-condition pretraining update."""

    model.train()
    loss = exact_condition_loss(model, cases)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu())


def self_consistent_supervision_loss(
    prediction: dict[str, torch.Tensor],
    target: SelfConsistentTargets,
    *,
    density_weight: float = 1.0,
    force_weight: float = 1.0,
) -> torch.Tensor:
    """Combine energy, density, and force losses from a differentiable SCF host.

    This objective intentionally does not invent density or force labels.  A
    caller may provide energy-only SKALA/TAE25 supervision now and add the
    optional observables when a differentiable KS host or reference data is
    available.
    """

    if "energy" not in prediction:
        raise ValueError("self-consistent prediction must contain an energy tensor")
    loss = (prediction["energy"] - target.energy).pow(2)
    if target.density is not None:
        if "density" not in prediction:
            raise ValueError("density target was supplied but prediction has no density")
        loss = loss + density_weight * torch.mean((prediction["density"] - target.density).pow(2))
    if target.forces is not None:
        if "forces" not in prediction:
            raise ValueError("force target was supplied but prediction has no forces")
        loss = loss + force_weight * torch.mean((prediction["forces"] - target.forces).pow(2))
    return loss


def self_consistent_target_from_record(record: dict[str, Any]) -> SelfConsistentTargets:
    """Read optional SCF observables from a local training record."""

    if "reference_energy" not in record:
        raise ValueError("self-consistent record requires reference_energy")
    return SelfConsistentTargets(
        energy=torch.as_tensor(record["reference_energy"]),
        density=None if record.get("reference_density") is None else torch.as_tensor(record["reference_density"]),
        forces=None if record.get("reference_forces") is None else torch.as_tensor(record["reference_forces"]),
    )
