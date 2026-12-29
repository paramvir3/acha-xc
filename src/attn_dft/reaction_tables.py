r"""Stage 2 data: r2SCAN energies and compact densities of molecules and atoms.

Stage 2 fits reaction energies on fixed densities.  For a system :math:`M` with
r2SCAN's self-consistent density :math:`n_M`,

.. math::

    E_M(\theta)=E_M^{\rm r2SCAN}+E_M^{\rm disp}+\delta E_M(\theta),\qquad
    \delta E_M(\theta)=\int\bigl[e_{\rm xc}^\theta-e_{\rm xc}^{\rm r2SCAN}\bigr](n_M)\,d^3r .

r2SCAN is the untrained functional, so its density is the self-consistent one at
the start of the fit.  Keeping it fixed raises the energy of each system above the
trained functional's self-consistent minimum by an amount of second order in the
learned change of the potential.

Only :math:`\delta E_M` depends on the parameters, and it is small.  The large part is
therefore computed once, in a large basis, and :math:`\delta E_M` needs the density only
through

* a :class:`~attn_dft.descriptor_mesh.DescriptorMesh` table for closed shells
  (:func:`closed_shell_record`), and
* about a thousand points for an open-shell atom (:func:`atom_record`), whose density
  has an axis of symmetry (:func:`axial_atom_inputs`).

Defaults, from atomization energies of eight molecules of up to five heavy atoms:
def2-QZVP is within 0.6 kcal/mol of aug-cc-pV5Z (def2-TZVPP is 2 kcal/mol from
def2-QZVPPD), level 3 grids are within 0.06 kcal/mol of level 5, and fitting the
Coulomb energy moves them by at most 0.1 kcal/mol.  The learned part, for the default
Stage 1 models, changes by at most 0.03 kcal/mol from def2-QZVP to aug-cc-pV5Z
densities.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from .averaged_density_matrix import AveragedBasis, averaged_numint, spin_average
from .constants import PI
from .descriptor_mesh import DENSITY_CUTOFF, DescriptorMesh

#: Written into every dataset; raised when the meaning of a field changes.
FORMAT = "acha-xc-reaction-tables-1"
FUNCTIONAL = "r2scan"
BASIS = "def2-qzvp"
#: The self-consistent calculation starts here and is then projected onto ``BASIS``.
START_BASIS = "def2-tzvpp"
FITTING_BASIS = "def2-universal-jfit"
#: Grid of the self-consistent cycles, and of the energy and the table.  Cycles on level 1
#: raise r2SCAN's energy by at most 0.004 kcal/mol, but that of trained functionals, whose
#: potentials are rougher, by up to 0.09 (0.2 for ``--ridge 0.003``).  On level 2 it is 0.02.
SCF_GRID_LEVEL, MODEL_SCF_GRID_LEVEL, ENERGY_GRID_LEVEL = 1, 2, 3
#: Mesh of the response tables.  It is coarser than that of the energies, because the gain of
#: a few kcal/mol needs a few per cent only.
RESPONSE_SHAPE = (22, 24, 24)
#: The gain is most sensitive to the last axis: 9 nodes lose 10 to 20 % of it.
AVERAGED_RESPONSE_SHAPE = (22, 24, 24, 20)
#: Megabytes of orbital values on grid points held at a time.  Outside Linux PySCF does
#: not see what it already uses, and would take the whole budget again for them.
BLOCK_MEMORY = 150.0
#: How often a second-order solution may be followed to a lower one.
MAX_INSTABILITIES = 5

#: Ground-state :math:`2S` of the free atoms H-Ar.
ATOM_SPIN = {
    "H": 1, "He": 0, "Li": 1, "Be": 0, "B": 1, "C": 2, "N": 3, "O": 2, "F": 1, "Ne": 0,
    "Na": 1, "Mg": 0, "Al": 1, "Si": 2, "P": 3, "S": 2, "Cl": 1, "Ar": 0,
}
GRID_FIELDS = (
    "rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
    "quadrature_weights",
)
#: Further fields for a functional that reads the averaged density matrix.
AVERAGED_FIELDS = ("gamma_up", "gamma_down")


def _evaluator(model: torch.nn.Module) -> Any:
    """``eval_xc_eff`` of a PySCF ``NumInt`` for a pointwise model, without second derivatives."""

    import numpy as np

    def eval_xc_eff(xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None, spin=None):
        if deriv > 1:
            raise NotImplementedError("a model gives energies and potentials only")
        rho = np.asarray(rho)
        restricted = rho.ndim == 2
        spins = np.stack((0.5 * rho, 0.5 * rho)) if restricted else rho
        total = spins[:, 0].sum(axis=0)
        used = np.flatnonzero(total > 1.0e-10)
        fields = torch.as_tensor(np.ascontiguousarray(spins[:, :, used]), dtype=torch.float64)
        fields = fields.clone().requires_grad_()
        with torch.enable_grad():
            energy = model(
                rho_up=fields[0, 0], rho_down=fields[1, 0],
                grad_rho_up=fields[0, 1:4].T, grad_rho_down=fields[1, 1:4].T,
                tau_up=fields[0, -1], tau_down=fields[1, -1],
                quadrature_weights=torch.ones(len(used), dtype=torch.float64),
            ).xc_energy_density
            (slope,) = torch.autograd.grad(energy.sum(), fields)
        per_particle, potential = np.zeros_like(total), np.zeros_like(spins)
        per_particle[used] = energy.detach().numpy() / total[used]
        potential[:, :, used] = slope.numpy()
        # half of each spin's density is moved: the derivative by the total is their mean
        return per_particle, potential.mean(axis=0) if restricted else potential, None, None

    return eval_xc_eff


def _mean_field(
    mol: Any, grid_level: int, conv_tol: float, conv_tol_grad: float | None,
    model: torch.nn.Module | None = None,
) -> Any:
    from pyscf import dft
    from pyscf.df.addons import make_auxmol

    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=FUNCTIONAL)
    if "def2" in str(mol.basis).lower():
        mf = mf.density_fit(auxbasis=FITTING_BASIS)
        # Without exact exchange PySCF recomputes the three-center integrals twice per
        # cycle, 60 % of the time of a molecule.  Built once, they stay in memory.
        mf.with_df.auxmol = make_auxmol(mol, FITTING_BASIS)
        pairs = mol.nao * (mol.nao + 1) // 2
        if 1.3 * 8.0e-6 * pairs * mf.with_df.auxmol.nao < mol.max_memory:
            mf.with_df.build()
    mf.max_memory = BLOCK_MEMORY
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = 100
    if model is not None and getattr(model, "averaged_density_matrix", False):
        mf._numint = averaged_numint(model)
    elif model is not None:
        mf._numint.eval_xc_eff = _evaluator(model)
    return mf


def _converge(mf: Any, start: Any = None) -> Any:
    """Self-consistency by DIIS, and by a second-order solver where that fails.

    DIIS fails where the gap nearly closes: it swings between two states, and the density it
    ends with is useless.  The second-order solver therefore begins at ``start`` again.  It
    can stop at an excited state, so its result is followed along any instability and counts
    as converged only where none is left.  It needs second derivatives, which a model does
    not give; there DIIS is repeated with the empty orbitals shifted up.  The shift moves no
    stationary point.  Where DIIS leaves the solution again without it, the solution counts
    as long as its occupied orbitals are the lowest.
    """

    import numpy as np

    mf.kernel(dm0=start)
    if not mf.converged and "eval_xc_eff" in vars(mf._numint):
        mf.level_shift, mf.conv_check = 0.3, False
        mf.kernel(dm0=start)
        mf.level_shift, mf.conv_check = 0.0, True
        shifted, density = (mf.converged, mf.mo_coeff, mf.mo_occ), mf.make_rdm1()
        mf.kernel(dm0=density)
        if not mf.converged and shifted[0]:
            _, mf.mo_coeff, mf.mo_occ = shifted
            mf.e_tot = mf.energy_tot(density)
            fock, orbitals, occupied = mf.get_fock(dm=density), mf.mo_coeff, mf.mo_occ > 0
            mf.mo_energy = np.einsum("...pi,...pq,...qi->...i", orbitals, fock, orbitals)
            mf.converged = all(
                energy[filled].max(initial=-np.inf) < energy[~filled].min(initial=np.inf)
                for energy, filled in zip(np.atleast_2d(mf.mo_energy), np.atleast_2d(occupied))
            )
    elif not mf.converged:
        second_order = mf.newton()
        second_order.kernel(dm0=mf.make_rdm1() if start is None else start)
        stable = False
        for _ in range(MAX_INSTABILITIES):
            orbitals, _, stable, _ = second_order.stability(return_status=True)
            if stable:
                break
            second_order.kernel(orbitals, second_order.mo_occ)
        mf.mo_coeff, mf.mo_occ = second_order.mo_coeff, second_order.mo_occ
        mf.mo_energy, mf.converged = second_order.mo_energy, second_order.converged and stable
        mf.e_tot = mf.energy_tot(mf.make_rdm1())
    return mf


def tabulate(
    mol: Any, occupied: Any, mesh: DescriptorMesh, grid_level: int = ENERGY_GRID_LEVEL
) -> tuple[torch.Tensor, float, float]:
    """Node weights, r2SCAN's exchange-correlation energy and the electrons of a closed shell.

    ``occupied`` are its doubly occupied orbitals.  With them a stored record can be given
    the weights of another mesh without a self-consistent calculation.
    """

    import numpy as np
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build(with_non0tab=True)
    numint, twice = dft.numint.NumInt(), np.full(occupied.shape[1], 2.0)
    averaged = AveragedBasis(mol) if mesh.averaged else None
    exchange_correlation = electrons = 0.0
    table = torch.zeros(mesh.size, dtype=torch.float64)
    for ao, mask, weights, points in numint.block_loop(
        mol, grids, mol.nao, deriv=1, max_memory=BLOCK_MEMORY
    ):
        rho = numint.eval_rho2(mol, ao, occupied, twice, mask, "MGGA", with_lapl=False)
        per_particle = numint.eval_xc_eff(FUNCTIONAL, rho, deriv=0)[0]
        amount = rho[0] * weights
        electrons += float(amount.sum())
        exchange_correlation += float(np.dot(amount, per_particle))
        fields = [rho[0], np.linalg.norm(rho[1:4], axis=0), rho[-1]]
        if averaged is not None:
            fields.append(2.0 * spin_average(averaged, points, 0.5 * rho[0], ao[0] @ occupied, occupied)[0])
        table += mesh.deposit(torch.as_tensor(weights), *(torch.as_tensor(f) for f in fields))
    return table, exchange_correlation, electrons


def learned_energy(
    mol: Any, occupied: Any, model: torch.nn.Module, grid_level: int = ENERGY_GRID_LEVEL
) -> float:
    """What ``model`` adds to r2SCAN's energy for a closed shell, in hartree.

    Evaluated at the points of the grid, without a descriptor mesh.  A fitted functional can
    vary faster than the mesh resolves, so its errors must be judged with this.
    """

    import numpy as np
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build(with_non0tab=True)
    numint, twice = dft.numint.NumInt(), np.full(occupied.shape[1], 2.0)
    averaged = AveragedBasis(mol) if getattr(model, "averaged_density_matrix", False) else None
    energy = 0.0
    for ao, mask, weights, points in numint.block_loop(
        mol, grids, mol.nao, deriv=1, max_memory=BLOCK_MEMORY
    ):
        rho = 0.5 * numint.eval_rho2(mol, ao, occupied, twice, mask, "MGGA", with_lapl=False)
        keep = 2.0 * rho[0] > DENSITY_CUTOFF
        if not keep.any():
            continue
        fields = {"rho": rho[0], "grad_rho": rho[1:4].T, "tau": rho[-1]}
        if averaged is not None:
            fields["gamma"] = spin_average(averaged, points, rho[0], ao[0] @ occupied, occupied)[0]
        inputs = {f"{name}_{spin}": torch.as_tensor(np.ascontiguousarray(field[keep]))
                  for name, field in fields.items() for spin in ("up", "down")}
        with torch.no_grad():
            out = model(**inputs, quadrature_weights=torch.as_tensor(weights[keep]))
        density = (out.xc_energy_density - out.anchor_exchange_energy_density
                   - out.anchor_correlation_energy_density)
        energy += float(density @ torch.as_tensor(weights[keep]))
    return energy


def closed_shell_record(
    symbols: Iterable[str],
    geometry_bohr: Iterable[Iterable[float]],
    mesh: DescriptorMesh,
    charge: int = 0,
    basis: str = BASIS,
    start_basis: str | None = START_BASIS,
    scf_grid_level: int | None = None,
    energy_grid_level: int = ENERGY_GRID_LEVEL,
    max_memory: float = 1000.0,
    model: torch.nn.Module | None = None,
    orbitals: torch.Tensor | None = None,
) -> dict[str, Any]:
    r"""r2SCAN energy, node weights and orbitals of a closed-shell molecule.

    The self-consistent cycles run on a coarse grid, first in ``start_basis``; the
    energy is then evaluated once on the fine grid,

    .. math::

        E=E_{\rm scf}-E_{\rm xc}^{\rm coarse}[n]+E_{\rm xc}^{\rm fine}[n],

    with the node weights :math:`W_a` accumulated in the same pass.  The orbitals are
    kept in single precision: they rebuild the density for features the table does not
    hold.  ``max_memory``, in megabytes, limits the integrals kept in memory; a process
    needs about 0.5 GB on top.

    With a ``model`` the density is the model's self-consistent one, and ``base_energy``
    is r2SCAN's energy of that density; ``learned_energy``, in hartree, is what the model
    adds, without the mesh (:func:`learned_energy`).  Energies of the model are then exact, and
    those of another model :math:`\theta'` are too high by a term of second order in the
    difference of the two potentials.  ``orbitals`` of an earlier record in the same basis
    save the calculation in ``start_basis``.
    """

    from pyscf import gto
    from pyscf.scf.addons import project_dm_nr2nr

    symbols = tuple(symbols)
    atoms = [(symbol, tuple(xyz)) for symbol, xyz in zip(symbols, geometry_bohr, strict=True)]

    def molecule(name: str) -> Any:
        return gto.M(atom=atoms, unit="Bohr", basis=name, charge=charge, spin=0, verbose=0,
                     max_memory=max_memory)

    if scf_grid_level is None:
        scf_grid_level = SCF_GRID_LEVEL if model is None else MODEL_SCF_GRID_LEVEL
    start = None
    mol = molecule(basis)
    if orbitals is not None:
        occupied = orbitals.double().numpy()
        start = 2.0 * occupied @ occupied.T
    elif start_basis is not None and start_basis != basis:
        small = molecule(start_basis)
        mf = _converge(_mean_field(small, scf_grid_level, 1.0e-6, 1.0e-3, model))
        start = project_dm_nr2nr(small, mf.make_rdm1(), mol)
    mf = _converge(_mean_field(mol, scf_grid_level, 1.0e-6, 2.0e-3, model), start)

    table, exchange_correlation, electrons = tabulate(
        mol, mf.mo_coeff[:, mf.mo_occ > 0], mesh, energy_grid_level
    )
    used = torch.nonzero(table).squeeze(-1)
    occupied = mf.mo_occ > 0
    extra = {} if model is None else {
        "learned_energy": learned_energy(mol, mf.mo_coeff[:, occupied], model, energy_grid_level)
    }
    return {
        **extra,
        "symbols": list(symbols),
        "geometry_bohr": [[float(x) for x in xyz] for _, xyz in atoms],
        "charge": int(charge),
        "composition": {s: int(n) for s, n in sorted(Counter(symbols).items())},
        "base_energy": float(mf.e_tot - mf.scf_summary["exc"] + exchange_correlation),
        "converged": bool(mf.converged),
        "electron_error": electrons - mol.nelectron,
        "gap": float(mf.mo_energy[~occupied].min() - mf.mo_energy[occupied].max()),
        "nodes": used.to(torch.int32),
        "node_weights": table[used].to(torch.float32),
        "orbitals": torch.as_tensor(mf.mo_coeff[:, occupied], dtype=torch.float32),
    }


def _axis_frame(mol: Any, dm: Any) -> Any:
    """Rows: the symmetry axis of an atom's spin density and two directions across it.

    The axis is the eigenvector of the second moments of the spin density whose eigenvalue
    is farthest from the other two.
    """

    import numpy as np

    with mol.with_common_origin(mol.atom_coord(0)):
        moments = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    values, vectors = np.linalg.eigh(np.einsum("xyij,ji->xy", moments, dm[0] - dm[1]))
    unique = 0 if values[1] - values[0] > values[2] - values[1] else 2
    return np.stack([vectors[:, (unique + k) % 3] for k in range(3)])


def _axis_to_z(mol: Any, dm: Any) -> Any:
    """The density of an open-shell atom with its axis along z, made symmetric about it.

    A start for a self-consistent calculation.  The energy on a grid depends slightly on
    the direction of an open shell, and from elsewhere the orbitals drift and can end up
    without an axis.  Here the start has the symmetry of the grid, and keeps it.
    """

    import numpy as np

    axis, across, other = _axis_frame(mol, dm)
    across = np.cross(other, axis)
    total = np.zeros_like(np.asarray(dm))
    for first, second in ((across, other), (other, -across), (-across, -other), (-other, across)):
        turn = mol.ao_rotation_matrix(np.stack((first, second, axis)).T)
        total += np.stack([turn @ d @ turn.T for d in dm])
    return total / 4.0


def _half_planes(mol: Any, dm: Any, count: int, n_radial: int = 100, n_polar: int = 10) -> Any:
    """Orbitals and gradients on half-planes around an atom's axis, and quadrature weights.

    The half-planes are 45 degrees apart and cover the polar angles from 0 to 90 degrees;
    after the eighth the axis is reversed, so that sixteen cover the whole sphere.  Yields
    ``([4, points, orbitals], [points], [points, 3])``, the last their coordinates.  Gradients
    are along the axis, away from it, and
    around it, so that they are equal on all half-planes for an axial function.
    """

    import numpy as np
    from pyscf.dft import numint, radi

    axis, across, other = _axis_frame(mol, dm)
    r, dr = radi.treutler_ahlrichs(n_radial, mol.atom_charge(0))
    node, weight = np.polynomial.legendre.leggauss(n_polar)
    mu, dmu = 0.5 * (node + 1.0), 0.5 * weight
    weights = ((4.0 * PI * r**2 * dr)[:, None] * dmu).reshape(-1)
    for k in range(count):
        upward = axis if k % 16 < 8 else -axis
        outward = np.cos(k * PI / 4.0) * across + np.sin(k * PI / 4.0) * other
        points = mu[:, None] * upward + np.sqrt(1.0 - mu**2)[:, None] * outward
        points = mol.atom_coord(0) + r[:, None, None] * points
        ao = numint.eval_ao(mol, points.reshape(-1, 3), deriv=1)
        frame = np.stack((upward, outward, np.cross(upward, outward)))
        ao[1:4] = np.einsum("kx,xpn->kpn", frame, ao[1:4])
        yield ao, weights, points.reshape(-1, 3)


def axial_densities(
    mol: Any, dm: Any, n_radial: int = 100, n_polar: int = 10, averaged: bool = False
) -> tuple[Any, Any]:
    """Densities of both spins on the points of one half-plane, and their weights.

    ``[2, 5, points]``: density, gradient in the frame of the half-plane, and tau, averaged
    over four half-planes (:func:`axial_atom_inputs`).  With ``averaged`` a sixth row holds the
    averaged density matrix.
    """

    import numpy as np
    from pyscf.dft import numint

    from .averaged_density_matrix import occupied_orbitals

    dm = np.asarray(dm)
    if dm.ndim == 2:
        dm = np.stack((0.5 * dm, 0.5 * dm))
    basis = AveragedBasis(mol) if averaged else None
    orbitals = occupied_orbitals(dm) if averaged else ()
    planes = []
    for ao, weights, points in _half_planes(mol, dm, 4, n_radial, n_polar):
        rho = [numint.eval_rho(mol, ao, d, xctype="MGGA", hermi=1, with_lapl=False) for d in dm]
        if averaged:
            rho = [np.concatenate((r, spin_average(basis, points, r[0], ao[0] @ c, c)[0][None]))
                   for r, c in zip(rho, orbitals)]
        planes.append(rho)
    planes = np.array(planes)
    rho = planes.mean(axis=0)
    for k in (0, 4):
        ripple = (np.abs(planes[:, :, k] - rho[:, k]) @ weights).max(axis=0)
        if np.any(ripple > 1.0e-3 * np.maximum(rho[:, k] @ weights, 1.0e-6)):
            raise ValueError("the density of this atom has no axis of symmetry")
    return rho, weights


def axial_atom_inputs(
    mol: Any, dm: Any, n_radial: int = 100, n_polar: int = 10,
    density_cutoff: float = DENSITY_CUTOFF, averaged: bool = False,
) -> dict[str, torch.Tensor]:
    r"""Spin densities of a free atom on half of a half-plane through its symmetry axis.

    In a determinant of atomic orbitals up to :math:`p`, each spin has an empty, a
    full, or a partly filled :math:`p` shell; one missing or one single :math:`p`
    orbital singles out a direction, and the density has that axis of symmetry and is
    even under inversion.  Integrals then need the polar angle only,

    .. math::

        \int f\,d^3r=4\pi\int_0^\infty r^2dr\int_0^1 f(r,\mu)\,d\mu ,

    with :math:`\mu` the cosine to the axis: a thousand points instead of the fourteen
    thousand of a level 3 grid, and more accurate.

    The cubic grid of a self-consistent calculation leaves a faint ripple around the
    axis.  Densities are therefore averaged over four half-planes 45 degrees apart, which
    removes twofold to sixfold ripples to first order in the energy.  Raises
    ``ValueError`` if a half-plane differs from the average by more than a thousandth of
    the electrons.  With ``averaged`` the fields of the averaged density matrix
    (:mod:`attn_dft.averaged_density_matrix`) are included.
    """

    import numpy as np

    rho, weights = axial_densities(mol, dm, n_radial, n_polar, averaged)
    keep = rho[0][0] + rho[1][0] > density_cutoff
    fields = (rho[0][0], rho[1][0], rho[0][1:4].T, rho[1][1:4].T, rho[0][4], rho[1][4], weights)
    names = GRID_FIELDS
    if averaged:
        names, fields = names + AVERAGED_FIELDS, (*fields, rho[0][5], rho[1][5])
    return {
        name: torch.as_tensor(np.ascontiguousarray(value[keep]), dtype=torch.float64)
        for name, value in zip(names, fields, strict=True)
    }


def atom_record(
    symbol: str, basis: str = BASIS, energy_grid_level: int = 5, max_memory: float = 1000.0,
    model: torch.nn.Module | None = None, response: bool = False, averaged: bool = False,
) -> dict[str, Any]:
    """r2SCAN energy and spin densities of a free atom in its ground state.

    With a ``model`` the density is the model's own (:func:`closed_shell_record`).  With
    ``response`` the record also holds :func:`attn_dft.response.atom_response`.  ``averaged``
    adds the averaged density matrix; a ``model`` that reads it implies that.
    """

    from pyscf import gto

    mol = gto.M(atom=f"{symbol} 0 0 0", basis=basis, spin=ATOM_SPIN[symbol], verbose=0,
                max_memory=max_memory)
    mf = _converge(_mean_field(mol, energy_grid_level, 1.0e-9, None))
    energy, converged = float(mf.e_tot), bool(mf.converged)
    if model is not None:
        start = mf.make_rdm1()
        start = _axis_to_z(mol, start) if mol.spin else start
        own = _converge(_mean_field(mol, energy_grid_level, 1.0e-8, None, model), start)
        energy, converged = float(mf.energy_tot(own.make_rdm1())), converged and bool(own.converged)
        mf = own
    averaged = averaged or bool(getattr(model, "averaged_density_matrix", False))
    record = {
        "base_energy": energy,
        "converged": converged,
        "inputs": axial_atom_inputs(mol, mf.make_rdm1(), averaged=averaged),
    }
    if response:
        from .response import atom_response

        record["response"] = atom_response(mf, averaged=averaged)
    return record


def dispersion_energy(symbols: Iterable[str], geometry_bohr: Iterable[Iterable[float]]) -> float:
    """D3(BJ) energy in hartree with r2SCAN's published parameters; zero for a single atom.

    Two-body terms only, as in the r2SCAN-D3(BJ) energies published with TAE25.  It does not
    depend on the density, so a dataset receives it when it is assembled.  Needs ``dftd3``.
    """

    import numpy as np
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf.data.elements import charge

    numbers = np.array([charge(symbol) for symbol in symbols])
    positions = np.array([tuple(xyz) for xyz in geometry_bohr], dtype=float)
    model = DispersionModel(numbers, positions)
    return float(model.get_dispersion(RationalDampingParam(method="r2scan"), grad=False)["energy"])


def assemble_dataset(
    mesh: DescriptorMesh,
    molecules: Mapping[str, Mapping[str, Any]],
    atoms: Mapping[str, Mapping[str, Any]],
    reactions: Iterable[Mapping[str, Any]],
    dispersion: Mapping[str, float] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    r"""Everything the fit reads, in one dictionary of tensors and plain values.

    A reaction is ``{"stoich": {name: coefficient}, "reference": Eh, "set": label}``;
    names refer to ``molecules`` or ``atoms``.  ``dispersion`` maps a name to its fixed
    dispersion energy in hartree (:func:`dispersion_energy`; a name left out has none).
    With ``None`` the dataset says that its energies carry no dispersion.

    If every record has a ``"response"`` table (:mod:`attn_dft.response`), the dataset keeps
    them, and the fit counts what each system gains by finding its own density.
    """

    reactions = [dict(reaction) for reaction in reactions]
    clash = set(molecules) & set(atoms)
    if clash:
        raise ValueError(f"names used for both a molecule and an atom: {sorted(clash)}")
    for reaction in reactions:
        missing = set(reaction["stoich"]) - set(molecules) - set(atoms)
        if missing:
            raise ValueError(f"reaction of unknown systems: {sorted(missing)}")
    kept = ("composition", "base_energy", "nodes", "node_weights", "charge")
    has = ["response" in record for record in (*molecules.values(), *atoms.values())]
    if any(has) != all(has):
        raise ValueError("some systems have a response table and others do not")
    response = bool(has) and all(has)
    if response:
        kept += ("response",)
    return {
        "format": FORMAT,
        "functional": FUNCTIONAL,
        "mesh": mesh.settings(),
        "response_mesh": DescriptorMesh(
            shape=AVERAGED_RESPONSE_SHAPE if mesh.averaged else RESPONSE_SHAPE
        ).settings() if response else None,
        "molecules": {name: {key: record[key] for key in kept} for name, record in molecules.items()},
        "atoms": {name: {"base_energy": record["base_energy"], "inputs": dict(record["inputs"]),
                         **({"response": dict(record["response"])} if response else {})}
                  for name, record in atoms.items()},
        "reactions": reactions,
        "dispersion": None if dispersion is None else {k: float(v) for k, v in dispersion.items()},
        "metadata": dict(metadata),
    }


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Read a dataset written with ``torch.save``; refuses anything but tensors and plain values."""

    # mapped, not read: fits that run side by side share the memory of large tables
    dataset = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(dataset, dict) or dataset.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file; build it with scripts/build_reaction_tables.py")
    return dataset
