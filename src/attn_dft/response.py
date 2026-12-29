r"""What a functional gains by finding its own density, to second order.

Stage 2 evaluates functionals on r2SCAN's density.  Their self-consistent energies are
lower.  The learned part :math:`\delta E_\theta` pulls on the orbitals with
:math:`F_{ai}=\langle a|\delta v_\theta|i\rangle`, while r2SCAN's own pull vanishes on its
self-consistent density.  Rotating the occupied orbitals :math:`i` of each spin into empty
ones :math:`a` by :math:`\kappa_{ai}` changes the energy, to second order, by

.. math::

    2\sum_{ai}F_{ai}\kappa_{ai}+\sum_{ai}(\varepsilon_a-\varepsilon_i)\kappa_{ai}^2
        +\tfrac12\,\delta D\,K\,\delta D ,

with :math:`\delta D` the change of the density matrix and :math:`K` r2SCAN's Coulomb and
exchange-correlation kernel.  The minimum is a quadratic form in :math:`F`, and :math:`F` is
linear in the learned energy density.  It can therefore be tabulated once per system,

.. math::

    E_{\rm scf}(\theta)\approx E[n_0;\theta]-|R\,g_\theta|^2 ,

where :math:`g_\theta` is the learned enhancement at the nodes of a
:class:`~attn_dft.descriptor_mesh.DescriptorMesh`.  For open-shell atoms :math:`R` acts on
the derivatives of the learned energy density at their grid points instead.

A second-order estimate of this kind is not new in training functionals.  DM21 (Kirkpatrick
et al., Science 374, 1385, 2021) penalized the energy change of one self-consistency step.
Here the gain is part of the energy that is fitted, with the full response of the
electrons, and tabulating it makes it cheap.

:math:`R` has one row for each of a few dozen rotations.  They are those that random networks
of the functional's form cause (:func:`trial_functionals`), and few suffice because the
response is much smoother than the potential.  For 730 molecules left out of the first fits
with this term, atomization energies with the tables agree with self-consistent calculations
to 0.3 kcal/mol on average and 1.9 at most, where self-consistency changes them by 1.0.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import torch
from torch import nn

from .averaged_density_matrix import AveragedBasis, spin_average
from .bounded_mgga import BoundedMetaGGA
from .descriptor_mesh import DENSITY_CUTOFF, DescriptorMesh
from .reaction_tables import (
    AVERAGED_RESPONSE_SHAPE,
    BASIS,
    FUNCTIONAL,
    RESPONSE_SHAPE,
    _half_planes,
    _mean_field,
    axial_atom_inputs,
    axial_densities,
)

#: Rows of a molecule's table, and the random functionals they are chosen from.  Half as many
#: rows from 32 functionals lose 8 to 11 % of the gain of BH3P2Si.
DIRECTIONS, TRIALS = 48, 96
#: Rows with the averaged density matrix: 48 find 5 to 10 % less of the gain.
AVERAGED_DIRECTIONS = 96
#: The same for an atom, where more change the gain by less than 3 %.
ATOM_DIRECTIONS, ATOM_TRIALS = 24, 32
#: Smallest energy difference of an occupied and an empty orbital, in hartree.
SMALLEST_GAP = 0.02
#: Nodes whose column is smaller than this part of the largest one are dropped.  That leaves
#: out 40 % of them and changes the gain by about 0.01 kcal/mol.
SMALLEST_COLUMN = 1.0e-3
#: Grids for choosing the rotations and for tabulating them.
CHOICE_GRID_LEVEL, TABLE_GRID_LEVEL = 1, 2


def trial_functionals(
    count: int = TRIALS, hidden_scale: float = 3.0, averaged: bool = False
) -> list[BoundedMetaGGA]:
    """Random members of the functional's family, always the same ones."""

    models = []
    with torch.random.fork_rng(devices=[]):
        for seed in range(count):
            torch.manual_seed(1000 + seed)
            model = BoundedMetaGGA(averaged_density_matrix=averaged).double()
            with torch.no_grad():
                for network in (model.exchange_network, model.correlation_network):
                    *hidden, last = (m for m in network if isinstance(m, nn.Linear))
                    for layer in hidden:
                        layer.weight.mul_(hidden_scale)
                    last.weight.normal_(0.0, last.in_features**-0.5)
            models.append(model)
    return models


@lru_cache(maxsize=1)
def _trial_enhancements(averaged: bool = False) -> tuple[DescriptorMesh, torch.Tensor]:
    # with four axes the coarser mesh is good enough to choose rotations
    mesh = DescriptorMesh(AVERAGED_RESPONSE_SHAPE) if averaged else DescriptorMesh()
    with torch.no_grad():
        return mesh, torch.stack(
            [mesh.learned_enhancement(m) for m in trial_functionals(averaged=averaged)], dim=1
        )


def learned_potential(
    model: nn.Module, inputs: Mapping[str, torch.Tensor], create_graph: bool = False
) -> torch.Tensor:
    r"""``[points, 2, 5]`` derivatives of the learned energy density at each point.

    By :math:`n_\sigma`, :math:`\nabla n_\sigma` and :math:`\tau_\sigma` of both spins, and as a
    sixth by :math:`\gamma^{\rm av}_\sigma` if ``inputs`` hold it.
    """

    averaged = "gamma_up" in inputs
    fields = torch.stack([
        torch.cat([inputs[f"rho_{s}"][:, None], inputs[f"grad_rho_{s}"], inputs[f"tau_{s}"][:, None]]
                  + ([inputs[f"gamma_{s}"][:, None]] if averaged else []), dim=1)
        for s in ("up", "down")
    ], dim=1).detach().requires_grad_()
    with torch.enable_grad():
        average = {"gamma_up": fields[:, 0, 5], "gamma_down": fields[:, 1, 5]} if averaged else {}
        out = model(
            rho_up=fields[:, 0, 0], rho_down=fields[:, 1, 0],
            grad_rho_up=fields[:, 0, 1:4], grad_rho_down=fields[:, 1, 1:4],
            tau_up=fields[:, 0, 4], tau_down=fields[:, 1, 4],
            quadrature_weights=torch.ones(len(fields), dtype=fields.dtype), **average,
        )
        learned = (out.xc_energy_density - out.anchor_exchange_energy_density
                   - out.anchor_correlation_energy_density)
        return torch.autograd.grad(learned.sum(), fields, create_graph=create_graph)[0]


def pack(table: Any) -> dict[str, torch.Tensor]:
    """A table in half precision, each row in units of its largest entry."""

    table = torch.as_tensor(table, dtype=torch.float64)
    if not table.numel():
        return {"table": table.to(torch.float16), "scale": torch.ones(len(table))}
    scale = table.flatten(1).abs().amax(dim=1).clamp(min=1.0e-30)
    shaped = scale.reshape(-1, *[1] * (table.dim() - 1))
    return {"table": (table / shaped).to(torch.float16), "scale": scale.float()}


def unpack(record: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """The table of :func:`pack` in single precision, one row per direction."""

    return record["table"].flatten(1).float().mul_(record["scale"][:, None])


def _directions(pulls: Any, count: int) -> Any:
    """Orthonormal rows that span the largest part of the rows of ``pulls``, each of length 1."""

    import numpy as np

    length = np.linalg.norm(pulls, axis=1)
    pulls = pulls[length > 1.0e-10]  # a single electron feels no learned part
    if not len(pulls):
        return np.zeros((0, pulls.shape[1]))
    pulls = pulls / np.linalg.norm(pulls, axis=1, keepdims=True)
    _, size, rows = np.linalg.svd(pulls, full_matrices=False)
    return rows[: min(count, int((size > 1.0e-6 * size[0]).sum()))]


def _canonical(mol: Any, fock: Any, occupied: Any) -> tuple[Any, Any, Any]:
    """Orbitals that diagonalize ``fock`` among the occupied and among the empty ones."""

    import numpy as np

    values, vectors = np.linalg.eigh(mol.intor("int1e_ovlp"))
    root, inverse = (vectors * values**0.5) @ vectors.T, (vectors * values**-0.5) @ vectors.T
    basis = np.linalg.qr(root @ occupied, mode="complete")[0]
    count = occupied.shape[1]
    matrix = basis.T @ inverse @ fock @ inverse @ basis
    low, inside = np.linalg.eigh(matrix[:count, :count])
    high, outside = np.linalg.eigh(matrix[count:, count:])
    gaps = np.maximum(high[:, None] - low, SMALLEST_GAP)
    return inverse @ basis[:, :count] @ inside, inverse @ basis[:, count:] @ outside, gaps


def closed_shell_response(
    symbols: Any, geometry_bohr: Any, orbitals: torch.Tensor, charge: int = 0, basis: str = BASIS,
    directions: int | None = None, mesh: DescriptorMesh | None = None, max_memory: float = 1000.0,
    averaged: bool = False,
) -> dict[str, torch.Tensor]:
    """Table of a closed-shell molecule from the occupied orbitals of its r2SCAN calculation.

    With ``averaged`` it is for functionals that read the averaged density matrix.
    Holds the used ``nodes`` of the mesh and the packed table, in square roots of hartree.
    """

    import numpy as np
    from pyscf import dft, gto

    if directions is None:
        directions = AVERAGED_DIRECTIONS if averaged else DIRECTIONS
    if mesh is None:
        mesh = DescriptorMesh(shape=AVERAGED_RESPONSE_SHAPE if averaged else RESPONSE_SHAPE)
    atoms = [(symbol, tuple(xyz)) for symbol, xyz in zip(symbols, geometry_bohr, strict=True)]
    mol = gto.M(atom=atoms, unit="Bohr", basis=basis, charge=charge, verbose=0, max_memory=max_memory)
    mf = _mean_field(mol, CHOICE_GRID_LEVEL, 1.0e-6, None)
    occupied = orbitals.double().numpy()
    fock = mf.get_hcore() + np.asarray(mf.get_veff(mol, 2.0 * occupied @ occupied.T))
    occupied, empty, gaps = _canonical(mol, fock, occupied)
    numint, count = dft.numint.NumInt(), occupied.shape[1]
    average = AveragedBasis(mol) if averaged else None

    def blocks(level: int, size: int) -> Any:
        """Basis functions, orbitals and densities at the points of a grid.

        All but the densities are in single precision: the table ends in half precision.
        """

        grids = dft.gen_grid.Grids(mol)
        grids.level = level
        grids.build()
        for start in range(0, len(grids.weights), size):
            weights = grids.weights[start : start + size]
            ao = numint.eval_ao(mol, grids.coords[start : start + size], deriv=1)
            orbital = ao @ occupied
            rho = np.concatenate((
                2.0 * np.einsum("pi,pi->p", orbital[0], orbital[0])[None],
                4.0 * np.einsum("pi,xpi->xp", orbital[0], orbital[1:]),
                np.einsum("xpi,xpi->p", orbital[1:], orbital[1:])[None],
            ))
            keep = rho[0] > 1.0e-10
            length = np.linalg.norm(rho[1:4], axis=0)
            unit = rho[1:4] / np.maximum(length, 1.0e-30)
            fields = [torch.as_tensor(f[keep]) for f in (rho[0], length, rho[4])]
            extra = None
            if average is not None:
                gamma, by_width, spread, _ = spin_average(
                    average, grids.coords[start : start + size][keep], 0.5 * rho[0, keep],
                    orbital[0, keep], occupied)
                fields.append(torch.as_tensor(2.0 * gamma))
                extra = by_width.astype(np.float32), spread.astype(np.float32)
            ao, orbital, unit = (f[:, keep].astype(np.float32) for f in (ao, orbital, unit))
            yield weights[keep], ao, orbital, rho[:, keep], unit, fields, extra

    fine, trials = _trial_enhancements(averaged)
    pull = np.zeros((trials.shape[1], empty.shape[1], count), dtype=np.float32)
    for weights, ao, orbital, _, unit, fields, extra in blocks(CHOICE_GRID_LEVEL, 1500):
        potential = weights[:, None] * fine.potentials(trials, *fields).numpy()
        potential = potential.astype(np.float32)
        unoccupied = ao @ empty.astype(np.float32)
        along = np.einsum("xp,xpi->pi", unit, orbital[1:])
        if extra is not None:
            potential[0] += potential[3] * extra[0][:, None]
            spread = extra[1] @ occupied.astype(np.float32), extra[1] @ empty.astype(np.float32)
        for k in range(len(pull)):
            by_density, by_gradient, by_tau = potential[:3, :, k, None]
            if extra is not None:
                half = 0.5 * potential[3, :, k, None]
                pull[k] += unoccupied[0].T @ (half * spread[0]) + spread[1].T @ (half * orbital[0])
            pull[k] += unoccupied[0].T @ (by_density * orbital[0] + by_gradient * along)
            for x in range(3):
                side = by_gradient * unit[x, :, None] * orbital[0] + 0.5 * by_tau * orbital[x + 1]
                pull[k] += unoccupied[x + 1].T @ side
    rows = _directions((pull / np.sqrt(gaps)).reshape(len(pull), -1).astype(float), directions)

    rotations = rows.reshape(len(rows), *gaps.shape) / np.sqrt(gaps)
    turned = np.einsum("na,kai->nki", empty, rotations, optimize=True)
    table = torch.zeros(mesh.size, len(rows), dtype=torch.float64)
    kernel = np.zeros((len(rows), len(rows)))
    turned32 = turned.reshape(mol.nao, -1).astype(np.float32)
    for weights, ao, orbital, rho, unit, fields, extra in blocks(TABLE_GRID_LEVEL, 1000):
        moved = ao @ turned32
        moved = moved.reshape(4, len(weights), len(rows), count)
        change = np.empty((5, len(weights), len(rows)))
        change[0] = 4.0 * np.einsum("pki,pi->pk", moved[0], orbital[0])
        for x in (1, 2, 3):
            change[x] = 4.0 * (np.einsum("pki,pi->pk", moved[x], orbital[0])
                               + np.einsum("pki,pi->pk", moved[0], orbital[x]))
        change[4] = 2.0 * np.einsum("xpki,xpi->pk", moved[1:], orbital[1:])
        along = np.einsum("xp,xpk->pk", unit, change[1:4])
        changes = [change[0], along, change[4]]
        if extra is not None:
            moved_spread = (extra[1] @ turned32).reshape(len(weights), len(rows), count)
            changes.append(2.0 * (np.einsum("pki,pi->pk", moved[0], extra[1] @ occupied.astype(np.float32))
                                  + np.einsum("pki,pi->pk", moved_spread, orbital[0]))
                           + extra[0][:, None] * change[0])
        table += mesh.deposit_change(
            torch.as_tensor(0.25 * weights), *fields,
            [torch.as_tensor(c, dtype=torch.float64) for c in changes],
        )
        second = numint.eval_xc_eff(FUNCTIONAL, rho, deriv=2)[2] * weights
        kernel += np.einsum("xyp,ypk,xpl->kl", second, change, change, optimize=True)
    moves = 2.0 * np.einsum("nki,mi->knm", turned, occupied, optimize=True)
    moves = moves + moves.transpose(0, 2, 1)
    if len(rows):
        coulomb = mf.get_j(mol, moves, hermi=1)
        kernel += np.einsum("knm,lnm->kl", coulomb, moves, optimize=True)
    # E = 4 y.G + 2 y.y + y.kernel.y / 2 has the minimum -2 G.(1 + kernel / 4)^-1.G
    factor = np.linalg.cholesky(np.eye(len(rows)) + 0.125 * (kernel + kernel.T))
    table = np.sqrt(2.0) * np.linalg.solve(factor, table.numpy().T)
    size = np.linalg.norm(table, axis=0)
    nodes = np.flatnonzero(size > SMALLEST_COLUMN * size.max(initial=0.0))
    return {"nodes": torch.as_tensor(nodes, dtype=torch.int32), **pack(table[:, nodes])}


def atom_response(
    mf: Any, directions: int = ATOM_DIRECTIONS, averaged: bool = False
) -> dict[str, torch.Tensor]:
    """Packed table of a free atom, ``[directions, points, 2, 5]``, for :func:`learned_potential`.

    With ``averaged`` its last axis has six entries, one for the averaged density matrix.

    ``mf`` is its r2SCAN calculation.  The points are those of
    :func:`~attn_dft.reaction_tables.axial_atom_inputs` for the same density.
    """

    import numpy as np

    mol = mf.mol
    mf = mf if mol.spin else mf.to_uks()
    dm = np.asarray(mf.make_rdm1())
    inputs = axial_atom_inputs(mol, dm, averaged=averaged)
    rho, weights = axial_densities(mol, dm)
    keep = rho[0, 0] + rho[1, 0] > DENSITY_CUTOFF
    planes, places = zip(*((ao[:, keep], points[keep]) for ao, _, points in _half_planes(mol, dm, 16)))
    weights = weights[keep]
    spins = [
        _canonical(mol, fock, orbitals[:, occupation > 0.0])
        for fock, orbitals, occupation in zip(mf.get_fock(dm=dm), mf.mo_coeff, mf.mo_occ)
    ]

    # per spin and half-plane: the averaged basis, and the change of the average with the width
    spreads: list[list[tuple[Any, Any]]] = [[], []]
    if averaged:
        average = AveragedBasis(mol)
        for s, (occupied, _, _) in enumerate(spins):
            for ao, points in zip(planes, places):
                value = ao[0] @ occupied
                found = spin_average(average, points, np.einsum("pi,pi->p", value, value), value, occupied)
                spreads[s].append((found[2], found[1]))
    pulls = []
    for model in trial_functionals(ATOM_TRIALS, averaged=averaged):
        potential = learned_potential(model, inputs).numpy() * weights[:, None, None]
        pull = []
        for s, (occupied, empty, gaps) in enumerate(spins):
            matrix = np.zeros(gaps.shape)
            for k, ao in enumerate(planes) if occupied.shape[1] else ():
                full, bare = ao @ occupied, ao @ empty
                if averaged:
                    spread, by_width = spreads[s][k]
                    v = potential[:, s, 5, None]
                    matrix += bare[0].T @ (v * (by_width[:, None] * full[0] + 0.5 * spread @ occupied))
                    matrix += (spread @ empty).T @ (0.5 * v * full[0])
                matrix += bare[0].T @ np.einsum("px,xpi->pi", potential[:, s, :4], full)
                for x in (1, 2, 3):
                    matrix += bare[x].T @ (potential[:, s, x, None] * full[0]
                                           + 0.5 * potential[:, s, 4, None] * full[x])
            pull.append((matrix / len(planes) / np.sqrt(gaps)).ravel())
        pulls.append(np.concatenate(pull))
    rows = _directions(np.array(pulls), directions)

    moves = np.zeros((2, len(rows), mol.nao, mol.nao))
    table = np.zeros((len(rows), len(weights), 2, 6 if averaged else 5))
    split = spins[0][2].size
    for s, (occupied, empty, gaps) in enumerate(spins):
        if not gaps.size:
            continue
        part = (rows[:, :split], rows[:, split:])[s].reshape(len(rows), *gaps.shape)
        turned = np.einsum("na,kai->nki", empty, part / np.sqrt(gaps), optimize=True)
        moves[s] = np.einsum("nki,mi->knm", turned, occupied, optimize=True)
        moves[s] += moves[s].transpose(0, 2, 1)
        for k, ao in enumerate(planes):
            full, moved = ao @ occupied, np.einsum("xpn,nki->kxpi", ao, turned, optimize=True)
            by_density = 2.0 * np.einsum("kpi,pi->kp", moved[:, 0], full[0])
            table[:, :, s, 0] += by_density
            if averaged:
                spread, by_width = spreads[s][k]
                table[:, :, s, 5] += (
                    np.einsum("kpi,pi->kp", moved[:, 0], spread @ occupied)
                    + np.einsum("pn,nki,pi->kp", spread, turned, full[0], optimize=True)
                    + by_width * by_density)
            for x in (1, 2, 3):
                table[:, :, s, x] += 2.0 * (np.einsum("kpi,pi->kp", moved[:, x], full[0])
                                            + np.einsum("kpi,pi->kp", moved[:, 0], full[x]))
            table[:, :, s, 4] += np.einsum("kxpi,xpi->kp", moved[:, 1:], full[1:])
    table *= 0.5 / len(planes) * weights[None, :, None, None]
    kernel = np.zeros((len(rows), len(rows)))
    if len(rows):
        kernel = np.einsum("sknm,slnm->kl", mf.gen_response(hermi=1)(moves), moves, optimize=True)
    # E = 2 y.G + y.y + y.kernel.y / 2 has the minimum -G.(1 + kernel / 2)^-1.G
    factor = np.linalg.cholesky(np.eye(len(rows)) + 0.25 * (kernel + kernel.T))
    return pack(np.linalg.solve(factor, table.reshape(len(rows), -1 if len(rows) else 0)).reshape(table.shape))
