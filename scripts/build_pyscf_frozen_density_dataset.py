#!/usr/bin/env python3
"""Build an ACHA frozen-density dataset from a TAE25 index using PySCF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from attn_dft.hartree import hartree_potential_from_pyscf
from attn_dft.pyscf_interface import check_grid_electron_count

from attn_dft.skala_data import (
    TAE25_RECORD_DOI,
    TAE25Molecule,
    atom_record_id,
    atomization_reaction,
    read_tae25_index,
)

GROUND_STATE_MULTIPLICITIES = {
    "H": 2,
    "He": 1,
    "Li": 2,
    "Be": 1,
    "B": 2,
    "C": 3,
    "N": 4,
    "O": 3,
    "F": 2,
    "Ne": 1,
    "Na": 2,
    "Mg": 1,
    "Al": 2,
    "Si": 3,
    "P": 4,
    "S": 3,
    "Cl": 2,
    "Ar": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent-xc", default="b3lyp")
    parser.add_argument("--basis", default="def2-qzvp")
    parser.add_argument(
        "--hartree-potential",
        action="store_true",
        help="also store v_H on the grid (int1e_grids, O(N_grid N_ao^2)). Only a "
             "model built with use_hartree_endpoint=True reads it, and that endpoint "
             "is exact only for systems with at most one electron per spin",
    )
    parser.add_argument(
        "--no-hartree-potential", action="store_true",
        help="deprecated and ignored: skipping v_H is now the default",
    )
    parser.add_argument("--grid-level", default=5, type=int)
    parser.add_argument("--limit", default=None, type=int)
    # float64 is the default: v2/v3 cancel E_pair against E_H and v4 solves
    # small linear systems pointwise; float32 noise exceeds chemical accuracy.
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--max-memory", default=4000, type=int)
    parser.add_argument("--scf-conv-tol", default=1.0e-9, type=float)
    parser.add_argument("--scf-max-cycle", default=100, type=int)
    parser.add_argument("--allow-unconverged", action="store_true")
    parser.add_argument("--verbose", default=3, type=int)
    return parser.parse_args()


def load_records(index_paths: list[Path], limit: int | None) -> tuple[TAE25Molecule, ...]:
    records: list[TAE25Molecule] = []
    for index_path in index_paths:
        records.extend(read_tae25_index(index_path))
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        records = records[:limit]
    if not records:
        raise ValueError("no records loaded from --index")
    return tuple(records)


def atom_geometry(record: TAE25Molecule) -> list[tuple[str, tuple[float, float, float]]]:
    return [
        (symbol, tuple(float(value) for value in coords))
        for symbol, coords in zip(record.symbols, record.geometry_bohr)
    ]


def isolated_atom_geometry(symbol: str) -> list[tuple[str, tuple[float, float, float]]]:
    return [(symbol, (0.0, 0.0, 0.0))]


def run_parent_pyscf(
    atom: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    multiplicity: int,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> dict:
    import numpy as np
    from pyscf import dft, gto

    mol = gto.M(
        atom=atom,
        unit="Bohr",
        basis=args.basis,
        charge=int(charge),
        spin=int(multiplicity) - 1,
        verbose=args.verbose,
    )
    mf = dft.UKS(mol)
    mf.xc = args.parent_xc
    mf.grids.level = args.grid_level
    mf.max_memory = args.max_memory
    mf.conv_tol = args.scf_conv_tol
    mf.max_cycle = args.scf_max_cycle
    mf.kernel()
    if not mf.converged and not args.allow_unconverged:
        raise RuntimeError(f"PySCF did not converge for {atom}")

    mf.grids.build(with_non0tab=True)
    dm = mf.make_rdm1()
    if dm.ndim != 3 or dm.shape[0] != 2:
        raise RuntimeError("expected unrestricted spin density matrices with shape [2, nao, nao]")

    numint = mf._numint
    coords = mf.grids.coords
    weights = mf.grids.weights
    # Remove only exactly zero cells.  Negative weights (PySCF's NWChem pruning
    # at levels 2-3) are kept: dropping them biases N and every XC integral.
    nonzero = weights != 0.0
    if not np.any(nonzero):
        raise RuntimeError("PySCF grid has no nonzero quadrature weights")
    coords = coords[nonzero]
    weights = weights[nonzero]
    ao = numint.eval_ao(mol, coords, deriv=1)
    rho_up = numint.eval_rho(mol, ao, dm[0], xctype="MGGA", hermi=1)
    rho_down = numint.eval_rho(mol, ao, dm[1], xctype="MGGA", hermi=1)
    if rho_up.shape[0] < 6 or rho_down.shape[0] < 6:
        raise RuntimeError("PySCF MGGA density did not return rho, grad, laplacian, and tau")
    check_grid_electron_count(mol, dm, weights, rho_up[0] + rho_down[0])

    dm_total = dm[0] + dm[1]
    hcore = mf.get_hcore()
    vj = mf.get_j(mol, dm_total)
    e_one = np.einsum("ij,ji->", hcore, dm_total).real
    e_hartree = 0.5 * np.einsum("ij,ji->", vj, dm_total).real
    e_nuc = float(mol.energy_nuc())
    base_energy = float(e_one + e_hartree + e_nuc)

    _vj, vk = mf.get_jk(mol, dm)
    hf_exchange_energy = float(
        -0.5
        * (
            np.einsum("ij,ji->", dm[0], vk[0]).real
            + np.einsum("ij,ji->", dm[1], vk[1]).real
        )
    )
    parent_xc_energy = float(mf.e_tot - base_energy)

    return {
        "base_energy": torch.tensor(base_energy, dtype=dtype),
        "hartree_energy": torch.tensor(e_hartree, dtype=dtype),
        "rho_up": torch.as_tensor(rho_up[0].copy(), dtype=dtype),
        "rho_down": torch.as_tensor(rho_down[0].copy(), dtype=dtype),
        "grad_rho_up": torch.as_tensor(rho_up[1:4].T.copy(), dtype=dtype),
        "grad_rho_down": torch.as_tensor(rho_down[1:4].T.copy(), dtype=dtype),
        "tau_up": torch.as_tensor(rho_up[5].copy(), dtype=dtype),
        "tau_down": torch.as_tensor(rho_down[5].copy(), dtype=dtype),
        "grid_positions": torch.as_tensor(coords.copy(), dtype=dtype),
        "quadrature_weights": torch.as_tensor(weights.copy(), dtype=dtype),
        "hf_exchange_energy": torch.tensor(hf_exchange_energy, dtype=dtype),
        # The Hartree potential on the grid.  This is what makes
        # fractional-charge linearity exact instead of a 46 mEh error; see
        # attn_dft.hartree.  It is analytic in the basis (PySCF's int1e_grids
        # contracted with the total density matrix), so no Coulomb singularity
        # is ever quadratured, and it costs one contraction rather than the
        # matrix triple product per spin that exact exchange needs.
        # SPIN-RESOLVED, shape [2, N].  The exact single-orbital exchange
        # energy density is -(1/2) sum_sigma n_sigma v_H[n_sigma]; using the
        # total density and potential is right only when one spin channel is
        # empty, and is too large by a factor of two for a closed-shell singlet.
        "v_hartree": hartree_potential_from_pyscf(
            mol, coords, dm, spin_resolved=True, dtype=dtype
        ) if args.hartree_potential else None,
        "atom_positions": torch.as_tensor(mol.atom_coords().copy(), dtype=dtype),
        "atomic_numbers": torch.as_tensor(mol.atom_charges().copy(), dtype=torch.long),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "basis": args.basis,
        "metadata": {
            "parent_total_energy": float(mf.e_tot),
            "parent_xc_energy": parent_xc_energy,
            "parent_xc": args.parent_xc,
            "basis": args.basis,
            "grid_level": args.grid_level,
            "converged": bool(mf.converged),
        },
    }


def main() -> None:
    args = parse_args()
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    try:
        import pyscf  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PySCF is required to build frozen-density tensors. Install it with "
            "`python -m pip install pyscf` in an environment that supports your platform."
        ) from exc

    records = load_records(args.index, args.limit)
    elements = sorted({symbol for record in records for symbol in record.symbols})
    missing = [symbol for symbol in elements if symbol not in GROUND_STATE_MULTIPLICITIES]
    if missing:
        raise ValueError(f"missing default atomic multiplicities for elements: {missing}")

    molecules = {}
    for symbol in elements:
        print(f"building,{atom_record_id(symbol)}")
        molecules[atom_record_id(symbol)] = run_parent_pyscf(
            atom=isolated_atom_geometry(symbol),
            charge=0,
            multiplicity=GROUND_STATE_MULTIPLICITIES[symbol],
            args=args,
            dtype=dtype,
        )
    for record in records:
        print(f"building,{record.molecule_id},{record.name}")
        molecules[record.molecule_id] = run_parent_pyscf(
            atom=atom_geometry(record),
            charge=record.charge,
            multiplicity=record.multiplicity,
            args=args,
            dtype=dtype,
        )

    reactions = []
    for record in records:
        reaction = atomization_reaction(record)
        reaction["reference_energy"] = torch.tensor(reaction["reference_energy"], dtype=dtype)
        reactions.append(reaction)

    dataset = {
        "metadata": {
            "source": "MSR-ACC/TAE25",
            "record_doi": TAE25_RECORD_DOI,
            "reference_key": records[0].reference_key,
            "reference_units": "hartree",
            "parent_xc": args.parent_xc,
            "basis": args.basis,
            "grid_level": args.grid_level,
            "base_energy": "Ts + V_ne + J + E_nn from the parent density matrix",
            "v_hartree": "spin-resolved Hartree potential [2, N]; stored only with --hartree-potential; read only by use_hartree_endpoint=True models, which are exact only for systems with at most one electron per spin",
            "reaction": "molecule_to_separated_neutral_atoms",
            "n_reactions": len(reactions),
            "n_molecules": len(molecules),
        },
        "molecules": molecules,
        "reactions": reactions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, args.output)
    sidecar = args.output.with_suffix(args.output.suffix + ".metadata.json")
    with sidecar.open("w", encoding="utf-8") as handle:
        json.dump(dataset["metadata"], handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"saved,{args.output}")
    print(f"metadata,{sidecar}")


if __name__ == "__main__":
    main()
