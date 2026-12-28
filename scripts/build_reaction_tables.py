#!/usr/bin/env python3
"""Compute the Stage 2 data set: r2SCAN energies and tables of TAE25 molecules.

For every molecule and atom it holds r2SCAN's energy and density, and a table of what
another functional gains by finding its own density, to second order (attn_dft.response).
The fit then sees nearly the self-consistent energies.

Each system is written to its own file in --work-dir as soon as it is done, so an
interrupted run continues where it stopped.  Molecules are taken in random order: any part
of a run is a random sample of the input.  The fixed D3(BJ) dispersion energies are added
when the data set is assembled, and need the dftd3 package.
"""

from __future__ import annotations

import os

# One thread per process, set before NumPy loads its linear algebra library: PySCF gains
# little from more on molecules of this size, and several molecules run at once.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from attn_dft.descriptor_mesh import AVERAGED_SHAPE, DEFAULT_SHAPE, DescriptorMesh  # noqa: E402
from attn_dft.reaction_tables import (  # noqa: E402
    ATOM_SPIN,
    BASIS,
    START_BASIS,
    assemble_dataset,
    atom_record,
    closed_shell_record,
    dispersion_energy,
    tabulate,
)
from attn_dft.response import closed_shell_response  # noqa: E402
from attn_dft.skala_data import (  # noqa: E402
    TAE25_RECORD_DOI,
    TAE25Molecule,
    atom_record_id,
    atomization_reaction,
    iter_tae25_records,
    read_tae25_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", required=True, type=Path,
                        help="TAE25 zip or directory, or a .jsonl index from prepare_tae25_reactions.py")
    parser.add_argument("--work-dir", required=True, type=Path, help="one file per system")
    parser.add_argument("--output", required=True, type=Path, help="the assembled data set (.pt)")
    parser.add_argument("--limit", default=None, type=int, help="a random subset of this size")
    parser.add_argument("--seed", default=0, type=int, help="order of the molecules")
    parser.add_argument("--workers", default=3, type=int,
                        help="molecules at a time, one core and up to 1.4 GB each")
    parser.add_argument("--max-memory", default=1000.0, type=float,
                        help="megabytes of integrals each worker may keep in memory")
    parser.add_argument("--basis", default=BASIS)
    parser.add_argument("--start-basis", default=START_BASIS)
    parser.add_argument("--no-response", action="store_true",
                        help="leave out the response tables; the fit then sees energies on "
                             "fixed densities only")
    parser.add_argument("--averaged-density-matrix", action="store_true",
                        help="tables for functionals that read the averaged density matrix")
    parser.add_argument("--orbitals-from", default=None, type=Path,
                        help="work directory of an earlier run in the same basis: its orbitals "
                             "are used, and no molecule needs a self-consistent calculation")
    parser.add_argument("--no-dispersion", action="store_true",
                        help="leave out the D3(BJ) energies; the fit then absorbs dispersion")
    return parser.parse_args()


def read_molecules(path: Path) -> tuple[TAE25Molecule, ...]:
    records = read_tae25_index(path) if path.suffix == ".jsonl" else iter_tae25_records(path)
    for record in records:
        if record.multiplicity != 1:
            raise ValueError(f"{record.record_id}: only closed shells have a density table")
    if len({record.record_id for record in records}) != len(records):
        raise ValueError("record ids are not unique")
    return records


def save(record: dict, path: Path) -> None:
    """Write through a temporary file, so that no partial file is ever read back."""

    partial = path.with_suffix(".partial")
    torch.save(record, partial)
    partial.replace(path)


def compute(job: tuple) -> tuple[str, str | None]:
    """One molecule in a worker process: its id, and an error message if it failed."""

    record, path, basis, start_basis, max_memory, response, averaged, earlier = job
    torch.set_num_threads(1)
    mesh = DescriptorMesh(AVERAGED_SHAPE if averaged else DEFAULT_SHAPE)
    try:
        if path.exists():
            result = load(path, basis)
        elif earlier is not None and earlier.exists():
            result = retabulate(load(earlier, basis), mesh, max_memory)
            save(result, path)
        else:
            result = closed_shell_record(
                record.symbols, record.geometry_bohr, mesh, charge=record.charge,
                basis=basis, start_basis=start_basis, max_memory=max_memory,
            )
            result["basis"] = basis
            save(result, path)
        if response and result["converged"]:
            result["response"] = closed_shell_response(
                record.symbols, record.geometry_bohr, result["orbitals"], charge=record.charge,
                basis=basis, max_memory=max_memory, averaged=averaged,
            )
            save(result, path)
        message = None if result["converged"] else "not self-consistent"
    except Exception as error:  # noqa: BLE001 - one bad molecule must not stop the run
        message = f"{type(error).__name__}: {error}"
    return record.record_id, message


def retabulate(record: dict, mesh: DescriptorMesh, max_memory: float) -> dict:
    """An earlier record with its density on another mesh."""

    from pyscf import gto

    atoms = list(zip(record["symbols"], (tuple(xyz) for xyz in record["geometry_bohr"])))
    mol = gto.M(atom=atoms, unit="Bohr", basis=record["basis"], charge=record["charge"], spin=0,
                verbose=0, max_memory=max_memory)
    table, _, _ = tabulate(mol, record["orbitals"].double().numpy(), mesh)
    used = torch.nonzero(table).squeeze(-1)
    kept = {key: value for key, value in record.items() if key != "response"}
    return {**kept, "nodes": used.to(torch.int32), "node_weights": table[used].to(torch.float32)}


def load(path: Path, basis: str) -> dict:
    """A finished record, which must be in the same basis."""

    record = torch.load(path, weights_only=True)
    if record["basis"] != basis:
        raise SystemExit(f"{path} was computed in {record['basis']}; use another --work-dir for {basis}")
    return record


def unfinished(path: Path, basis: str, response: bool) -> bool:
    """Whether a molecule's record is missing, or its response table if one is wanted."""

    if not path.exists():
        return True
    return response and "response" not in (record := load(path, basis)) and record["converged"]


def main() -> None:
    args = parse_args()
    if not args.no_dispersion and importlib.util.find_spec("dftd3") is None:
        raise SystemExit("the D3(BJ) energies need dftd3 (pip install dftd3); "
                         "--no-dispersion leaves them out")
    molecules = list(read_molecules(args.molecules))
    random.Random(args.seed).shuffle(molecules)
    if args.limit is not None:
        molecules = molecules[: args.limit]
    folder, atom_folder = args.work_dir / "molecules", args.work_dir / "atoms"
    folder.mkdir(parents=True, exist_ok=True)
    atom_folder.mkdir(parents=True, exist_ok=True)

    response = not args.no_response
    elements = sorted({symbol for record in molecules for symbol in record.symbols})
    unknown = [symbol for symbol in elements if symbol not in ATOM_SPIN]
    if unknown:
        raise SystemExit(f"no ground state tabulated for {unknown}")
    for symbol in elements:
        path = atom_folder / f"{symbol}.pt"
        if not path.exists() or (response and "response" not in load(path, args.basis)):
            result = atom_record(symbol, basis=args.basis, response=response,
                                 averaged=args.averaged_density_matrix)
            if not result["converged"]:
                raise SystemExit(f"the {symbol} atom did not converge")
            save({**result, "basis": args.basis}, path)
    print(f"molecules,{len(molecules)}\natoms,{' '.join(elements)}", flush=True)

    paths = {record.record_id: folder / f"{record.record_id}.pt" for record in molecules}
    earlier = None if args.orbitals_from is None else args.orbitals_from / "molecules"
    jobs = [(record, paths[record.record_id], args.basis, args.start_basis, args.max_memory, response,
             args.averaged_density_matrix,
             None if earlier is None else earlier / f"{record.record_id}.pt")
            for record in molecules if unfinished(paths[record.record_id], args.basis, response)]
    print(f"to_compute,{len(jobs)}", flush=True)
    failed: dict[str, str] = {}
    begin = time.perf_counter()
    if jobs:
        with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            for done, (name, message) in enumerate(pool.imap_unordered(compute, jobs), 1):
                if message is not None:
                    failed[name] = message
                    print(f"failed,{name},{message}", flush=True)
                if done % 25 == 0 or done == len(jobs):
                    elapsed = time.perf_counter() - begin
                    left = elapsed / done * (len(jobs) - done)
                    print(f"done,{done}/{len(jobs)},{elapsed / 60:.1f} min,{left / 60:.0f} min left", flush=True)

    records = {}
    for record in molecules:
        path = paths[record.record_id]
        if path.exists():
            result = load(path, args.basis)
            if result["converged"] and (not response or "response" in result):
                records[record.molecule_id] = result
    reactions = []
    for record in molecules:
        if record.molecule_id in records:
            reaction = atomization_reaction(record)
            reactions.append({"stoich": reaction["stoich"], "reference": record.tae_hartree,
                              "set": "TAE25", "name": record.name})
    atoms = {atom_record_id(symbol): load(atom_folder / f"{symbol}.pt", args.basis)
             for symbol in elements}
    dispersion = None if args.no_dispersion else {
        name: dispersion_energy(r["symbols"], r["geometry_bohr"]) for name, r in records.items()
    }
    if not response:
        for result in (*records.values(), *atoms.values()):
            result.pop("response", None)
    dataset = assemble_dataset(
        DescriptorMesh(AVERAGED_SHAPE if args.averaged_density_matrix else DEFAULT_SHAPE), records, atoms, reactions, dispersion, basis=args.basis,
        source=str(args.molecules.name),
        dispersion_model=None if args.no_dispersion else "D3(BJ), r2SCAN parameters, two-body",
        source_doi=TAE25_RECORD_DOI, seed=args.seed, left_out=sorted(set(paths) - {r.split(":", 1)[1] for r in records}),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(dataset, args.output)
    print(f"reactions,{len(reactions)}\nleft_out,{len(molecules) - len(reactions)}\nsaved,{args.output}")


if __name__ == "__main__":
    main()
