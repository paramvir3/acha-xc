#!/usr/bin/env python3
"""Self-consistent reaction energies of a Stage 2 fit.

scripts/fit_reactions.py estimates what a functional gains by finding its own density.
This script computes it, for every molecule and atom of a data set, starting from the
stored orbitals.  With --left-out each reaction is computed by the functional that was
fitted without it and without its isomers; use the data and the checkpoint of one fit.
"""

from __future__ import annotations

import os

# One thread per process, set before NumPy loads its linear algebra library.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from attn_dft.checkpoints import build_model, model_config, read_checkpoint  # noqa: E402
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL  # noqa: E402
from attn_dft.descriptor_mesh import DescriptorMesh  # noqa: E402
from attn_dft.reaction_fit import (  # noqa: E402
    ReactionEnergies,
    error_summary,
    folds,
    learned_density,
)
from attn_dft.reaction_tables import (  # noqa: E402
    atom_record,
    closed_shell_record,
    learned_energy,
    load_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="from scripts/fit_reactions.py")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--tables", required=True, type=Path,
                        help="--work-dir of the data set, for the geometries and first orbitals")
    parser.add_argument("--output", required=True, type=Path, help="errors of every reaction (.pt)")
    parser.add_argument("--left-out", action="store_true",
                        help="each reaction with the functional of the fold without it")
    parser.add_argument("--limit", default=None, type=int, help="a random subset of this size")
    parser.add_argument("--workers", default=3, type=int, help="one core and up to 1.4 GB each")
    return parser.parse_args()


def functional(path: Path, fold: int | None) -> torch.nn.Module:
    checkpoint = read_checkpoint(path)
    model = build_model(model_config(checkpoint)).to(torch.float64)
    model.load_state_dict(checkpoint["state_dict"] if fold is None else checkpoint["fold_states"][fold])
    return model


def energies(job: tuple) -> tuple[str, int | None, float, float, bool]:
    """Energy of one system on r2SCAN's density and on the functional's own, in hartree.

    Of the functional itself, at the points of the grid, not of its tabulated form.
    """

    name, fold, checkpoint, path = job
    torch.set_num_threads(1)
    model = functional(checkpoint, fold)
    stored = torch.load(path, weights_only=True)
    if "nodes" in stored:
        from pyscf import gto

        mol = gto.M(atom=list(zip(stored["symbols"], (tuple(xyz) for xyz in stored["geometry_bohr"]))),
                    unit="Bohr", basis=stored["basis"], charge=stored["charge"], spin=0, verbose=0)
        # the tables of this record are not used: any mesh will do
        own = closed_shell_record(
            stored["symbols"], stored["geometry_bohr"], DescriptorMesh(), charge=stored["charge"],
            basis=stored["basis"], model=model, orbitals=stored["orbitals"],
        )
        stored["learned_energy"] = learned_energy(mol, stored["orbitals"].double().numpy(), model)

        def learned(record: dict) -> float:
            return record["learned_energy"]
    else:
        own = atom_record(path.stem, basis=stored["basis"], model=model)

        def learned(record: dict) -> float:
            with torch.no_grad():
                (density,) = learned_density(model(**record["inputs"]))
            return float(density @ record["inputs"]["quadrature_weights"])
    return (name, fold, stored["base_energy"] + learned(stored), own["base_energy"] + learned(own),
            own["converged"])


def main() -> None:
    args = parse_args()
    torch.set_default_dtype(torch.float64)
    dataset, checkpoint = load_dataset(args.dataset), read_checkpoint(args.checkpoint)
    data = ReactionEnergies(dataset, checkpoint.get("molecular_gain", 1.0))
    fold_of: list[int | None] = [None] * len(data)
    if args.left_out:
        if data.names != checkpoint["reactions"]:
            raise SystemExit("--left-out needs the reactions of the fit in the same order")
        parts = folds(len(data), len(checkpoint["fold_states"]), checkpoint["seed"], data.groups)
        for number, part in enumerate(parts):
            for row in part.tolist():
                fold_of[row] = number
    rows = list(range(len(data)))
    if args.limit is not None:
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(0))
        rows = sorted(order[: args.limit].tolist())

    def location(name: str) -> Path:
        folder = "atoms" if name in dataset["atoms"] else "molecules"
        return args.tables / folder / f"{name.split(':', 1)[-1]}.pt"

    needed = dict.fromkeys((name, fold_of[row]) for row in rows for name in data.reactions[row]["stoich"])
    jobs = [(name, fold, args.checkpoint, location(name)) for name, fold in needed]
    print(f"reactions,{len(rows)}\nto_compute,{len(jobs)}", flush=True)
    found, unfinished, begin = {}, set(), time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for done, (name, fold, fixed, own, converged) in enumerate(pool.imap_unordered(energies, jobs), 1):
            found[name, fold] = (fixed, own)
            if not converged:
                unfinished.add((name, fold))
                print(f"not self-consistent,{name}", flush=True)
            if done % 50 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - begin
                left = elapsed / done * (len(jobs) - done)
                print(f"done,{done}/{len(jobs)},{elapsed / 60:.1f} min,{left / 60:.0f} min left", flush=True)

    dispersion = dataset["dispersion"] or {}
    fixed, own, complete = [], [], []
    for row in rows:
        reaction, fold = data.reactions[row], fold_of[row]
        members = reaction["stoich"].items()
        for index, errors in enumerate((fixed, own)):
            energy = sum(c * (found[name, fold][index] + dispersion.get(name, 0.0)) for name, c in members)
            errors.append(HARTREE_TO_KCAL_PER_MOL * (energy - reaction["reference"]))
        complete.append(not any((name, fold) in unfinished for name, _ in members))
    fixed, own, complete = torch.tensor(fixed), torch.tensor(own), torch.tensor(complete)
    keep = torch.tensor(rows)[complete]
    counts = data.atom_counts[keep]
    print(f"# errors in kcal/mol, {int(complete.sum())} of {len(rows)} reactions self-consistent")
    print(f"r2SCAN                             {error_summary(data.base_error[keep], counts)}")
    print(f"this fit, r2SCAN's densities       {error_summary(fixed[complete], counts)}")
    tabulated = torch.empty(len(rows))
    for fold in {fold_of[row] for row in rows}:
        places = torch.tensor([k for k, row in enumerate(rows) if fold_of[row] == fold])
        with torch.no_grad():
            tabulated[places] = data.errors(functional(args.checkpoint, fold),
                                            torch.tensor(rows)[places], relaxed=False)
    off = (tabulated - fixed)[complete].abs()
    print(f"  which the tables of the fit miss by {off.mean():.3f} on average, at most {off.max():.2f}")
    if data.relaxes:
        estimate = torch.empty(len(rows))
        for fold in {fold_of[row] for row in rows}:
            places = torch.tensor([k for k, row in enumerate(rows) if fold_of[row] == fold])
            with torch.no_grad():
                estimate[places] = data.errors(functional(args.checkpoint, fold), torch.tensor(rows)[places])
        print(f"  with the gain to second order    {error_summary(estimate[complete], counts)}")
        off = (own - estimate)[complete].abs()
        print(f"  which misses the calculation by {off.mean():.3f} on average, at most {off.max():.2f}")
    print(f"this fit, self-consistent          {error_summary(own[complete], counts)}")
    change = (own - fixed)[complete].abs()
    print(f"change by self-consistency: mean absolute {change.mean():.3f}, largest {change.max():.2f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": rows, "fixed": fixed, "self_consistent": own, "complete": complete,
                "left_out": args.left_out}, args.output)
    print(f"saved,{args.output}")


if __name__ == "__main__":
    main()
