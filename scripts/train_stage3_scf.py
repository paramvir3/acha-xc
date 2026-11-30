#!/usr/bin/env python3
r"""Stage 3: fine-tune on the model's own self-consistent densities.

Each epoch re-solves the Kohn--Sham equations for every species with the
current model, detaches the converged densities, and takes one optimizer step
on the reaction-energy error evaluated at them.  At convergence the energy is
stationary against the density, so

    dE/dtheta = (dE/dtheta)|_rho

and no backpropagation through the SCF is needed; see attn_dft.scf_training.
That argument holds only at the density of the *current* parameters, which is
why the densities are refreshed every ``--refresh-every`` steps (default 1:
every step).  Reusing a density for later steps trains at a slightly stale
density, which is cheaper and is an approximation; it is reported.

The model is rebuilt from ``--init-checkpoint`` (a Stage 2 output), and the
molecules from the records of ``--dataset`` (a Stage 2 dataset): nuclear charges,
positions, charge, multiplicity and basis are all stored there.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch

from attn_dft.checkpoints import checkpoint_payload, load_model
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL
from attn_dft.scf_training import (
    molecule_from_record,
    self_consistent_record,
    self_consistent_total_energy,
)
from attn_dft.training import split_reactions, validate_reaction_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--validation-dataset", default=None, type=Path)
    parser.add_argument("--init-checkpoint", required=True, type=Path)
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load an --init-checkpoint that holds more than tensors and "
                             "plain values; this executes code from the file")
    parser.add_argument("--output", default=Path("acha-xc-stage3.pt"), type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--lr", default=3.0e-5, type=float)
    parser.add_argument("--weight-decay", default=1.0e-6, type=float)
    parser.add_argument("--grad-clip", default=1.0, type=float)
    parser.add_argument("--refresh-every", default=1, type=int,
                        help="re-run the SCFs every this many steps (1 = exact)")
    parser.add_argument("--validation-fraction", default=0.2, type=float)
    parser.add_argument("--limit-reactions", default=None, type=int)
    parser.add_argument("--basis", default=None,
                        help="override the basis stored in the records")
    parser.add_argument("--grid-level", default=3, type=int)
    parser.add_argument("--conv-tol", default=1.0e-9, type=float,
                        help="tight by default: the stationarity argument is "
                             "first order in the residual density error")
    parser.add_argument("--max-cycle", default=100, type=int)
    parser.add_argument("--damping", default=0.0, type=float)
    return parser.parse_args()


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _species(reactions: list[dict]) -> list[str]:
    return sorted({key for reaction in reactions for key in reaction["stoich"]})


def _solve(model, molecules, names, args):
    """Converge every species; return records and the number that converged."""

    records = {}
    for name in names:
        records[name] = self_consistent_record(
            molecules[name], model, grid_level=args.grid_level,
            conv_tol=args.conv_tol, max_cycle=args.max_cycle, damping=args.damping,
        )
    converged = sum(record.converged for record in records.values())
    return records, converged


def _errors(model, records, reactions):
    """Signed reaction-energy errors (Hartree) over reactions whose species converged."""

    errors = []
    for reaction in reactions:
        keys = list(reaction["stoich"])
        if not all(records[key].converged for key in keys):
            continue
        predicted = sum(
            float(coefficient) * self_consistent_total_energy(model, records[key])
            for key, coefficient in reaction["stoich"].items()
        )
        target = torch.as_tensor(reaction["reference_energy"], dtype=predicted.dtype,
                                 device=predicted.device)
        errors.append(predicted - target)
    return torch.stack(errors) if errors else None


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = _device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)

    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    validate_reaction_dataset(dataset)
    reactions = list(dataset["reactions"])[: args.limit_reactions]
    if args.validation_dataset is None:
        train_reactions, validation_reactions = split_reactions(
            reactions, validation_fraction=args.validation_fraction, seed=args.seed
        )
        validation_molecules = dataset["molecules"]
    else:
        train_reactions = reactions
        validation = torch.load(args.validation_dataset, map_location="cpu", weights_only=False)
        validate_reaction_dataset(validation)
        validation_reactions = list(validation["reactions"])
        validation_molecules = validation["molecules"]

    model, config = load_model(args.init_checkpoint, device=device, dtype=dtype,
                               trusted=args.trust_checkpoint)
    print(f"# model configuration from {args.init_checkpoint}: {config}")
    molecules = {
        name: molecule_from_record(dataset["molecules"][name], basis=args.basis)
        for name in _species(train_reactions)
    }
    validation_mols = {
        name: molecule_from_record(validation_molecules[name], basis=args.basis)
        for name in _species(validation_reactions)
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    print("epoch,split,mae_kcal_mol,rmse_kcal_mol,n_reactions,converged,species,scf_seconds")
    best = float("inf")
    best_path = args.output.with_suffix(args.output.suffix + ".best")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = None
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        if records is None or (epoch - 1) % args.refresh_every == 0:
            records, converged = _solve(model, molecules, list(molecules), args)
        scf_seconds = time.perf_counter() - started
        model.train()
        order = list(train_reactions)
        rng.shuffle(order)
        optimizer.zero_grad()
        errors = _errors(model, records, order)
        if errors is None:
            raise RuntimeError("no training reaction had all of its species converged")
        loss = errors.pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        kcal = errors.detach() * HARTREE_TO_KCAL_PER_MOL
        print(f"{epoch},train,{float(kcal.abs().mean()):.6g},"
              f"{float(kcal.pow(2).mean().sqrt()):.6g},{kcal.numel()},"
              f"{converged},{len(molecules)},{scf_seconds:.1f}", flush=True)

        if validation_reactions:
            model.eval()
            started = time.perf_counter()
            held, held_converged = _solve(model, validation_mols, list(validation_mols), args)
            with torch.no_grad():
                held_errors = _errors(model, held, validation_reactions)
            if held_errors is not None:
                held_kcal = held_errors * HARTREE_TO_KCAL_PER_MOL
                mae = float(held_kcal.abs().mean())
                print(f"{epoch},validation,{mae:.6g},"
                      f"{float(held_kcal.pow(2).mean().sqrt()):.6g},{held_kcal.numel()},"
                      f"{held_converged},{len(validation_mols)},"
                      f"{time.perf_counter() - started:.1f}", flush=True)
                if mae < best:
                    best = mae
                    torch.save(checkpoint_payload(model, config, stage="self-consistent",
                                                  epoch=epoch, seed=args.seed), best_path)
    torch.save(checkpoint_payload(model, config, stage="self-consistent",
                                  epoch=args.epochs, seed=args.seed), args.output)
    print(f"saved,{args.output}")
    if best < float("inf"):
        print(f"best,{best_path},self_consistent_val_mae_kcal_mol,{best:.6g}")


if __name__ == "__main__":
    main()
