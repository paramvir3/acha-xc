#!/usr/bin/env python3
"""Stage 2: fit bounded-mgga to reaction energies.

Reads data sets from scripts/build_reaction_tables.py.  First it cross-validates every
--ridge value: each reaction is predicted by a functional fitted without it and without
its isomers.  Then it fits all reactions with the best value and writes a checkpoint for
experiments/check_bounded_mgga.py and scripts/train_stage3_scf.py.

The energies are those on r2SCAN's densities plus, from the response tables of the data
set, what the functional gains by finding its own densities, to second order.
scripts/evaluate_reactions.py computes the self-consistent energies themselves.

"beyond atoms" is the mean absolute error that remains when every element may shift by a
constant.  Such constants repair much of an atomization energy without improving any
reaction between molecules, so a useful functional must lower this number too.  "isomers"
is the mean absolute error of the energy differences between isomers in the data, where the
free atoms cancel exactly.

A negative "stability margin" means that rapid oscillations of the orbitals lower the
energy there (attn_dft.stability): self-consistent energies then depend on the basis.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from attn_dft.checkpoints import (
    build_model,
    checkpoint_payload,
    load_model,
    model_config,
)
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL
from attn_dft.reaction_fit import (
    ENERGY_FLOOR,
    AtomicReferenceTerm,
    ReactionEnergies,
    ReactionTerm,
    ResolutionTerm,
    StabilityTerm,
    error_summary,
    folds,
    gauss_newton_fit,
    kernel_estimate,
)
from attn_dft.reaction_tables import load_dataset
from attn_dft.stability import closed_shell_probes, polarized_probes, stability_margin, with_average
from attn_dft.stages import AnalyticConditionCase, hf_atom_cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="checkpoint (.pt)")
    parser.add_argument("--init-checkpoint", default=None, type=Path,
                        help="start from these parameters; by default from r2SCAN")
    parser.add_argument("--ridge", default="0.003",
                        help="comma-separated penalties on the squared distance of the "
                             "parameters from the start, (kcal/mol)^2; the best in "
                             "cross-validation is used.  Below 0.003 the gain of "
                             "self-consistency grows beyond what its second order describes")
    parser.add_argument("--atoms-weight", default=1.0, type=float,
                        help="weight of the exact exchange and correlation energies of the "
                             "atoms He-Ar; 0 to leave them out")
    parser.add_argument("--atom-cache", default=None, type=Path,
                        help="file to keep the Hartree-Fock atoms in between runs")
    parser.add_argument("--wall-weight", default=1000.0, type=float,
                        help="weight of the wall that keeps the energy stable against rapid "
                             "oscillations of the orbitals; 0 to leave it out")
    parser.add_argument("--resolution-weight", default=0.0, type=float,
                        help="weight of the penalty on features narrower than the mesh of the "
                             "tables, whose energies the fit would get wrong; 0 to leave it out")
    parser.add_argument("--energy-floor", default=ENERGY_FLOOR, type=float, help="hartree")
    parser.add_argument("--folds", default=5, type=int, help="0 to skip cross-validation")
    parser.add_argument("--kernel-reactions", default=1000, type=int,
                        help="estimate the limit of smooth meta-GGAs from at most this many "
                             "reactions, drawn at random; the time grows with the cube")
    parser.add_argument("--max-steps", default=100, type=int)
    parser.add_argument("--tolerance", default=1.0e-5, type=float,
                        help="stop when a step gains less than this fraction of the objective")
    parser.add_argument("--seed", default=0, type=int, help="network initialization and folds")
    parser.add_argument("--hidden-scale", default=3.0, type=float,
                        help="factor on the initial weights of the hidden layers; a larger one "
                             "lets the correction vary faster with s and alpha")
    parser.add_argument("--hidden-dim", default=None, type=int)
    parser.add_argument("--num-layers", default=None, type=int)
    parser.add_argument("--molecular-gain", default=1.0, type=float,
                        help="factor on the molecules' gain of self-consistency: what their "
                             "response tables miss, measured with scripts/evaluate_reactions.py")
    parser.add_argument("--only-fold", default=None, type=int,
                        help="fit without this fold only, and write that; to run folds side by side")
    parser.add_argument("--threads", default=1, type=int)
    return parser.parse_args()


def atomic_references(cache: Path | None, averaged: bool) -> tuple[AnalyticConditionCase, ...]:
    """The neutral atoms He-Ar of Stage 1, on a thousand points each."""

    if cache is not None and cache.exists():
        stored = torch.load(cache, weights_only=True)
        if averaged and "gamma_up" not in stored[0]["inputs"]:
            raise SystemExit(f"{cache} has no averaged density matrix; use another --atom-cache")
        return tuple(AnalyticConditionCase(**fields) for fields in stored)
    cases = hf_atom_cases(axial=True, averaged=averaged)
    if not cases:
        raise SystemExit("the atomic references need PySCF; use --atoms-weight 0 to leave them out")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save([vars(case) for case in cases], cache)
    return cases


def unstable_share(energies: ReactionEnergies, model: torch.nn.Module) -> tuple[float, float]:
    """Densities with a negative stability margin: share of the molecules' weight, electrons in atoms."""

    use = energies.contraction.abs().sum(dim=0, dtype=torch.float64)
    molecules = float(use[stability_margin(model, energies.node_inputs) < 0.0].sum() / use.sum())
    if not energies.species:
        return molecules, 0.0
    atoms = energies.atom_inputs
    electrons = atoms["quadrature_weights"] * (atoms["rho_up"] + atoms["rho_down"])
    return molecules, float(electrons[stability_margin(model, atoms) < 0.0].sum())


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    dataset = load_dataset(args.dataset)
    energies = ReactionEnergies(dataset, args.molecular_gain)
    count, averaged = len(energies), energies.mesh.averaged
    if dataset["dispersion"] is None:
        print("# warning: this data set has no dispersion energies; the fit will absorb them")
    if args.init_checkpoint is not None:
        start, config = load_model(args.init_checkpoint, dtype=torch.float64)
        if config["architecture"] != "bounded-mgga":
            raise SystemExit("Stage 2 on density tables needs a bounded-mgga checkpoint")
        if config["averaged_density_matrix"] and not averaged:
            raise SystemExit("this functional needs tables built with --averaged-density-matrix")
    else:
        config = model_config({"architecture": "bounded-mgga", "hidden_dim": args.hidden_dim,
                               "num_layers": args.num_layers, "averaged_density_matrix": averaged})
        torch.manual_seed(args.seed)
        start = build_model(config).to(torch.float64)
        for network in (start.exchange_network, start.correlation_network):
            # not the last layer: it is zero, which makes the start r2SCAN
            for layer in [m for m in network if isinstance(m, torch.nn.Linear)][:-1]:
                with torch.no_grad():
                    layer.weight.mul_(args.hidden_scale)
                    layer.bias.mul_(args.hidden_scale)
    initial = {key: value.clone() for key, value in start.state_dict().items()}

    def new_model() -> torch.nn.Module:
        model = build_model(config).to(torch.float64)
        model.load_state_dict(initial)
        return model

    atoms = []
    if args.atoms_weight > 0.0:
        atoms = [AtomicReferenceTerm(atomic_references(args.atom_cache, averaged), args.atoms_weight)]
    resolved = []
    if args.resolution_weight > 0.0:
        resolved = [ResolutionTerm(energies, args.resolution_weight, seed=args.seed)]
    walls = []
    if args.wall_weight > 0.0:
        walls = [StabilityTerm(with_average(points) if averaged else points, args.wall_weight)
                 for points in (closed_shell_probes(), polarized_probes())]

    def fit(rows: torch.Tensor, ridge: float) -> tuple[torch.nn.Module, int]:
        model = new_model()
        terms = [ReactionTerm(energies, rows, args.energy_floor), *atoms, *resolved, *walls]
        history = gauss_newton_fit(model, terms, ridge=ridge, max_steps=args.max_steps,
                                   tolerance=args.tolerance)
        return model, len(history)

    print(f"# {count} reactions, {energies.nodes.numel()} of {energies.mesh.size} mesh nodes used, "
          f"{energies.atom_index.numel()} points on {len(energies.species)} atoms")
    print("# errors in kcal/mol, energies on r2SCAN's densities"
          + (" plus the gain of self-consistency to second order" if energies.relaxes else ""))
    if args.only_fold is not None:
        part = folds(count, args.folds, args.seed, energies.groups)[args.only_fold]
        keep = torch.ones(count, dtype=torch.bool)
        keep[part] = False
        begin = time.perf_counter()
        ridge = float(args.ridge)
        model, steps = fit(torch.nonzero(keep).squeeze(-1), ridge)
        with torch.no_grad():
            errors, gains = energies.errors(model, part), energies.gains(model, part)
        print(f"fold {args.only_fold} left out  {error_summary(errors, energies.atom_counts[part])}  "
              f"(steps {steps}, {time.perf_counter() - begin:.0f} s)")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_payload(
            model, config, stage="reaction-energies-fold", seed=args.seed, ridge=ridge,
            molecular_gain=args.molecular_gain, resolution_weight=args.resolution_weight,
            fold=args.only_fold, left_out=part, errors=errors, gains=gains, steps=steps,
        ), args.output)
        return
    if not energies.relaxes:
        print("# warning: no response tables; the fit does not see what self-consistency changes")
    print(f"r2SCAN                     {error_summary(energies.base_error, energies.atom_counts)}")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(args.seed))
    sample = order[: args.kernel_reactions].sort().values
    estimate = kernel_estimate(
        energies, sample,
        folds(len(sample), args.folds, args.seed, [energies.groups[k] for k in sample.tolist()])
        if args.folds else None,
        energy_floor=args.energy_floor,
    )
    print(f"smooth meta-GGA, left out  {error_summary(estimate.errors, energies.atom_counts[sample])}  "
          f"({len(sample)} reactions without the gain, length {estimate.length:g}, "
          f"strength {estimate.strength:.1e})")

    ridges = [float(value) for value in args.ridge.split(",")]
    best = ridges[0]
    left_out, states = {}, {}
    if args.folds:
        omega = 1.0 / (args.energy_floor + energies.reference.abs() / HARTREE_TO_KCAL_PER_MOL)
        parts = folds(count, args.folds, args.seed, energies.groups)
        for ridge in ridges:
            begin = time.perf_counter()
            errors, gains, steps, states[ridge] = torch.empty(count), torch.zeros(count), [], []
            for part in parts:
                keep = torch.ones(count, dtype=torch.bool)
                keep[part] = False
                model, taken = fit(torch.nonzero(keep).squeeze(-1), ridge)
                with torch.no_grad():
                    errors[part] = energies.errors(model, part)
                    if energies.relaxes:
                        gains[part] = energies.gains(model, part)
                steps.append(taken)
                states[ridge].append(model.state_dict())
            left_out[ridge] = errors
            print(f"ridge {ridge:<9g} left out   {error_summary(errors, energies.atom_counts)}  "
                  f"(steps {steps}, {time.perf_counter() - begin:.0f} s)", flush=True)
            if energies.relaxes:
                print(f"{'':15} without the gain MAE {(errors - gains).abs().mean():.3f}; the gain "
                      f"changes {gains.abs().mean():.3f} on average, at most {gains.abs().max():.2f}",
                      flush=True)
        best = min(ridges, key=lambda r: float((omega * left_out[r].pow(2)).sum()))
    model, steps = fit(torch.arange(count), best)
    with torch.no_grad():
        errors = energies.errors(model)
    print(f"ridge {best:<9g} fitted     {error_summary(errors, energies.atom_counts)}  (steps {steps})")
    if atoms:
        with torch.no_grad():
            before, after = (float(atoms[0].residuals(m).pow(2).sum()) / args.atoms_weight
                             for m in (new_model(), model))
        print(f"atoms, exchange and correlation per electron, (mEh)^2: {before:.3f} -> {after:.3f}")
    unstable = [unstable_share(energies, m) for m in (new_model(), model)]
    print(f"densities with a negative stability margin: molecules {unstable[0][0]:.1e} -> "
          f"{unstable[1][0]:.1e} of the weight, atoms {unstable[0][1]:.1e} -> {unstable[1][1]:.1e} electrons")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model, config, stage="reaction-energies", seed=args.seed, ridge=best,
            atoms_weight=args.atoms_weight, energy_floor=args.energy_floor, reactions=energies.names,
            wall_weight=args.wall_weight, resolution_weight=args.resolution_weight,
            molecular_gain=args.molecular_gain, unstable_share=unstable[1],
            dataset={key: value for key, value in dataset["metadata"].items()},
            fitted_mae=float(errors.abs().mean()), r2scan_mae=float(energies.base_error.abs().mean()),
            left_out_mae=float(left_out[best].abs().mean()) if left_out else None,
            left_out_errors=left_out[best] if left_out else None,
            initial_state=initial, fold_states=states.get(best, []),
        ),
        args.output,
    )
    print(f"saved,{args.output}")


if __name__ == "__main__":
    main()
