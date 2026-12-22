#!/usr/bin/env python3
"""Stage 1: pretrain ACHA-XC on exact atomic and analytic references.

``--architecture bounded-mgga`` (the default; :mod:`attn_dft.bounded_mgga`)
fits, separately, the Hartree-Fock exchange and the exact correlation energy of
the atoms He-Ar at their UHF densities, and the correlation of H- and H2
(:func:`attn_dft.stages.make_reference_energy_cases`).  The cations Li+ - Ar+
are held out for validation.  The untrained model is r2SCAN, so the
"before" column of every table is r2SCAN.  The loss is

    L = mean_a [ ((E_x - E_x^HF)/(N_a mEh))^2 + ((E_c - E_c^exact)/(N_a mEh))^2 ]
        + w mean_M [ (dTAE_M/(kcal/mol))^2 ],

with a over the fitted species and M over the penalized molecules.  dTAE_M is the
change of M's atomization energy from r2SCAN
(:func:`attn_dft.stages.atomization_drift`) and w is ``--atomization-weight``, 1
by default.

The older architectures keep their analytic Stage 1: hydrogenic 1s densities
with ``E_xc = -5Z/16``, fractional spin and two-electron singlets.

Conditions the architecture satisfies by construction (one electron, the
uniform gas, spin-label symmetry) are *verified* rather than fitted --
optimizing an identity can only inject noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from attn_dft.checkpoints import ARCHITECTURES, build_model, checkpoint_payload, model_config
from attn_dft.stages import (
    CATIONS,
    NEUTRAL_ATOMS,
    AnalyticConditionCase,
    atomization_drift,
    make_analytic_condition_cases,
    make_reference_energy_cases,
    reference_energy_errors,
    train_exact_condition_epoch,
    train_reference_energy_epoch,
    two_electron_correlation,
    verify_exact_conditions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("acha-xc-pretrained.pt"), type=Path)
    parser.add_argument("--epochs", default=400, type=int)
    parser.add_argument("--lr", default=1.0e-3, type=float)
    parser.add_argument("--hidden-dim", default=None, type=int)
    parser.add_argument("--num-layers", default=None, type=int)
    parser.add_argument(
        "--architecture", default=ARCHITECTURES[0], choices=list(ARCHITECTURES),
        help="must match the architecture Stage 2 will train; the checkpoint "
             "records it and train_acha.py --init-checkpoint rebuilds it",
    )
    parser.add_argument("--coupling-nodes", default=3, choices=[1, 2, 3, 4], type=int,
                        help="hole only")
    parser.add_argument("--nonlocal-mode", default="local", choices=["local", "attf", "density"])
    parser.add_argument("--attention-cutoff", default=4.0, type=float)
    parser.add_argument(
        "--dispersion", action="store_true",
        help="include the learned pairwise dispersion term (off by default); it "
             "is part of the parameter set, so enable it here if Stage 2 is to "
             "train it",
    )
    parser.add_argument(
        "--no-dispersion", action="store_true",
        help="kept for old command lines; dispersion is off unless --dispersion",
    )
    parser.add_argument("--seed", default=0, type=int, help="network initialization")
    parser.add_argument("--n-radial", default=48, type=int)
    parser.add_argument("--basis", default="aug-cc-pvqz", help="bounded-mgga: atom basis")
    parser.add_argument("--grid-level", default=3, type=int, help="bounded-mgga: atom grids")
    parser.add_argument("--fit-atoms", default=",".join(NEUTRAL_ATOMS),
                        help="bounded-mgga: comma-separated atoms or cations (Na+) to fit")
    parser.add_argument("--validation-atoms", default=",".join(CATIONS),
                        help="bounded-mgga: comma-separated held-out species ('' for none)")
    parser.add_argument(
        "--atomization-weight", default=1.0, type=float,
        help="bounded-mgga: weight of the penalty on the change of atomization energies "
             "from r2SCAN (kcal/mol, squared); 0 to fit the atoms alone",
    )
    parser.add_argument("--case-cache", default=None, type=Path,
                        help="bounded-mgga: file to keep the Hartree-Fock and PBE densities in "
                             "between runs; rebuilt when the settings that define them change")
    parser.add_argument("--atomization-basis", default="def2-tzvp",
                        help="bounded-mgga: basis of the PBE densities of the molecules whose "
                             "atomization energies are penalized and reported ('' for none)")
    parser.add_argument("--report-every", default=50, type=int)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_default_dtype(torch.float64)
    device = torch.device(args.device)
    config = model_config(
        {
            "architecture": args.architecture,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "nonlocal_mode": args.nonlocal_mode,
            "attention_cutoff": args.attention_cutoff,
            "n_coupling_nodes": args.coupling_nodes,
            "use_dispersion": args.dispersion and not args.no_dispersion,
        }
    )
    torch.manual_seed(args.seed)
    model = build_model(config).to(device=device, dtype=torch.float64)
    print(f"# model configuration: {config}")
    if config["architecture"] == "bounded-mgga":
        reference_energy_stage(model, config, args, device)
        return
    cases = make_analytic_condition_cases(n_radial=args.n_radial, device=device)

    print("# analytic conditions")
    for case in cases:
        print(f"#   {case.kind:16s} role={case.role:6s} "
              f"target={float(case.target_xc_energy):+.6f} Eh  {case.metadata}")
    for system, energy in two_electron_correlation(model, cases).items():
        print(f"# E_c({system}) before Stage 1: {1000 * energy:+.2f} mEh")
    print("epoch,exact_condition_loss")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        loss = train_exact_condition_epoch(model, optimizer, cases)
        print(f"{epoch},{loss:.10g}")
        if args.report_every and epoch % args.report_every == 0:
            for name, residual in verify_exact_conditions(model, cases).items():
                print(f"# residual,{epoch},{name},{residual:.6e}")

    print("# final residuals (Hartree)")
    for name, residual in verify_exact_conditions(model, cases).items():
        print(f"# {name:34s} {residual:.6e}")
    for system, energy in two_electron_correlation(model, cases).items():
        print(f"# E_c({system}) after Stage 1:  {1000 * energy:+.2f} mEh")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(model, config, stage="analytic-exact-condition-pretraining",
                           epoch=args.epochs),
        args.output,
    )
    print(f"saved,{args.output}")


def _atoms(text: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in text.split(",") if item.strip())


def _cached_cases(path: Path | None, settings: dict, device) -> tuple:
    """:func:`make_reference_energy_cases`, read from ``path`` if it holds these settings."""

    if path is not None and path.exists():
        stored = torch.load(path, map_location=device, weights_only=True)
        if stored["settings"] == settings:
            print(f"# densities read from {path}")
            return tuple(AnalyticConditionCase(**fields) for fields in stored["cases"])
    cases = make_reference_energy_cases(**settings, device=device)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": settings, "cases": [vars(case) for case in cases]}, path)
    return cases


def _rms(rows, role: str) -> tuple[float, float]:
    chosen = [row for row in rows if row[1] == role]
    if not chosen:
        return float("nan"), float("nan")
    return tuple(  # type: ignore[return-value]
        (sum(row[k] ** 2 for row in chosen) / len(chosen)) ** 0.5 for k in (2, 3)
    )


def reference_energy_stage(model, config, args, device) -> None:
    """Stage 1 for bounded-mgga: exchange and correlation of atoms, fitted separately."""

    # Fitted alone, the atoms raised the atomization energies of ten small
    # molecules by 5-35 kcal/mol (mean 18) from r2SCAN: closed-shell atoms
    # needed the largest correlation boost, and bonds are unpolarized.  The
    # penalty keeps r2SCAN's atomization energies until Stage 2 supplies
    # reaction data.
    cases = _cached_cases(args.case_cache, dict(
        fit_atoms=_atoms(args.fit_atoms), validation_atoms=_atoms(args.validation_atoms),
        basis=args.basis, grid_level=args.grid_level, n_radial=args.n_radial,
        atomization_basis=args.atomization_basis or None,
    ), device)
    for case in cases:
        print(f"#   {case.kind:16s} role={case.role:8s} target={float(case.target_xc_energy):+.6f} Eh "
              f"points={case.inputs['rho_up'].shape[0]}  {case.metadata.get('system', '')}")
    if not any(case.role == "fit" for case in cases):
        raise SystemExit("no fit cases: Stage 1 for bounded-mgga needs PySCF")
    before = reference_energy_errors(model, cases)
    weight = args.atomization_weight
    print("epoch,loss,fit_rms_Ex_mEh,fit_rms_Ec_mEh,validate_rms_Ex_mEh,validate_rms_Ec_mEh")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Cosine decay to zero: at a constant 1e-3 the held-out exchange RMS swung
    # between 7.6 and 12.0 mEh from one report to the next late in training.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    for epoch in range(1, args.epochs + 1):
        loss = train_reference_energy_epoch(model, optimizer, cases, atomization_weight=weight)
        schedule.step()
        if epoch == 1 or (args.report_every and epoch % args.report_every == 0) or epoch == args.epochs:
            rows = reference_energy_errors(model, cases)
            fit, held = _rms(rows, "fit"), _rms(rows, "validate")
            print(f"{epoch},{loss:.6g},{fit[0]:.3f},{fit[1]:.3f},{held[0]:.3f},{held[1]:.3f}", flush=True)
    after = reference_energy_errors(model, cases)
    print("# errors against E_x^HF and exact E_c, mEh; 'before' is r2SCAN")
    print(f"# {'system':8s} {'role':8s} {'before Ex':>9s} {'before Ec':>9s} {'after Ex':>9s} {'after Ec':>9s}")
    for (system, role, ex0, ec0), (_, _, ex1, ec1) in zip(before, after):
        print(f"# {system:8s} {role:8s} {ex0:+9.2f} {ec0:+9.2f} {ex1:+9.2f} {ec1:+9.2f}")
    with torch.no_grad():
        drift = atomization_drift(model, cases)
    if drift:
        print("# change of atomization energy from r2SCAN, kcal/mol (PBE densities)")
        for name, (role, value) in drift.items():
            print(f"# {name:8s} {role:8s} {float(value):+8.2f}")
    print("# verified and diagnostic cases: |E_xc - exact|, Hartree")
    verified = tuple(case for case in cases if case.role == "verify")
    for name, residual in verify_exact_conditions(model, verified).items():
        if not name.endswith(".spin_swap") and not name.startswith("atomization"):
            print(f"# {name:34s} {residual:.6e}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model, config, stage="reference-energy-pretraining", epoch=args.epochs, seed=args.seed,
            reference_errors_mEh=[list(row) for row in after],
            atomization_weight=weight,
            atomization_drift_kcal=[[name, role, float(value)] for name, (role, value) in drift.items()],
        ),
        args.output,
    )
    print(f"saved,{args.output}")


if __name__ == "__main__":
    main()
