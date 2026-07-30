#!/usr/bin/env python3
"""Pretrain ACHA-XC v4 on analytic exact conditions without external datasets.

The cases are hydrogenic 1s densities with the analytically known target
``E_xc = -E_H = -5Z/16`` and their fractional-spin partitions.  Conditions the
architecture satisfies by construction (the uniform-gas limit, spin-label
symmetry, size consistency) are *verified* rather than fitted -- optimizing an
identity can only inject noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from attn_dft import ACHARadialHoleFunctional
from attn_dft.stages import (
    make_analytic_condition_cases,
    train_exact_condition_epoch,
    verify_exact_conditions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("acha-xc-pretrained.pt"), type=Path)
    parser.add_argument("--epochs", default=400, type=int)
    parser.add_argument("--lr", default=1.0e-3, type=float)
    parser.add_argument("--hidden-dim", default=128, type=int)
    parser.add_argument("--num-layers", default=3, type=int)
    parser.add_argument("--coupling-nodes", default=3, choices=[1, 2, 3, 4], type=int)
    parser.add_argument("--nonlocal-mode", default="local", choices=["local", "attf"])
    parser.add_argument("--n-radial", default=48, type=int)
    parser.add_argument("--report-every", default=50, type=int)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_default_dtype(torch.float64)
    device = torch.device(args.device)
    model = ACHARadialHoleFunctional(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        nonlocal_mode=args.nonlocal_mode,
        n_coupling_nodes=args.coupling_nodes,
        use_dispersion=False,
    ).to(device=device, dtype=torch.float64)
    cases = make_analytic_condition_cases(n_radial=args.n_radial, device=device)

    print("# analytic conditions")
    for case in cases:
        print(f"#   {case.kind:16s} role={case.role:6s} "
              f"target={float(case.target_xc_energy):+.6f} Eh  {case.metadata}")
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "analytic-exact-condition-pretraining",
            "architecture": "acha-radial-v4",
            "model": "ACHARadialHoleFunctional",
            "dtype": "float64",
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "nonlocal_mode": args.nonlocal_mode,
            "n_coupling_nodes": args.coupling_nodes,
            "use_dispersion": False,
            "state_dict": model.state_dict(),
        },
        args.output,
    )
    print(f"saved,{args.output}")


if __name__ == "__main__":
    main()
