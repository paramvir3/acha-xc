#!/usr/bin/env python3
"""Pretrain ACHA-XC v3 on analytic constraints without external datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from attn_dft import ACHALowRankFunctionalCore
from attn_dft.stages import make_analytic_condition_cases, train_exact_condition_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("acha-xc-pretrained.pt"), type=Path)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--lr", default=3.0e-4, type=float)
    parser.add_argument("--hidden-dim", default=64, type=int)
    parser.add_argument("--rank", default=12, type=int)
    parser.add_argument("--num-layers", default=2, type=int)
    parser.add_argument("--coupling-nodes", default=3, choices=[1, 2, 3, 4], type=int)
    parser.add_argument("--sinkhorn-iterations", default=300, type=int)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = ACHALowRankFunctionalCore(
        hidden_dim=args.hidden_dim,
        rank=args.rank,
        num_layers=args.num_layers,
        n_coupling_nodes=args.coupling_nodes,
        sinkhorn_iterations=args.sinkhorn_iterations,
        use_dispersion=False,
    ).to(device=device, dtype=torch.float64)
    cases = make_analytic_condition_cases(dtype=torch.float64, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print("epoch,exact_condition_loss")
    for epoch in range(1, args.epochs + 1):
        loss = train_exact_condition_epoch(model, optimizer, cases)
        print(f"{epoch},{loss:.10g}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "analytic-exact-condition-pretraining",
            "architecture": "acha-lowrank-v3",
            "model": "ACHALowRankFunctionalCore",
            "hidden_dim": args.hidden_dim,
            "low_rank_rank": args.rank,
            "num_layers": args.num_layers,
            "n_coupling_nodes": args.coupling_nodes,
            "sinkhorn_iterations": args.sinkhorn_iterations,
            "use_dispersion": False,
            "state_dict": model.state_dict(),
        },
        args.output,
    )
    print(f"saved,{args.output}")


if __name__ == "__main__":
    main()
