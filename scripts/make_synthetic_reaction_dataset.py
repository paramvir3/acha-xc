#!/usr/bin/env python3
"""Create a tiny synthetic frozen-density reaction dataset for smoke tests.

This dataset is not physical. It exists only to verify that the ACHA training
and evaluation pipeline runs end to end before real PySCF/GauXC data are ready.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from attn_dft import ACHARadialHoleFunctional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-molecules", default=6, type=int)
    parser.add_argument("--n-reactions", default=10, type=int)
    parser.add_argument("--n-grid", default=9, type=int)
    parser.add_argument("--seed", default=123, type=int)
    return parser.parse_args()


def make_molecule(index: int, n_grid: int, generator: torch.Generator) -> dict:
    n_atoms = 2 + (index % 2)
    atom_positions = torch.randn(n_atoms, 3, generator=generator)
    atomic_numbers = torch.tensor(([6, 1, 1][:n_atoms]), dtype=torch.long)
    weights = torch.rand(n_grid, generator=generator) + 0.1
    weights = weights / weights.sum()
    return {
        "base_energy": torch.tensor(-0.5 * index),
        "rho_up": torch.rand(n_grid, generator=generator) + 0.2,
        "rho_down": torch.rand(n_grid, generator=generator) + 0.2,
        "grad_rho_up": torch.randn(n_grid, 3, generator=generator) * 0.05,
        "grad_rho_down": torch.randn(n_grid, 3, generator=generator) * 0.05,
        "tau_up": torch.rand(n_grid, generator=generator) + 0.1,
        "tau_down": torch.rand(n_grid, generator=generator) + 0.1,
        "grid_positions": torch.randn(n_grid, 3, generator=generator),
        "quadrature_weights": weights,
        "atom_positions": atom_positions,
        "atomic_numbers": atomic_numbers,
    }


@torch.no_grad()
def molecule_total(model: ACHARadialHoleFunctional, record: dict) -> torch.Tensor:
    out = model(
        rho_up=record["rho_up"],
        rho_down=record["rho_down"],
        grad_rho_up=record["grad_rho_up"],
        grad_rho_down=record["grad_rho_down"],
        tau_up=record["tau_up"],
        tau_down=record["tau_down"],
        grid_positions=record["grid_positions"],
        quadrature_weights=record["quadrature_weights"],
        atom_positions=record["atom_positions"],
        atomic_numbers=record["atomic_numbers"],
    )
    return record["base_energy"] + out.total_xc_energy


def main() -> None:
    args = parse_args()
    if args.n_molecules < 2:
        raise ValueError("n-molecules must be at least 2")
    generator = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    molecules = {
        f"mol_{index}": make_molecule(index, args.n_grid, generator)
        for index in range(args.n_molecules)
    }
    # A randomized teacher: the heads are zero-initialized so the model starts
    # exactly at its LSDA anchor, which would make every reaction energy zero.
    teacher = ACHARadialHoleFunctional(
        hidden_dim=8,
        num_layers=1,
        nonlocal_mode="local",
        use_dispersion=False,
    )
    with torch.no_grad():
        for head in (
            teacher.transport.same_spin_head,
            teacher.transport.opposite_spin_head,
            teacher.transport.opposite_scale_head,
        ):
            head.weight.normal_(0.0, 0.5, generator=generator)
            head.bias.normal_(0.0, 0.5, generator=generator)
    molecular_totals = {
        mol_id: molecule_total(teacher, record)
        for mol_id, record in molecules.items()
    }
    molecule_ids = list(molecules)
    reactions = []
    for index in range(args.n_reactions):
        left = molecule_ids[index % len(molecule_ids)]
        right = molecule_ids[(index + 1) % len(molecule_ids)]
        reference = molecular_totals[right] - molecular_totals[left]
        reactions.append(
            {
                "stoich": {left: -1.0, right: 1.0},
                "reference_energy": reference.detach(),
            }
        )
    dataset = {
        "metadata": {
            "synthetic": True,
            "description": "Nonphysical smoke-test dataset generated from a tiny ACHA teacher.",
        },
        "molecules": molecules,
        "reactions": reactions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, args.output)
    print(f"saved synthetic dataset to {args.output}")


if __name__ == "__main__":
    main()
