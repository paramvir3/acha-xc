#!/usr/bin/env python3
"""Evaluate a trained ACHA checkpoint on frozen-density reactions."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from attn_dft.checkpoints import load_model, read_checkpoint
from attn_dft.training import evaluate_reactions, validate_reaction_dataset


def _loss_name(value: str) -> str:
    if value == "skala":
        return "weighted"
    if value in {"weighted", "mse", "mae"}:
        return value
    raise argparse.ArgumentTypeError("loss must be one of: weighted, mse, mae")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--loss", default="weighted", type=_loss_name, metavar="{weighted,mse,mae}")
    parser.add_argument("--energy-floor", default=1.0e-4, type=float)
    parser.add_argument("--dtype", default=None, choices=["float64", "float32"],
                        help="defaults to the dtype recorded in the checkpoint")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load a checkpoint that holds more than tensors and plain "
                             "values; this executes code from the file")
    return parser.parse_args()


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    device = _device(args.device)
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=True)
    validate_reaction_dataset(dataset)
    checkpoint = read_checkpoint(args.checkpoint, trusted=args.trust_checkpoint)
    dtype_name = args.dtype or checkpoint.get("dtype", "float64")
    dtype = torch.float64 if dtype_name == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    # Rebuilds the architecture the checkpoint records and loads its weights.
    # The previous version did neither, and so evaluated an untrained model.
    model, config = load_model(checkpoint, device=device, dtype=dtype)
    model.eval()
    print(f"# {config['architecture']} from {args.checkpoint}")
    metrics = evaluate_reactions(
        model=model,
        dataset=dataset,
        reactions=list(dataset["reactions"]),
        batch_size=args.batch_size,
        loss_type=args.loss,
        energy_floor=args.energy_floor,
    )
    print("split,loss,mae_hartree,mae_kcal_mol,rmse_hartree,n_reactions")
    print(
        f"all,{metrics.loss:.8g},{metrics.mae_hartree:.8g},"
        f"{metrics.mae_kcal_mol:.8g},{metrics.rmse_hartree:.8g},{metrics.n_reactions}"
    )


if __name__ == "__main__":
    main()
