#!/usr/bin/env python3
"""Train ACHA on a frozen-density reaction dataset."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from attn_dft import (
    ACHAFunctionalCore,
    ACHARadialHoleFunctional,
    ACHAXCHoleFunctionalCore,
    ACHALowRankFunctionalCore,
)
from attn_dft.training import (
    evaluate_reactions,
    split_reactions,
    train_reaction_epoch,
    validate_reaction_dataset,
)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _loss_name(value: str) -> str:
    if value == "skala":
        return "weighted"
    if value in {"weighted", "mse", "mae"}:
        return value
    raise argparse.ArgumentTypeError("loss must be one of: weighted, mse, mae")


def build_model(args: argparse.Namespace) -> torch.nn.Module:
    if args.architecture == "acha-radial-v4":
        return ACHARadialHoleFunctional(
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            nonlocal_mode=args.nonlocal_mode if args.nonlocal_mode in {"attf", "local"} else "attf",
            attention_cutoff=args.attention_cutoff,
            n_coupling_nodes=args.n_coupling_nodes,
            gate_scale=args.uniform_gate_scale,
            max_log_scale=args.max_log_scale,
            deviation_scale=args.deviation_scale,
            enforce_lieb_oxford=not args.no_lieb_oxford,
            exchange_only=args.exchange_only,
            use_dispersion=not args.no_dispersion,
        )
    if args.architecture == "acha-lowrank-v3":
        return ACHALowRankFunctionalCore(
            hidden_dim=args.hidden_dim,
            rank=args.low_rank_rank,
            num_layers=args.num_layers,
            n_coupling_nodes=args.n_coupling_nodes,
            sinkhorn_iterations=args.sinkhorn_iterations,
            marginal_tolerance=args.marginal_tolerance,
            integer_spin_tolerance=args.integer_spin_tolerance,
            coulomb_chunk_size=args.sparse_pair_chunk_size,
            use_dispersion=not args.no_dispersion,
        )
    if args.architecture == "acha-hole-v2":
        return ACHAXCHoleFunctionalCore(
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            sinkhorn_iterations=args.sinkhorn_iterations,
            range_separation_omega=args.range_separation_omega,
            coulomb_softening=args.hole_coulomb_softening,
            pair_distance_gamma=args.hole_distance_gamma,
            pair_logit_amplitude=args.pair_logit_amplitude,
            cusp_radius=args.cusp_radius,
            uniform_gate_scale=args.uniform_gate_scale,
            use_opposite_spin_ueg_prior=not args.no_opposite_spin_ueg_prior,
            pair_cutoff=args.pair_cutoff,
            max_pair_neighbors=args.max_pair_neighbors,
            use_sparse_pair_transport=args.use_sparse_pair_transport,
            sparse_pair_chunk_size=args.sparse_pair_chunk_size,
            use_uniform_limit_correction=not args.no_uniform_limit_correction,
            use_dispersion=not args.no_dispersion,
        )
    return ACHAFunctionalCore(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        nonlocal_mode=args.nonlocal_mode,
        attention_cutoff=args.attention_cutoff,
        alpha_hf=args.alpha_hf,
        use_dispersion=not args.no_dispersion,
        hole_hidden_dim=args.hole_hidden_dim,
        hole_weight=args.hole_weight,
        hole_cutoff=args.hole_cutoff,
        hole_distance_gamma=args.hole_distance_gamma,
        hole_coulomb_softening=args.hole_coulomb_softening,
        hole_amplitude_scale=args.hole_amplitude_scale,
    )


def checkpoint_payload(model: torch.nn.Module, args: argparse.Namespace, epoch: int) -> dict:
    return {
        "state_dict": model.state_dict(),
        "model": (
            "ACHARadialHoleFunctional"
            if args.architecture == "acha-radial-v4"
            else "ACHALowRankFunctionalCore"
            if args.architecture == "acha-lowrank-v3"
            else "ACHAXCHoleFunctionalCore"
            if args.architecture == "acha-hole-v2"
            else "ACHAFunctionalCore"
        ),
        "architecture": args.architecture,
        "dtype": args.dtype,
        "max_log_scale": args.max_log_scale,
        "deviation_scale": args.deviation_scale,
        "enforce_lieb_oxford": not args.no_lieb_oxford,
        "exchange_only": args.exchange_only,
        "epoch": epoch,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "nonlocal_mode": args.nonlocal_mode,
        "attention_cutoff": args.attention_cutoff,
        "alpha_hf": args.alpha_hf,
        "hole_hidden_dim": args.hole_hidden_dim,
        "hole_weight": args.hole_weight,
        "hole_cutoff": args.hole_cutoff,
        "hole_distance_gamma": args.hole_distance_gamma,
        "hole_coulomb_softening": args.hole_coulomb_softening,
        "hole_amplitude_scale": args.hole_amplitude_scale,
        "use_dispersion": not args.no_dispersion,
        "sinkhorn_iterations": args.sinkhorn_iterations,
        "range_separation_omega": args.range_separation_omega,
        "pair_logit_amplitude": args.pair_logit_amplitude,
        "cusp_radius": args.cusp_radius,
        "uniform_gate_scale": args.uniform_gate_scale,
        "use_opposite_spin_ueg_prior": not args.no_opposite_spin_ueg_prior,
        "pair_cutoff": args.pair_cutoff,
        "max_pair_neighbors": args.max_pair_neighbors,
        "use_sparse_pair_transport": args.use_sparse_pair_transport,
        "sparse_pair_chunk_size": args.sparse_pair_chunk_size,
        "use_uniform_limit_correction": not args.no_uniform_limit_correction,
        "low_rank_rank": args.low_rank_rank,
        "n_coupling_nodes": args.n_coupling_nodes,
        "marginal_tolerance": args.marginal_tolerance,
        "integer_spin_tolerance": args.integer_spin_tolerance,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--validation-dataset", default=None, type=Path)
    parser.add_argument("--output", default=Path("acha_dft.pt"), type=Path)
    parser.add_argument("--init-checkpoint", default=None, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--epochs", default=1000, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--lr", default=3.0e-4, type=float)
    parser.add_argument("--lr-after-decay", default=3.0e-5, type=float)
    parser.add_argument("--decay-epoch", default=150, type=int)
    parser.add_argument("--weight-decay", default=1.0e-6, type=float)
    parser.add_argument("--grad-clip", default=1.0, type=float)
    parser.add_argument("--loss", default="weighted", type=_loss_name, metavar="{weighted,mse,mae}")
    parser.add_argument("--energy-floor", default=1.0e-4, type=float)
    parser.add_argument("--validation-fraction", default=0.1, type=float)
    parser.add_argument("--limit-reactions", default=None, type=int)
    parser.add_argument("--limit-validation-reactions", default=None, type=int)
    parser.add_argument("--hidden-dim", default=256, type=int)
    parser.add_argument("--num-layers", default=3, type=int)
    parser.add_argument(
        "--architecture",
        default="acha-radial-v4",
        choices=["acha-radial-v4", "acha-v1", "acha-hole-v2", "acha-lowrank-v3"],
    )
    # v2/v3 subtract two large numbers (E_pair against E_H) and v4 solves small
    # linear systems pointwise: float32 is not adequate for either.
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--max-log-scale", default=0.5, type=float)
    parser.add_argument("--deviation-scale", default=0.35, type=float)
    parser.add_argument("--no-lieb-oxford", action="store_true")
    parser.add_argument("--exchange-only", action="store_true")
    parser.add_argument("--patience", default=0, type=int,
                        help="stop after this many epochs without validation improvement (0 = off)")
    parser.add_argument(
        "--nonlocal-mode",
        default="attf",
        choices=["attf", "dense_integral", "dense_softmax", "local"],
    )
    parser.add_argument("--attention-cutoff", default=4.0, type=float)
    parser.add_argument("--alpha-hf", default=0.0, type=float)
    parser.add_argument("--no-dispersion", action="store_true")
    parser.add_argument("--hole-hidden-dim", default=128, type=int)
    parser.add_argument("--hole-weight", default=1.0, type=float)
    parser.add_argument("--hole-cutoff", default=None, type=float)
    parser.add_argument("--hole-distance-gamma", default=0.02, type=float)
    parser.add_argument("--hole-coulomb-softening", default=0.25, type=float)
    parser.add_argument("--hole-amplitude-scale", default=0.05, type=float)
    parser.add_argument("--sinkhorn-iterations", default=120, type=int)
    parser.add_argument("--range-separation-omega", default=0.3, type=float)
    parser.add_argument("--pair-logit-amplitude", default=0.5, type=float)
    parser.add_argument("--cusp-radius", default=0.5, type=float)
    parser.add_argument("--uniform-gate-scale", default=4.0, type=float)
    parser.add_argument("--no-opposite-spin-ueg-prior", action="store_true")
    parser.add_argument("--pair-cutoff", default=None, type=float)
    parser.add_argument("--max-pair-neighbors", default=None, type=int)
    parser.add_argument("--use-sparse-pair-transport", action="store_true")
    parser.add_argument("--sparse-pair-chunk-size", default=512, type=int)
    parser.add_argument("--no-uniform-limit-correction", action="store_true")
    parser.add_argument("--low-rank-rank", default=24, type=int)
    parser.add_argument("--n-coupling-nodes", default=3, choices=[1, 2, 3, 4], type=int)
    parser.add_argument("--marginal-tolerance", default=2.0e-6, type=float)
    parser.add_argument("--integer-spin-tolerance", default=1.0e-2, type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = _device(args.device)
    dataset = torch.load(args.dataset, map_location="cpu")
    validate_reaction_dataset(dataset)
    reactions = list(dataset["reactions"])
    if args.limit_reactions is not None:
        reactions = reactions[: args.limit_reactions]
    validation_dataset = dataset
    if args.validation_dataset is None:
        train_reactions, validation_reactions = split_reactions(
            reactions,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
    else:
        train_reactions = reactions
        validation_dataset = torch.load(args.validation_dataset, map_location="cpu")
        validate_reaction_dataset(validation_dataset)
        validation_reactions = list(validation_dataset["reactions"])
        if args.limit_validation_reactions is not None:
            validation_reactions = validation_reactions[: args.limit_validation_reactions]
    if not train_reactions:
        raise ValueError("training split is empty")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    model = build_model(args).to(device=device, dtype=dtype)
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        if checkpoint.get("architecture") not in {None, args.architecture}:
            raise ValueError(
                f"checkpoint architecture {checkpoint.get('architecture')!r} does not match "
                f"requested {args.architecture!r}"
            )
        model.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print("epoch,split,loss,mae_hartree,mae_kcal_mol,rmse_hartree,n_reactions")
    best_metric = float("inf")
    best_epoch = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_path = args.output.with_suffix(args.output.suffix + ".best")
    for epoch in range(1, args.epochs + 1):
        if epoch == args.decay_epoch + 1:
            for group in optimizer.param_groups:
                group["lr"] = args.lr_after_decay
        train_metrics = train_reaction_epoch(
            model=model,
            dataset=dataset,
            reactions=train_reactions,
            optimizer=optimizer,
            batch_size=args.batch_size,
            loss_type=args.loss,
            energy_floor=args.energy_floor,
            grad_clip=args.grad_clip,
            rng=rng,
        )
        print(
            f"{epoch},train,{train_metrics.loss:.8g},{train_metrics.mae_hartree:.8g},"
            f"{train_metrics.mae_kcal_mol:.8g},{train_metrics.rmse_hartree:.8g},"
            f"{train_metrics.n_reactions}"
        )
        if validation_reactions:
            validation_metrics = evaluate_reactions(
                model=model,
                dataset=validation_dataset,
                reactions=validation_reactions,
                batch_size=args.batch_size,
                loss_type=args.loss,
                energy_floor=args.energy_floor,
            )
            print(
                f"{epoch},validation,{validation_metrics.loss:.8g},"
                f"{validation_metrics.mae_hartree:.8g},"
                f"{validation_metrics.mae_kcal_mol:.8g},"
                f"{validation_metrics.rmse_hartree:.8g},"
                f"{validation_metrics.n_reactions}"
            )
            # Model selection.  Saving only the final epoch, as this script
            # previously did, reports whatever the last stochastic update
            # happened to produce rather than the best model.
            if validation_metrics.mae_hartree < best_metric:
                best_metric = validation_metrics.mae_hartree
                best_epoch = epoch
                torch.save(checkpoint_payload(model, args, epoch), best_path)
            elif args.patience > 0 and epoch - best_epoch >= args.patience:
                print(f"early_stop,{epoch},best_epoch,{best_epoch}")
                break
    torch.save(checkpoint_payload(model, args, args.epochs), args.output)
    print(f"saved,{args.output}")
    if best_epoch:
        print(f"best,{best_path},epoch,{best_epoch},val_mae_kcal_mol,"
              f"{best_metric * 627.5094740631:.6g}")


if __name__ == "__main__":
    main()
