#!/usr/bin/env python3
"""Train ACHA on a frozen-density reaction dataset."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from attn_dft.checkpoints import (
    build_model as build_model_from_config,
    checkpoint_payload as shared_checkpoint_payload,
    load_model,
    model_config,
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


def config_from_args(args: argparse.Namespace) -> dict:
    """The resolved model configuration the command line describes."""

    return model_config(
        {
            **vars(args),
            "enforce_lieb_oxford": not args.no_lieb_oxford,
            "use_dispersion": args.dispersion and not args.no_dispersion,
        }
    )


def build_model(args: argparse.Namespace) -> torch.nn.Module:
    """The model the command line describes; see attn_dft.checkpoints."""

    return build_model_from_config(config_from_args(args))


def checkpoint_payload(
    model: torch.nn.Module, args: argparse.Namespace, epoch: int
) -> dict:
    # The full resolved configuration is written, so scripts/evaluate_acha.py
    # and scripts/train_stage3_scf.py rebuild exactly this model.
    return shared_checkpoint_payload(
        model, args.model_config, stage="frozen-density", epoch=epoch, seed=args.seed
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--validation-dataset", default=None, type=Path)
    parser.add_argument("--output", default=Path("acha_dft.pt"), type=Path)
    parser.add_argument("--init-checkpoint", default=None, type=Path)
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load an --init-checkpoint that holds more than tensors and "
                             "plain values; this executes code from the file")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--epochs", default=1000, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--lr", default=3.0e-4, type=float)
    parser.add_argument("--lr-after-decay", default=3.0e-5, type=float)
    parser.add_argument("--decay-epoch", default=150, type=int)
    parser.add_argument("--weight-decay", default=1.0e-6, type=float)
    parser.add_argument(
        "--scale-weight-decay", default=1.0e-6, type=float,
        help="weight decay for the hole-scale heads alone.  Raise it if ell "
             "drifts to its bounds while the loss plateaus, which is the "
             "signature of the soft (ell, Delta C) degeneracy",
    )
    parser.add_argument("--grad-clip", default=1.0, type=float)
    parser.add_argument("--loss", default="weighted", type=_loss_name, metavar="{weighted,mse,mae}")
    parser.add_argument("--energy-floor", default=1.0e-4, type=float)
    parser.add_argument("--validation-fraction", default=0.1, type=float)
    parser.add_argument("--limit-reactions", default=None, type=int)
    parser.add_argument("--limit-validation-reactions", default=None, type=int)
    parser.add_argument("--hidden-dim", default=None, type=int)
    parser.add_argument("--num-layers", default=None, type=int)
    # v2/v3 subtract two large numbers (E_pair against E_H) and v4 solves small
    # linear systems pointwise: float32 is not adequate for either.
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--gate-scale", default=4.0, type=float)
    parser.add_argument("--max-log-scale", default=0.5, type=float)
    parser.add_argument(
        "--deviation-scale", default=None, type=float,
        help="bound on the neural deviation; its meaning depends on the "
             "architecture (logit of Phi for semilocal-ac, default 4.0; "
             "fractional pair-factor change for hole, default 0.35)",
    )
    parser.add_argument(
        "--exchange-deviation-scale", default=0.15, type=float,
        help="semilocal-ac: bound on the exchange sub-model's shape deviation, "
             "as a fractional pair-factor change",
    )
    parser.add_argument("--no-lieb-oxford", action="store_true")
    parser.add_argument("--exchange-only", action="store_true")
    parser.add_argument("--patience", default=0, type=int,
                        help="stop after this many epochs without validation improvement (0 = off)")
    parser.add_argument(
        "--architecture", default="semilocal-ac", choices=["semilocal-ac", "hole", "bounded-mgga"],
        help="'semilocal-ac' (default) is the adiabatic-connection functional, which "
             "additionally uses v_hartree when the dataset provides it; 'hole' is the "
             "radial-hole functional; 'bounded-mgga' is the production functional, which "
             "scripts/fit_reactions.py fits to closed-shell molecules and atoms from "
             "compact tables",
    )
    parser.add_argument(
        "--lambda-head", default="transformer", choices=["transformer", "mlp"],
        help="semilocal-ac with --lambda-nodes > 0: 'mlp' replaces the token "
             "attention by an MLP with the same output parametrization (the "
             "control for the transformer)",
    )
    parser.add_argument(
        "--lambda-nodes", default=0, type=int,
        help="semilocal-ac only: >0 replaces the scalar interpolation head with "
             "a transformer over the coupling constant, on this many nodes",
    )
    parser.add_argument(
        "--nonlocal-mode", default="attf", choices=["attf", "density", "local"],
        help="'density' anchors attention on the density rather than on nuclei, "
             "which keeps E_xc a functional of n alone",
    )
    parser.add_argument("--attention-cutoff", default=4.0, type=float)
    parser.add_argument(
        "--dispersion", action="store_true",
        help="add the learned pairwise -C6/(r^6 + r0^6) term.  Off by default: it "
             "is indexed by nuclear charge and position, so trained on "
             "thermochemistry it can act as a bond-pair correction",
    )
    parser.add_argument("--no-dispersion", action="store_true",
                        help="kept for old command lines; dispersion is off unless --dispersion")
    parser.add_argument("--n-coupling-nodes", default=3, choices=[1, 2, 3, 4], type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = _device(args.device)
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=True)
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
        validation_dataset = torch.load(args.validation_dataset, map_location="cpu", weights_only=True)
        validate_reaction_dataset(validation_dataset)
        validation_reactions = list(validation_dataset["reactions"])
        if args.limit_validation_reactions is not None:
            validation_reactions = validation_reactions[: args.limit_validation_reactions]
    if not train_reactions:
        raise ValueError("training split is empty")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    if args.init_checkpoint is not None:
        # The checkpoint defines the model.  Rebuilding it from the command
        # line instead let any differing flag either fail the load or, worse,
        # load into a model that differed only in an unnamed hyperparameter.
        model, args.model_config = load_model(args.init_checkpoint, device=device, dtype=dtype,
                                              trusted=args.trust_checkpoint)
        print(f"# model configuration from {args.init_checkpoint}: {args.model_config}")
    else:
        args.model_config = config_from_args(args)
        model = build_model_from_config(args.model_config).to(device=device, dtype=dtype)
        print(f"# model configuration: {args.model_config}")
    # The pair (ell, Delta C) has a soft flat direction: a stretched correction
    # with a reduced amplitude is nearly the same hole as an unstretched one
    # with a larger amplitude.  That is not a physics error, but it can slow
    # optimization, the symptom being ell drifting towards its bounds while the
    # loss plateaus.  Putting the scale heads in their own group with a little
    # extra weight decay removes the degeneracy by preferring smaller |log ell|.
    transport = getattr(model, "transport", None)
    scale_parameters = (
        list(transport.scale_head_parameters())
        if transport is not None and hasattr(transport, "scale_head_parameters")
        else []
    )
    if scale_parameters and args.scale_weight_decay != args.weight_decay:
        scale_ids = {id(p) for p in scale_parameters}
        groups = [
            {"params": [p for p in model.parameters() if id(p) not in scale_ids],
             "weight_decay": args.weight_decay},
            {"params": scale_parameters, "weight_decay": args.scale_weight_decay},
        ]
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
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
