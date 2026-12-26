"""Frozen-density training utilities for ACHA reaction-energy datasets."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch

from .constants import HARTREE_TO_KCAL_PER_MOL
from .model import ACHARadialHoleFunctional
from .vxc import model_accepts_input

REQUIRED_MOLECULE_FIELDS = (
    "base_energy",
    "rho_up",
    "rho_down",
    "grad_rho_up",
    "grad_rho_down",
    "tau_up",
    "tau_down",
    "grid_positions",
    "quadrature_weights",
    "atom_positions",
    "atomic_numbers",
)


@dataclass(frozen=True)
class ReactionMetrics:
    """Aggregate reaction-energy metrics."""

    loss: float
    mae_hartree: float
    mae_kcal_mol: float
    rmse_hartree: float
    n_reactions: int


def validate_reaction_dataset(dataset: dict[str, Any]) -> None:
    """Validate the minimal frozen-density reaction dataset schema."""

    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a dictionary")
    if "molecules" not in dataset or not isinstance(dataset["molecules"], dict):
        raise ValueError("dataset must contain a 'molecules' dictionary")
    if "reactions" not in dataset or not isinstance(dataset["reactions"], list):
        raise ValueError("dataset must contain a 'reactions' list")
    for mol_id, record in dataset["molecules"].items():
        missing = [field for field in REQUIRED_MOLECULE_FIELDS if field not in record]
        if missing:
            raise ValueError(f"molecule {mol_id!r} is missing fields: {missing}")
        n_grid = record["rho_up"].shape[0]
        one_dimensional = ("rho_down", "tau_up", "tau_down", "quadrature_weights")
        for field in one_dimensional:
            if record[field].shape[0] != n_grid:
                raise ValueError(f"molecule {mol_id!r} field {field!r} has inconsistent grid size")
        for field in ("grad_rho_up", "grad_rho_down", "grid_positions"):
            if record[field].shape != (n_grid, 3):
                raise ValueError(f"molecule {mol_id!r} field {field!r} must have shape [N, 3]")
        # Negative weights belong to the quadrature: PySCF's pruned grids have a few
        # per cent of them at levels 0, 2 and 3.
        weights = record["quadrature_weights"]
        if not bool((torch.isfinite(weights) & (weights != 0.0)).all()):
            raise ValueError(f"molecule {mol_id!r} has zero or non-finite quadrature weights")
    molecule_ids = set(dataset["molecules"])
    for index, reaction in enumerate(dataset["reactions"]):
        if "stoich" not in reaction or not isinstance(reaction["stoich"], dict):
            raise ValueError(f"reaction {index} must contain a stoich dictionary")
        if "reference_energy" not in reaction:
            raise ValueError(f"reaction {index} is missing reference_energy")
        missing_ids = set(reaction["stoich"]) - molecule_ids
        if missing_ids:
            raise ValueError(f"reaction {index} references unknown molecules: {sorted(missing_ids)}")


def _model_device_dtype(model: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    parameter = next(model.parameters())
    return parameter.device, parameter.dtype


def _float_tensor(value: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def _long_tensor(value: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.long)
    return torch.as_tensor(value, device=device, dtype=torch.long)


def molecule_total_energy(
    model: ACHARadialHoleFunctional,
    record: dict[str, Any],
) -> torch.Tensor:
    """Evaluate ``E_base + E_xc`` for one frozen-density molecular record."""

    device, dtype = _model_device_dtype(model)
    kwargs = {
        "rho_up": _float_tensor(record["rho_up"], device, dtype),
        "rho_down": _float_tensor(record["rho_down"], device, dtype),
        "grad_rho_up": _float_tensor(record["grad_rho_up"], device, dtype),
        "grad_rho_down": _float_tensor(record["grad_rho_down"], device, dtype),
        "tau_up": _float_tensor(record["tau_up"], device, dtype),
        "tau_down": _float_tensor(record["tau_down"], device, dtype),
        "grid_positions": _float_tensor(record["grid_positions"], device, dtype),
        "quadrature_weights": _float_tensor(record["quadrature_weights"], device, dtype),
        "atom_positions": _float_tensor(record["atom_positions"], device, dtype),
        "atomic_numbers": _long_tensor(record["atomic_numbers"], device),
    }
    # Every record from scripts/build_pyscf_frozen_density_dataset.py carries
    # hf_exchange_energy; only models that declare the argument receive it.
    if record.get("hf_exchange_energy") is not None and model_accepts_input(
        model, "hf_exchange_energy"
    ):
        kwargs["hf_exchange_energy"] = _float_tensor(record["hf_exchange_energy"], device, dtype)
    # The Hartree potential on the grid.  Supplying it turns fractional-charge
    # linearity from a 46 mEh error into an exact condition (see attn_dft.hartree),
    # so it is forwarded whenever the dataset carries it and the model accepts it.
    # shape [N] (total, fully polarized only) or [2, N] (spin resolved)
    if record.get("v_hartree") is not None and getattr(
        model, "accepts_hartree_potential", False
    ):
        kwargs["v_hartree"] = _float_tensor(record["v_hartree"], device, dtype)
    output = model(**kwargs)
    base_energy = _float_tensor(record["base_energy"], device, dtype)
    return base_energy + output.total_xc_energy


def reaction_prediction(
    model: ACHARadialHoleFunctional,
    molecules: dict[str, dict[str, Any]],
    reaction: dict[str, Any],
    cache: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Predict one reaction energy from stoichiometric molecular energies."""

    if cache is None:
        cache = {}
    device, dtype = _model_device_dtype(model)
    total = torch.zeros((), device=device, dtype=dtype)
    for mol_id, coefficient in reaction["stoich"].items():
        if mol_id not in cache:
            cache[mol_id] = molecule_total_energy(model, molecules[mol_id])
        total = total + float(coefficient) * cache[mol_id]
    return total


def reaction_batch_predictions(
    model: ACHARadialHoleFunctional,
    dataset: dict[str, Any],
    reactions: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict a batch of reaction energies and stack matching references."""

    device, dtype = _model_device_dtype(model)
    cache: dict[str, torch.Tensor] = {}
    predictions = [
        reaction_prediction(model, dataset["molecules"], reaction, cache=cache)
        for reaction in reactions
    ]
    references = [
        _float_tensor(reaction["reference_energy"], device, dtype)
        for reaction in reactions
    ]
    return torch.stack(predictions), torch.stack(references)


def reaction_loss_from_predictions(
    predictions: torch.Tensor,
    references: torch.Tensor,
    loss_type: str = "weighted",
    energy_floor: float = 1.0e-4,
) -> torch.Tensor:
    """Compute a reaction-energy loss in Hartree units."""

    error = predictions - references
    if loss_type in {"weighted", "skala"}:
        return torch.mean(error.pow(2) / (energy_floor + references.abs()))
    if loss_type == "mse":
        return torch.mean(error.pow(2))
    if loss_type == "mae":
        return torch.mean(error.abs())
    raise ValueError("loss_type must be 'weighted', 'skala', 'mse', or 'mae'")


def metrics_from_predictions(
    predictions: torch.Tensor,
    references: torch.Tensor,
    loss_type: str = "weighted",
    energy_floor: float = 1.0e-4,
) -> ReactionMetrics:
    """Compute scalar metrics from predicted and reference reaction energies."""

    loss = reaction_loss_from_predictions(
        predictions=predictions,
        references=references,
        loss_type=loss_type,
        energy_floor=energy_floor,
    )
    error = predictions - references
    mae_hartree = error.abs().mean()
    rmse_hartree = torch.sqrt(error.pow(2).mean())
    return ReactionMetrics(
        loss=float(loss.detach().cpu()),
        mae_hartree=float(mae_hartree.detach().cpu()),
        mae_kcal_mol=float((mae_hartree * HARTREE_TO_KCAL_PER_MOL).detach().cpu()),
        rmse_hartree=float(rmse_hartree.detach().cpu()),
        n_reactions=int(predictions.numel()),
    )


def train_reaction_epoch(
    model: ACHARadialHoleFunctional,
    dataset: dict[str, Any],
    reactions: list[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    loss_type: str = "skala",
    energy_floor: float = 1.0e-4,
    grad_clip: float | None = 1.0,
    rng: random.Random | None = None,
) -> ReactionMetrics:
    """Train for one shuffled frozen-density reaction epoch."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model.train()
    order = list(range(len(reactions)))
    if rng is None:
        random.shuffle(order)
    else:
        rng.shuffle(order)
    losses: list[torch.Tensor] = []
    all_predictions: list[torch.Tensor] = []
    all_references: list[torch.Tensor] = []
    for start in range(0, len(order), batch_size):
        batch = [reactions[index] for index in order[start : start + batch_size]]
        predictions, references = reaction_batch_predictions(model, dataset, batch)
        loss = reaction_loss_from_predictions(predictions, references, loss_type, energy_floor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(loss.detach())
        all_predictions.append(predictions.detach())
        all_references.append(references.detach())
    predictions = torch.cat(all_predictions)
    references = torch.cat(all_references)
    metrics = metrics_from_predictions(predictions, references, loss_type, energy_floor)
    mean_loss = torch.stack(losses).mean()
    return ReactionMetrics(
        loss=float(mean_loss.cpu()),
        mae_hartree=metrics.mae_hartree,
        mae_kcal_mol=metrics.mae_kcal_mol,
        rmse_hartree=metrics.rmse_hartree,
        n_reactions=metrics.n_reactions,
    )


@torch.no_grad()
def evaluate_reactions(
    model: ACHARadialHoleFunctional,
    dataset: dict[str, Any],
    reactions: list[dict[str, Any]],
    batch_size: int = 16,
    loss_type: str = "skala",
    energy_floor: float = 1.0e-4,
) -> ReactionMetrics:
    """Evaluate frozen-density reaction metrics."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model.eval()
    predictions_list: list[torch.Tensor] = []
    references_list: list[torch.Tensor] = []
    for start in range(0, len(reactions), batch_size):
        batch = reactions[start : start + batch_size]
        predictions, references = reaction_batch_predictions(model, dataset, batch)
        predictions_list.append(predictions)
        references_list.append(references)
    predictions = torch.cat(predictions_list)
    references = torch.cat(references_list)
    return metrics_from_predictions(predictions, references, loss_type, energy_floor)


def split_reactions(
    reactions: list[dict[str, Any]],
    validation_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split reaction records into train and validation lists."""

    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must satisfy 0 <= f < 1")
    indices = list(range(len(reactions)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_validation = int(round(len(indices) * validation_fraction))
    validation_indices = set(indices[:n_validation])
    train = [reaction for index, reaction in enumerate(reactions) if index not in validation_indices]
    validation = [reaction for index, reaction in enumerate(reactions) if index in validation_indices]
    return train, validation
