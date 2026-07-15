"""Staged objectives for constraint, frozen-density, and SCF supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .constants import PI
from .coulomb import PhysicalCoulombOperator
from .energy import spin_lda_xc_energy_density


@dataclass(frozen=True)
class AnalyticConditionCase:
    """A small analytic density case used before chemistry-data fitting."""

    kind: str
    inputs: dict[str, torch.Tensor]
    target_xc_energy: torch.Tensor


@dataclass(frozen=True)
class SelfConsistentTargets:
    """Optional reference observables for final self-consistent fitting.

    The public TAE25 labels provide only ``energy``.  Density and force fields
    are optional because they cannot be inferred from an energy-only dataset.
    """

    energy: torch.Tensor
    density: torch.Tensor | None = None
    forces: torch.Tensor | None = None


def make_analytic_condition_cases(
    *,
    n_grid: int = 8,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[AnalyticConditionCase, ...]:
    """Create no-external-data one-electron and uniform-gas calibration cases."""

    if n_grid < 3:
        raise ValueError("n_grid must be at least three")
    device = torch.device(device)
    coordinate = torch.linspace(-1.2, 1.2, n_grid, dtype=dtype, device=device)
    positions = torch.stack([coordinate, torch.zeros_like(coordinate), torch.zeros_like(coordinate)], dim=-1)
    weights = torch.ones(n_grid, dtype=dtype, device=device) / n_grid
    shape = torch.exp(-coordinate.pow(2))
    rho_up = shape / torch.sum(weights * shape)
    rho_down = torch.zeros_like(rho_up)
    zero_grad = torch.zeros(n_grid, 3, dtype=dtype, device=device)
    tau = torch.clamp(rho_up.pow(5.0 / 3.0), min=1.0e-10)
    mass = weights * rho_up
    one_electron_target = -PhysicalCoulombOperator(positions, weights).hartree(mass)
    one = AnalyticConditionCase(
        kind="one_electron",
        inputs={
            "rho_up": rho_up,
            "rho_down": rho_down,
            "grad_rho_up": zero_grad,
            "grad_rho_down": zero_grad,
            "tau_up": tau,
            "tau_down": torch.zeros_like(tau),
            "grid_positions": positions,
            "quadrature_weights": weights,
        },
        target_xc_energy=one_electron_target,
    )
    rho_up_uniform = torch.ones(n_grid, dtype=dtype, device=device)
    rho_down_uniform = torch.ones(n_grid, dtype=dtype, device=device)
    tau_prefactor = (3.0 / 10.0) * (6.0 * PI**2) ** (2.0 / 3.0)
    tau_uniform = tau_prefactor * rho_up_uniform.pow(5.0 / 3.0)
    uniform = AnalyticConditionCase(
        kind="uniform_gas",
        inputs={
            "rho_up": rho_up_uniform,
            "rho_down": rho_down_uniform,
            "grad_rho_up": zero_grad,
            "grad_rho_down": zero_grad,
            "tau_up": tau_uniform,
            "tau_down": tau_uniform,
            "grid_positions": positions,
            "quadrature_weights": weights,
        },
        target_xc_energy=torch.sum(
            spin_lda_xc_energy_density(rho_up_uniform, rho_down_uniform) * weights
        ),
    )
    return one, uniform


def exact_condition_loss(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
    spin_swap_weight: float = 1.0,
) -> torch.Tensor:
    """Energy and spin-label constraints for analytic pretraining.

    The one-electron target uses the same physical grid Coulomb operator as the
    model.  The uniform target is the LSDA/PZ81 reference.  Neither target
    requires QMC data or any external chemistry dataset.
    """

    losses = []
    for case in cases:
        output = model(**case.inputs)
        losses.append((output.total_xc_energy - case.target_xc_energy).pow(2))
        swapped = model(
            rho_up=case.inputs["rho_down"],
            rho_down=case.inputs["rho_up"],
            grad_rho_up=case.inputs["grad_rho_down"],
            grad_rho_down=case.inputs["grad_rho_up"],
            tau_up=case.inputs["tau_down"],
            tau_down=case.inputs["tau_up"],
            grid_positions=case.inputs["grid_positions"],
            quadrature_weights=case.inputs["quadrature_weights"],
        )
        losses.append(spin_swap_weight * (output.total_xc_energy - swapped.total_xc_energy).pow(2))
    return torch.stack(losses).mean()


def train_exact_condition_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cases: tuple[AnalyticConditionCase, ...],
    grad_clip: float | None = 1.0,
) -> float:
    """Run one analytic exact-condition pretraining update."""

    model.train()
    loss = exact_condition_loss(model, cases)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu())


def self_consistent_supervision_loss(
    prediction: dict[str, torch.Tensor],
    target: SelfConsistentTargets,
    *,
    density_weight: float = 1.0,
    force_weight: float = 1.0,
) -> torch.Tensor:
    """Combine energy, density, and force losses from a differentiable SCF host.

    This objective intentionally does not invent density or force labels.  A
    caller may provide energy-only SKALA/TAE25 supervision now and add the
    optional observables when a differentiable KS host or reference data is
    available.
    """

    if "energy" not in prediction:
        raise ValueError("self-consistent prediction must contain an energy tensor")
    loss = (prediction["energy"] - target.energy).pow(2)
    if target.density is not None:
        if "density" not in prediction:
            raise ValueError("density target was supplied but prediction has no density")
        loss = loss + density_weight * torch.mean((prediction["density"] - target.density).pow(2))
    if target.forces is not None:
        if "forces" not in prediction:
            raise ValueError("force target was supplied but prediction has no forces")
        loss = loss + force_weight * torch.mean((prediction["forces"] - target.forces).pow(2))
    return loss


def self_consistent_target_from_record(record: dict[str, Any]) -> SelfConsistentTargets:
    """Read optional SCF observables from a local training record."""

    if "reference_energy" not in record:
        raise ValueError("self-consistent record requires reference_energy")
    return SelfConsistentTargets(
        energy=torch.as_tensor(record["reference_energy"]),
        density=None if record.get("reference_density") is None else torch.as_tensor(record["reference_density"]),
        forces=None if record.get("reference_forces") is None else torch.as_tensor(record["reference_forces"]),
    )
