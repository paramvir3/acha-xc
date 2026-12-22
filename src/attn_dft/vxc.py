"""Autograd functional derivatives for self-consistent ACHA-XC use."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

import torch

from .constants import DEFAULT_EPS


@dataclass(frozen=True)
class GridFunctionalDerivatives:
    """Grid-level functional derivatives of a full nonlocal XC energy.

    The returned fields satisfy the finite-grid variation

    ``delta E_xc = sum_i w_i [v_rho_i delta rho_i
       + v_grad_i dot delta grad rho_i + v_tau_i delta tau_i]``

    separately for up and down spin channels.
    """

    total_xc_energy: torch.Tensor
    differentiated_energy: torch.Tensor
    v_rho_up: torch.Tensor
    v_rho_down: torch.Tensor
    v_grad_rho_up: torch.Tensor
    v_grad_rho_down: torch.Tensor
    v_tau_up: torch.Tensor
    v_tau_down: torch.Tensor
    #: The two parts of ``total_xc_energy`` for a model that reports them: the
    #: energy density at every grid point, and the dispersion energy, which is
    #: not a grid sum.  They let a caller sum the energy in higher precision.
    xc_energy_density: torch.Tensor | None = None
    dispersion_energy: torch.Tensor | None = None


def model_accepts_input(model: torch.nn.Module, name: str) -> bool:
    """Whether ``model.forward`` takes the optional input ``name``.

    Datasets and SCF drivers carry optional context that only some functionals
    consume.  ``hf_exchange_energy`` is the case that mattered: the dataset
    builder stores it in every record and the SCF adapter always passed it, but
    :class:`~attn_dft.ac_interpolation.SemilocalACFunctional` -- the production
    functional, which builds its own exchange endpoint -- has no such argument.
    Every frozen-density training step and every SCF iteration with that model
    raised ``TypeError``, and no test noticed because the tests built their own
    records without the field and ran the SCF only with the hole model.

    Routing an optional input by the signature it is going to meet is explicit
    about the interface rather than tolerant of a mistake: a model that should
    consume an input but does not declare it is visibly wrong in its signature.
    """

    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtin forwards
        return False
    if name in parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def _clone_with_grad(value: torch.Tensor) -> torch.Tensor:
    return value.detach().clone().requires_grad_(True)


def _as_float_tensor(value: Any, like: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(dtype=like.dtype, device=like.device)
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def _as_long_tensor(value: Any, like: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(dtype=torch.long, device=like.device)
    return torch.as_tensor(value, dtype=torch.long, device=like.device)


def grid_functional_derivatives(
    model: torch.nn.Module,
    *,
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
    atom_positions: torch.Tensor | None = None,
    atomic_numbers: torch.Tensor | None = None,
    hf_exchange_energy: torch.Tensor | float | None = None,
    create_graph: bool = False,
    energy_component: str = "total_xc_energy",
    block_size: int | None = None,
) -> GridFunctionalDerivatives:
    """Differentiate a full-grid ACHA-XC energy with respect to MGGA variables.

    This is the mathematical core needed for self-consistent use. A nonlocal
    model must see the whole quadrature grid at once; differentiating independent
    grid blocks would give the wrong functional derivative for attention and
    pair-density terms.

    A *pointwise* model (``model.pointwise``, true without a nonlocal block) has
    ``E = sum_i w_i e(x_i)``, so its energy and potential are exactly the sums
    and concatenations of independent blocks.  With ``block_size`` set, such a
    model is evaluated ``block_size`` points at a time: peak memory then scales
    with the block instead of the grid.  The atom-pair dispersion term, which
    does not depend on the density, is added once.  ``block_size`` is ignored
    for a model that is not pointwise.
    """

    if (
        block_size is not None
        and getattr(model, "pointwise", False)
        and rho_up.shape[0] > block_size
        and hf_exchange_energy is None
    ):
        return _blocked_functional_derivatives(
            model,
            block_size=block_size,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            atom_positions=atom_positions,
            atomic_numbers=atomic_numbers,
            create_graph=create_graph,
            energy_component=energy_component,
        )

    # Negative weights are legitimate quadrature weights: PySCF's default
    # NWChem-pruned grids use Lebedev rules with negative weights at levels 2-3,
    # and discarding those points biased every integral (H2O integrated to
    # 10.10 electrons on a level-3 grid).  Only an exactly zero weight is
    # unusable, because the potential below is the gradient divided by w.  The
    # test is made in the working precision, where a tiny weight can round to 0.
    weights = _as_float_tensor(quadrature_weights, rho_up)
    if torch.any(weights == 0.0):
        raise ValueError("functional derivatives require nonzero quadrature weights")
    rho_up_var = _clone_with_grad(rho_up)
    rho_down_var = _clone_with_grad(rho_down)
    grad_up_var = _clone_with_grad(grad_rho_up)
    grad_down_var = _clone_with_grad(grad_rho_down)
    tau_up_var = _clone_with_grad(tau_up)
    tau_down_var = _clone_with_grad(tau_down)
    inputs = dict(
        rho_up=rho_up_var,
        rho_down=rho_down_var,
        grad_rho_up=grad_up_var,
        grad_rho_down=grad_down_var,
        tau_up=tau_up_var,
        tau_down=tau_down_var,
        grid_positions=_as_float_tensor(grid_positions, rho_up_var),
        quadrature_weights=weights,
        atom_positions=None if atom_positions is None else _as_float_tensor(atom_positions, rho_up_var),
        atomic_numbers=None if atomic_numbers is None else _as_long_tensor(atomic_numbers, rho_up_var),
    )
    # Optional context goes only to a model that declares it; see
    # model_accepts_input for the failure this prevents.
    if hf_exchange_energy is not None and model_accepts_input(model, "hf_exchange_energy"):
        inputs["hf_exchange_energy"] = hf_exchange_energy
    output = model(**inputs)
    variables = (
        rho_up_var,
        rho_down_var,
        grad_up_var,
        grad_down_var,
        tau_up_var,
        tau_down_var,
    )
    energy = getattr(output, energy_component, None)
    if energy is None or not torch.is_tensor(energy):
        raise ValueError(f"model output does not provide tensor energy component {energy_component!r}")
    gradients = torch.autograd.grad(
        energy,
        variables,
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    gradients = tuple(
        torch.zeros_like(variable) if gradient is None else gradient
        for variable, gradient in zip(variables, gradients)
    )
    weight_1d = weights  # nonzero (checked above) and of either sign
    return GridFunctionalDerivatives(
        total_xc_energy=output.total_xc_energy,
        differentiated_energy=energy,
        v_rho_up=gradients[0] / weight_1d,
        v_rho_down=gradients[1] / weight_1d,
        v_grad_rho_up=gradients[2] / weight_1d.unsqueeze(-1),
        v_grad_rho_down=gradients[3] / weight_1d.unsqueeze(-1),
        v_tau_up=gradients[4] / weight_1d,
        v_tau_down=gradients[5] / weight_1d,
        xc_energy_density=getattr(output, "xc_energy_density", None),
        dispersion_energy=getattr(output, "dispersion_energy", None),
    )


def _blocked_functional_derivatives(
    model: torch.nn.Module,
    *,
    block_size: int,
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
    atom_positions: torch.Tensor | None,
    atomic_numbers: torch.Tensor | None,
    create_graph: bool,
    energy_component: str,
) -> GridFunctionalDerivatives:
    """Pointwise model, evaluated block by block; see grid_functional_derivatives."""

    if block_size < 1:
        raise ValueError("block_size must be positive")
    total = None
    differentiated = None
    fields: list[list[torch.Tensor]] = [[] for _ in range(6)]
    densities: list[torch.Tensor | None] = []
    for start in range(0, rho_up.shape[0], block_size):
        block = slice(start, start + block_size)
        # No atoms: the dispersion term is not a grid sum and is added once
        # below.  A pointwise model reads nothing else from them.
        part = grid_functional_derivatives(
            model,
            rho_up=rho_up[block],
            rho_down=rho_down[block],
            grad_rho_up=grad_rho_up[block],
            grad_rho_down=grad_rho_down[block],
            tau_up=tau_up[block],
            tau_down=tau_down[block],
            grid_positions=grid_positions[block],
            quadrature_weights=quadrature_weights[block],
            create_graph=create_graph,
            energy_component=energy_component,
        )
        energy = part.total_xc_energy if create_graph else part.total_xc_energy.detach()
        component = (
            part.differentiated_energy if create_graph else part.differentiated_energy.detach()
        )
        total = energy if total is None else total + energy
        differentiated = component if differentiated is None else differentiated + component
        for store, value in zip(
            fields,
            (part.v_rho_up, part.v_rho_down, part.v_grad_rho_up,
             part.v_grad_rho_down, part.v_tau_up, part.v_tau_down),
        ):
            store.append(value if create_graph else value.detach())
        density = part.xc_energy_density
        densities.append(density if create_graph or density is None else density.detach())
    dispersion = getattr(model, "dispersion", None)
    extra = None
    if dispersion is not None and atom_positions is not None and atomic_numbers is not None:
        like = total
        extra = dispersion(
            _as_long_tensor(atomic_numbers, like), _as_float_tensor(atom_positions, like)
        )
        total = total + extra
        if energy_component == "total_xc_energy":
            differentiated = differentiated + extra
    v = [torch.cat(store, dim=0) for store in fields]
    return GridFunctionalDerivatives(
        total_xc_energy=total,
        differentiated_energy=differentiated,
        v_rho_up=v[0],
        v_rho_down=v[1],
        v_grad_rho_up=v[2],
        v_grad_rho_down=v[3],
        v_tau_up=v[4],
        v_tau_down=v[5],
        xc_energy_density=None if densities[0] is None else torch.cat(densities, dim=0),
        dispersion_energy=extra,
    )
