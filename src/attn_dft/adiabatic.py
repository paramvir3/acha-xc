r"""The functional's own adiabatic-connection curve, and its monotonicity.

For any density functional the coupling-constant integrand is fixed by uniform
coordinate scaling,

.. math::

    W_\lambda[n] = \frac{\partial}{\partial\lambda}
        \left[\lambda^2 E_{\rm xc}[n_{1/\lambda}]\right],
    \qquad n_\gamma(\mathbf r) = \gamma^3 n(\gamma\mathbf r),

and the exact ``W_\lambda`` decreases monotonically with ``lambda``.  The
functional's curve can therefore be evaluated, and the condition checked or
penalized, with nothing but the functional itself: no separate head is needed
(the lambda-curve head removed in Phase 1 predicted an auxiliary curve that did
not enter the energy).

On a grid, ``n_{1/lambda}`` is the same set of points moved to ``lambda r``,
with values ``n/lambda^3``, ``grad n/lambda^4``, ``tau/lambda^5`` and weights
``lambda^3 w``.
"""

from __future__ import annotations

from typing import Sequence

import torch

#: lambda nodes used by the monotonicity penalty, on the physical range (0, 1].
DEFAULT_COUPLING_NODES: tuple[float, ...] = (0.05, 0.2, 0.4, 0.6, 0.8, 1.0)

_DENSITY_POWERS = {
    "rho_up": 3, "rho_down": 3,
    "grad_rho_up": 4, "grad_rho_down": 4,
    "tau_up": 5, "tau_down": 5,
}


def scaled_density_inputs(inputs: dict, lam: torch.Tensor | float) -> dict:
    """Grid inputs of ``n_{1/lambda}``, from those of ``n``."""

    scaled = dict(inputs)
    for key, power in _DENSITY_POWERS.items():
        scaled[key] = inputs[key] / lam**power
    scaled["quadrature_weights"] = inputs["quadrature_weights"] * lam**3
    for key in ("grid_positions", "atom_positions"):
        if inputs.get(key) is not None:
            scaled[key] = inputs[key] * lam
    return scaled


def coupling_constant_curve(
    model: torch.nn.Module,
    inputs: dict,
    lambdas: Sequence[float] = DEFAULT_COUPLING_NODES,
    create_graph: bool = False,
) -> torch.Tensor:
    r"""``W_lambda`` of ``model`` at each ``lambda``, by automatic differentiation."""

    reference = inputs["rho_up"]
    values = []
    for value in lambdas:
        lam = torch.tensor(float(value), dtype=reference.dtype, device=reference.device,
                           requires_grad=True)
        energy = lam.pow(2) * model(**scaled_density_inputs(inputs, lam)).total_xc_energy
        (slope,) = torch.autograd.grad(energy, lam, create_graph=create_graph)
        values.append(slope)
    return torch.stack(values)


def ac_monotonicity_penalty(
    model: torch.nn.Module,
    inputs: dict,
    lambdas: Sequence[float] = DEFAULT_COUPLING_NODES,
) -> torch.Tensor:
    r"""``sum_k relu(W_{lambda_{k+1}} - W_{lambda_k})^2``: zero iff the curve
    decreases across the nodes.  Differentiable in the parameters."""

    curve = coupling_constant_curve(model, inputs, sorted(lambdas), create_graph=True)
    return torch.relu(curve[1:] - curve[:-1]).pow(2).sum()
