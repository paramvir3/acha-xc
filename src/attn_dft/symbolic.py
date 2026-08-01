r"""Symbolic regression of the learned interpolation field.

A neural checkpoint is not a functional the community can use.  What gets
adopted is a closed-form expression that can be typed into ``libxc`` in an
afternoon --- PBE and SCAN are a handful of lines each.  The architecture of
:mod:`attn_dft.ac_interpolation` was chosen with this in mind: the network
predicts a *single bounded scalar field* :math:`\Phi\in(0,1)` from a handful of
bounded descriptors, which is exactly the kind of object symbolic regression can
recover.

The fit is performed on the logit,

.. math::  \ell = \log\frac{\Phi}{1-\Phi},

so that any expression whatsoever maps back into :math:`\Phi\in(0,1)` and the
adiabatic-connection bounds survive the distillation.  This is the point: a
sloppy symbolic fit degrades *accuracy*, never *physics*.

The method is orthogonal matching pursuit over a fixed library of terms built
from the descriptors.  It returns the sparsest expression meeting a tolerance,
together with its coefficients, so the result is directly printable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class SymbolicModel:
    """A sparse linear model over a named function library."""

    names: tuple[str, ...]
    coefficients: torch.Tensor
    intercept: float
    residual: float
    r_squared: float

    def expression(self, digits: int = 6) -> str:
        """Return the fitted expression as a printable string."""

        parts = [f"{self.intercept:+.{digits}g}"]
        for name, coefficient in zip(self.names, self.coefficients):
            parts.append(f"{float(coefficient):+.{digits}g}*{name}")
        return "logit(Phi) = " + " ".join(parts)

    def __call__(self, library: torch.Tensor) -> torch.Tensor:
        """Evaluate the logit from a design matrix of library terms."""

        return self.intercept + library @ self.coefficients


def default_library(
    descriptors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, tuple[str, ...]]:
    r"""Build a design matrix from bounded descriptors.

    The terms are deliberately simple and dimensionless: each descriptor, its
    square, and the pairwise products.  Everything is already bounded in
    ``[-1, 1]`` by construction (see
    :func:`attn_dft.radial_hole.bounded_scaling_features`), so no column
    scaling is needed and the design matrix is well conditioned.
    """

    names: list[str] = []
    columns: list[torch.Tensor] = []
    keys = sorted(descriptors)
    for key in keys:
        columns.append(descriptors[key])
        names.append(key)
    for key in keys:
        columns.append(descriptors[key] ** 2)
        names.append(f"{key}^2")
    for i, first in enumerate(keys):
        for second in keys[i + 1 :]:
            columns.append(descriptors[first] * descriptors[second])
            names.append(f"{first}*{second}")
    return torch.stack(columns, dim=-1), tuple(names)


def orthogonal_matching_pursuit(
    library: torch.Tensor,
    target: torch.Tensor,
    names: tuple[str, ...],
    max_terms: int = 6,
    tolerance: float = 1.0e-3,
    weights: torch.Tensor | None = None,
) -> SymbolicModel:
    r"""Greedy sparse regression: pick terms one at a time by correlation.

    At each step the term most correlated with the current residual is added and
    the coefficients of all selected terms are refit by weighted least squares.
    Stops when ``max_terms`` is reached or the relative residual falls below
    ``tolerance``.

    ``weights`` should be the quadrature weights times the density when the fit
    is over grid points, so that vacuum regions -- where :math:`\Phi` is
    irrelevant and badly determined -- do not dominate the objective.
    """

    if library.ndim != 2 or target.ndim != 1 or library.shape[0] != target.shape[0]:
        raise ValueError("library must be [n_samples, n_terms] and target [n_samples]")
    if library.shape[1] != len(names):
        raise ValueError("names must label every library column")
    if max_terms < 1:
        raise ValueError("max_terms must be positive")

    weight = torch.ones_like(target) if weights is None else weights.clamp(min=0.0)
    root = torch.sqrt(weight).unsqueeze(-1)
    design = library * root
    response = target * root.squeeze(-1)
    # centre so that the intercept is handled separately and never selected
    mean_design = design.mean(dim=0, keepdim=True)
    mean_response = response.mean()
    centred_design = design - mean_design
    centred_response = response - mean_response

    total = torch.sum(centred_response.pow(2)).clamp(min=1.0e-30)
    selected: list[int] = []
    residual = centred_response.clone()
    coefficients = torch.zeros(0, dtype=library.dtype, device=library.device)
    for _ in range(min(max_terms, library.shape[1])):
        norms = centred_design.pow(2).sum(dim=0).clamp(min=1.0e-30).sqrt()
        score = (centred_design * residual.unsqueeze(-1)).sum(dim=0).abs() / norms
        score[torch.tensor(selected, dtype=torch.long, device=library.device)] = -1.0 if selected else score[
            torch.tensor(selected, dtype=torch.long, device=library.device)
        ]
        for index in selected:
            score[index] = -1.0
        best = int(torch.argmax(score))
        selected.append(best)
        columns = centred_design[:, selected]
        coefficients = torch.linalg.lstsq(columns, centred_response.unsqueeze(-1)).solution.squeeze(-1)
        residual = centred_response - columns @ coefficients
        if torch.sum(residual.pow(2)) / total < tolerance**2:
            break

    fit_residual = float(torch.sqrt(torch.sum(residual.pow(2)) / total))
    intercept = float(mean_response - (mean_design[0, selected] * coefficients).sum())
    return SymbolicModel(
        names=tuple(names[i] for i in selected),
        coefficients=coefficients.detach(),
        intercept=intercept,
        residual=fit_residual,
        r_squared=1.0 - fit_residual**2,
    )


def distill_interpolation_field(
    descriptors: dict[str, torch.Tensor],
    phi: torch.Tensor,
    weights: torch.Tensor | None = None,
    max_terms: int = 6,
    tolerance: float = 1.0e-3,
    eps: float = 1.0e-9,
) -> SymbolicModel:
    r"""Distil a trained :math:`\Phi` field into a closed-form expression.

    Fits ``logit(Phi)`` rather than ``Phi``, so that reconstructing
    ``Phi = sigmoid(expression)`` keeps :math:`\Phi\in(0,1)` and therefore keeps
    ``W_infty <= E_xc <= E_x`` for the distilled functional too.
    """

    safe = phi.clamp(eps, 1.0 - eps)
    logit = torch.log(safe) - torch.log1p(-safe)
    library, names = default_library(descriptors)
    return orthogonal_matching_pursuit(
        library, logit, names, max_terms=max_terms, tolerance=tolerance, weights=weights
    )
