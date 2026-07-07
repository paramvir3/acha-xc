"""PySCF-facing generalized-KS assembly utilities."""

from __future__ import annotations

import torch

from .vxc import GridFunctionalDerivatives


def _ao_value_and_gradient(ao: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return AO values and gradients from PySCF-like AO arrays.

    Accepted shapes are ``[4, n_grid, n_ao]`` as returned by
    ``numint.eval_ao(..., deriv=1)`` and the already-split pair
    ``ao_value=[n_grid,n_ao]``, ``ao_gradient=[n_grid,3,n_ao]`` handled by
    callers through ``assemble_gks_xc_matrix``.
    """

    if ao.ndim != 3 or ao.shape[0] < 4:
        raise ValueError("ao must have shape [>=4, n_grid, n_ao]")
    return ao[0], ao[1:4].permute(1, 0, 2)


def assemble_gks_xc_matrix(
    ao_value: torch.Tensor,
    ao_gradient: torch.Tensor,
    quadrature_weights: torch.Tensor,
    v_rho: torch.Tensor,
    v_grad_rho: torch.Tensor,
    v_tau: torch.Tensor,
) -> torch.Tensor:
    """Assemble one spin block of a meta-GGA generalized-KS XC matrix.

    The implemented finite-grid expression is

    ``V_mn = sum_i w_i [v_rho_i chi_m chi_n
       + v_grad_i dot grad(chi_m chi_n)
       + 1/2 v_tau_i grad chi_m dot grad chi_n]``.
    """

    if ao_value.ndim != 2:
        raise ValueError("ao_value must have shape [n_grid, n_ao]")
    if ao_gradient.shape != (ao_value.shape[0], 3, ao_value.shape[1]):
        raise ValueError("ao_gradient must have shape [n_grid, 3, n_ao]")
    if quadrature_weights.shape != v_rho.shape or quadrature_weights.shape != v_tau.shape:
        raise ValueError("weights, v_rho, and v_tau must have shape [n_grid]")
    if v_grad_rho.shape != (ao_value.shape[0], 3):
        raise ValueError("v_grad_rho must have shape [n_grid, 3]")

    weights = quadrature_weights.to(dtype=ao_value.dtype, device=ao_value.device)
    v_rho = v_rho.to(dtype=ao_value.dtype, device=ao_value.device)
    v_grad_rho = v_grad_rho.to(dtype=ao_value.dtype, device=ao_value.device)
    v_tau = v_tau.to(dtype=ao_value.dtype, device=ao_value.device)

    matrix = ao_value.transpose(0, 1) @ ((weights * v_rho).unsqueeze(-1) * ao_value)
    for axis in range(3):
        grad_axis = ao_gradient[:, axis, :]
        weighted_grad_potential = (weights * v_grad_rho[:, axis]).unsqueeze(-1)
        matrix = matrix + grad_axis.transpose(0, 1) @ (weighted_grad_potential * ao_value)
        matrix = matrix + ao_value.transpose(0, 1) @ (weighted_grad_potential * grad_axis)
        matrix = matrix + 0.5 * grad_axis.transpose(0, 1) @ (
            (weights * v_tau).unsqueeze(-1) * grad_axis
        )
    return 0.5 * (matrix + matrix.transpose(0, 1))


def assemble_spin_gks_xc_matrices(
    ao: torch.Tensor,
    quadrature_weights: torch.Tensor,
    derivatives: GridFunctionalDerivatives,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble up/down generalized-KS XC matrices from PySCF AO values."""

    ao_value, ao_gradient = _ao_value_and_gradient(ao)
    up = assemble_gks_xc_matrix(
        ao_value=ao_value,
        ao_gradient=ao_gradient,
        quadrature_weights=quadrature_weights,
        v_rho=derivatives.v_rho_up,
        v_grad_rho=derivatives.v_grad_rho_up,
        v_tau=derivatives.v_tau_up,
    )
    down = assemble_gks_xc_matrix(
        ao_value=ao_value,
        ao_gradient=ao_gradient,
        quadrature_weights=quadrature_weights,
        v_rho=derivatives.v_rho_down,
        v_grad_rho=derivatives.v_grad_rho_down,
        v_tau=derivatives.v_tau_down,
    )
    return up, down
