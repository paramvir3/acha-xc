"""PySCF-facing generalized-KS assembly utilities."""

from __future__ import annotations

from typing import Any

import torch

from .constants import DEFAULT_EPS
from .vxc import GridFunctionalDerivatives
from .vxc import grid_functional_derivatives


def _model_device_dtype(model: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.device("cpu"), torch.float64
    return parameter.device, parameter.dtype


def _as_spin_density_matrix(dm: Any) -> Any:
    import numpy as np

    dm_array = np.asarray(dm)
    if dm_array.ndim == 2:
        return np.stack([0.5 * dm_array, 0.5 * dm_array], axis=0)
    if dm_array.ndim == 3 and dm_array.shape[0] == 2:
        return dm_array
    raise ValueError("dm must have shape [nao, nao] or [2, nao, nao]")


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


def pyscf_mgga_grid_inputs(
    mol: Any,
    grids: Any,
    dm: Any,
    *,
    numint: Any | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate PySCF unrestricted MGGA density variables on ``grids``.

    The returned tensors are the variables differentiated by ACHA-XC:
    ``rho_sigma``, ``grad rho_sigma``, and ``tau_sigma``.  PySCF's MGGA
    convention returns ``tau = 1/2 sum_i |grad psi_i|^2``; the AO matrix
    assembly below uses the matching ``1/2 v_tau grad chi_mu dot grad chi_nu``
    term.
    """

    import numpy as np
    from pyscf.dft import numint as pyscf_numint

    if dtype is None:
        dtype = torch.float64
    if device is None:
        device = torch.device("cpu")
    else:
        device = torch.device(device)
    if getattr(grids, "coords", None) is None or getattr(grids, "weights", None) is None:
        grids.build(with_non0tab=True)
    ni = numint if numint is not None else pyscf_numint
    coords = np.asarray(grids.coords)
    weights = np.asarray(grids.weights)
    # Zero-weight Becke points carry no quadrature cell and must be removed.
    # Positive tail weights are retained: discarding them changes N and breaks
    # the integer-sector pair-marginal constraint.
    positive_weight = weights > 0.0
    if not np.any(positive_weight):
        raise ValueError("PySCF grid has no positive quadrature weights")
    coords = coords[positive_weight]
    weights = weights[positive_weight]
    dm_spin = _as_spin_density_matrix(dm)
    ao = ni.eval_ao(mol, coords, deriv=1)
    rho_up = ni.eval_rho(mol, ao, dm_spin[0], xctype="MGGA", hermi=1)
    rho_down = ni.eval_rho(mol, ao, dm_spin[1], xctype="MGGA", hermi=1)
    if rho_up.shape[0] < 6 or rho_down.shape[0] < 6:
        raise RuntimeError("PySCF MGGA density did not return rho, grad, laplacian, and tau")
    return {
        "ao": torch.as_tensor(ao.copy(), dtype=dtype, device=device),
        "rho_up": torch.as_tensor(rho_up[0].copy(), dtype=dtype, device=device),
        "rho_down": torch.as_tensor(rho_down[0].copy(), dtype=dtype, device=device),
        "grad_rho_up": torch.as_tensor(rho_up[1:4].T.copy(), dtype=dtype, device=device),
        "grad_rho_down": torch.as_tensor(rho_down[1:4].T.copy(), dtype=dtype, device=device),
        "tau_up": torch.as_tensor(rho_up[5].copy(), dtype=dtype, device=device),
        "tau_down": torch.as_tensor(rho_down[5].copy(), dtype=dtype, device=device),
        "grid_positions": torch.as_tensor(coords.copy(), dtype=dtype, device=device),
        "quadrature_weights": torch.as_tensor(weights.copy(), dtype=dtype, device=device),
    }


def evaluate_acha_xc_on_pyscf_grid(
    mol: Any,
    grids: Any,
    dm: Any,
    model: torch.nn.Module,
    *,
    numint: Any | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[float, Any, GridFunctionalDerivatives]:
    """Return ``(E_xc, V_xc_spin, derivatives)`` for a PySCF grid and DM."""

    import numpy as np

    if dtype is None or device is None:
        model_device, model_dtype = _model_device_dtype(model)
        dtype = model_dtype if dtype is None else dtype
        device = model_device if device is None else torch.device(device)
    grid = pyscf_mgga_grid_inputs(
        mol=mol,
        grids=grids,
        dm=dm,
        numint=numint,
        dtype=dtype,
        device=device,
    )
    atom_positions = torch.as_tensor(mol.atom_coords().copy(), dtype=dtype, device=device)
    atomic_numbers = torch.as_tensor(mol.atom_charges().copy(), dtype=torch.long, device=device)
    derivatives = grid_functional_derivatives(
        model,
        rho_up=grid["rho_up"],
        rho_down=grid["rho_down"],
        grad_rho_up=grid["grad_rho_up"],
        grad_rho_down=grid["grad_rho_down"],
        tau_up=grid["tau_up"],
        tau_down=grid["tau_down"],
        grid_positions=grid["grid_positions"],
        quadrature_weights=grid["quadrature_weights"],
        atom_positions=atom_positions,
        atomic_numbers=atomic_numbers,
    )
    v_up, v_down = assemble_spin_gks_xc_matrices(
        ao=grid["ao"],
        quadrature_weights=grid["quadrature_weights"],
        derivatives=derivatives,
    )
    vxc = np.stack(
        [
            v_up.detach().cpu().numpy(),
            v_down.detach().cpu().numpy(),
        ],
        axis=0,
    )
    exc = float(derivatives.total_xc_energy.detach().cpu())
    return exc, vxc, derivatives


def make_acha_uks(
    mol: Any,
    model: torch.nn.Module,
    *,
    grid_level: int = 3,
    conv_tol: float = 1.0e-8,
    max_cycle: int = 50,
    damping: float = 0.0,
    diis: bool = True,
    diis_space: int = 8,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Any:
    """Create a PySCF UKS object whose XC matrix is supplied by ACHA-XC.

    PySCF still owns the SCF loop, initial guesses, damping, DIIS, convergence
    checks, and Coulomb build.  This function replaces the effective-potential
    callback by

    ``V_eff^sigma[D] = J[n] + V_xc^sigma[n_up,n_down]``.
    """

    import numpy as np
    from pyscf import dft, lib

    if dtype is None or device is None:
        model_device, model_dtype = _model_device_dtype(model)
        dtype = model_dtype if dtype is None else dtype
        device = model_device if device is None else torch.device(device)
    model.eval()
    mf = dft.UKS(mol)
    if getattr(model, "uses_external_hartree", False):
        # Preserve the specified spin sector in the first UKS density rather
        # than beginning from PySCF's spin-averaged MINAO guess.
        mf.init_guess = "huckel"
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.damp = damping
    mf.diis = diis
    mf.diis_space = diis_space

    def get_veff(
        mol_arg: Any | None = None,
        dm: Any | None = None,
        dm_last: Any = 0,
        vhf_last: Any = 0,
        hermi: int = 1,
    ) -> Any:
        del dm_last, vhf_last
        mol_current = mf.mol if mol_arg is None else mol_arg
        dm_current = mf.make_rdm1() if dm is None else dm
        dm_spin = _as_spin_density_matrix(dm_current)
        if getattr(mf.grids, "coords", None) is None or getattr(mf.grids, "weights", None) is None:
            mf.grids.build(with_non0tab=True)
        dm_total = dm_spin[0] + dm_spin[1]
        vj = mf.get_j(mol_current, dm_total, hermi=hermi)
        ecoul = 0.5 * np.einsum("ij,ji->", dm_total, vj).real
        if getattr(model, "uses_external_hartree", False):
            # For E_xc = E_pair - E_H, differentiate E_pair on the grid and
            # subtract the host's exact Coulomb matrix from V_xc.  Therefore
            # J + V_xc = dE_pair/dD and the one-electron cancellation is with
            # the same J that PySCF uses in its total energy.
            grid = pyscf_mgga_grid_inputs(
                mol=mol_current,
                grids=mf.grids,
                dm=dm_spin,
                numint=mf._numint,
                dtype=dtype,
                device=device,
            )
            derivatives = grid_functional_derivatives(
                model,
                rho_up=grid["rho_up"],
                rho_down=grid["rho_down"],
                grad_rho_up=grid["grad_rho_up"],
                grad_rho_down=grid["grad_rho_down"],
                tau_up=grid["tau_up"],
                tau_down=grid["tau_down"],
                grid_positions=grid["grid_positions"],
                quadrature_weights=grid["quadrature_weights"],
                atom_positions=torch.as_tensor(mol_current.atom_coords().copy(), dtype=dtype, device=device),
                atomic_numbers=torch.as_tensor(mol_current.atom_charges().copy(), dtype=torch.long, device=device),
                energy_component="pair_interaction_energy",
            )
            v_pair_up, v_pair_down = assemble_spin_gks_xc_matrices(
                ao=grid["ao"],
                quadrature_weights=grid["quadrature_weights"],
                derivatives=derivatives,
            )
            v_pair = np.stack(
                [v_pair_up.detach().cpu().numpy(), v_pair_down.detach().cpu().numpy()],
                axis=0,
            )
            # J + V_xc = V_pair by construction, so the effective potential the
            # host needs is exactly V_pair and E_xc is E_pair - E_coul.  A
            # one-electron state then cancels the same J matrix PySCF adds.
            exc = float(derivatives.differentiated_energy.detach().cpu()) - float(ecoul)
            veff = v_pair
        else:
            exc, vxc, _derivatives = evaluate_acha_xc_on_pyscf_grid(
                mol=mol_current,
                grids=mf.grids,
                dm=dm_spin,
                model=model,
                numint=mf._numint,
                dtype=dtype,
                device=device,
            )
            veff = vxc + vj.reshape(1, vj.shape[0], vj.shape[1])
        return lib.tag_array(veff, ecoul=float(ecoul), exc=float(exc), vj=vj, vk=None)

    mf.get_veff = get_veff
    return mf
