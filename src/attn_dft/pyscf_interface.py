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

    # Two matrix products instead of thirteen.  The rho and grad-rho terms are
    # chi^T X + X^T chi with X = (w v_rho/2) chi + sum_a (w v_a) d_a chi, and the
    # three tau terms are one product over the stacked gradient components.
    weighted = (0.5 * weights * v_rho).unsqueeze(-1) * ao_value + torch.einsum(
        "gak,ga->gk", ao_gradient, weights.unsqueeze(-1) * v_grad_rho
    )
    matrix = ao_value.transpose(0, 1) @ weighted
    matrix = matrix + matrix.transpose(0, 1)
    stacked = ao_gradient.transpose(0, 1).reshape(-1, ao_value.shape[1])   # [3 n_grid, n_ao]
    tau_weight = (0.5 * weights * v_tau).repeat(3).unsqueeze(-1)
    tau_term = stacked.transpose(0, 1) @ (tau_weight * stacked)
    return matrix + 0.5 * (tau_term + tau_term.transpose(0, 1))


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


def check_grid_electron_count(
    mol: Any,
    dm: Any,
    weights: Any,
    rho: Any,
    tolerance: float = 1.0e-3,
    strict: bool = True,
) -> tuple[float, float]:
    """Compare the electrons on the grid with ``Tr[D S]`` and raise if they differ.

    Returns ``(on_grid, expected)``.  A relative mismatch above ``tolerance``
    means the quadrature is not integrating the density it is given -- for
    example because grid points were dropped -- and every XC integral on that
    grid is then biased at a similar relative level.  Ordinary quadrature error
    on a level-2 or finer grid is orders of magnitude below the default.
    With ``strict=False`` a mismatch only warns: the SCF path uses that, since
    a deliberately coarse grid is a legitimate (if inaccurate) choice there.
    """

    import numpy as np

    dm_spin = np.asarray(_as_spin_density_matrix(dm))
    overlap = mol.intor_symmetric("int1e_ovlp")
    expected = float(np.einsum("sij,ji->", dm_spin, overlap))
    on_grid = float(np.dot(np.asarray(weights), np.asarray(rho)))
    if abs(on_grid - expected) > tolerance * max(1.0, abs(expected)):
        message = (
            f"the grid integrates {on_grid:.6f} electrons but Tr[DS] = {expected:.6f}; "
            "the quadrature is biased (too coarse, or were grid points dropped?)"
        )
        if strict:
            raise ValueError(message)
        import warnings

        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return on_grid, expected


def _usable_points(weights: Any, dtype: torch.dtype) -> Any:
    """Mask of the grid points whose weight is nonzero in the working precision.

    Only exactly zero weights are removed; they carry no quadrature cell.  The
    test is made in ``dtype`` because Becke weights can be far below the float32
    range: 24 of the 45,912 points of benzene's level-1 grid, down to 7e-70, are
    nonzero in float64 and zero in float32.

    NEGATIVE weights are kept.  PySCF's default NWChem pruning uses Lebedev
    rules with negative weights at grid levels 2-3, and discarding them biased
    every integral: He integrated to 2.016 electrons, H2O to 10.10, and E_xc
    moved by up to 81 mEh.
    """

    import numpy as np

    usable = torch.as_tensor(np.asarray(weights), dtype=dtype).ne(0.0).numpy()
    if not np.any(usable):
        raise ValueError("PySCF grid has no nonzero quadrature weights")
    return usable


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
    usable = _usable_points(weights, dtype)
    coords = coords[usable]
    weights = weights[usable]
    dm_spin = _as_spin_density_matrix(dm)
    ao = ni.eval_ao(mol, coords, deriv=1)
    rho_up = ni.eval_rho(mol, ao, dm_spin[0], xctype="MGGA", hermi=1)
    rho_down = ni.eval_rho(mol, ao, dm_spin[1], xctype="MGGA", hermi=1)
    if rho_up.shape[0] < 6 or rho_down.shape[0] < 6:
        raise RuntimeError("PySCF MGGA density did not return rho, grad, laplacian, and tau")
    check_grid_electron_count(mol, dm_spin, weights, rho_up[0] + rho_down[0], strict=False)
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


def _assemble_spin_block(ao: Any, weights: Any, v_rho: Any, v_grad: Any, v_tau: Any) -> Any:
    """NumPy form of :func:`assemble_gks_xc_matrix` for one block, ``ao`` ``[4, n, n_ao]``."""

    import numpy as np

    weighted = ao[0] * (0.5 * weights * v_rho)[:, None]
    weighted += np.einsum("agk,ga->gk", ao[1:4], weights[:, None] * v_grad, optimize=True)
    matrix = ao[0].T @ weighted
    stacked = ao[1:4].reshape(-1, ao.shape[-1])
    tau_weight = np.tile(0.5 * weights * v_tau, 3)[:, None]
    matrix = matrix + matrix.T
    tau_term = stacked.T @ (tau_weight * stacked)
    return matrix + 0.5 * (tau_term + tau_term.T)


#: Grid points per block when a pointwise model is evaluated in the SCF.
DEFAULT_BLOCK_SIZE = 16384


class _GridCache:
    """AO values on a fixed grid, kept across SCF iterations.

    The grid and the basis do not change during an SCF, so the AO values and
    their gradients -- ``[4, n_grid, n_ao]``, by far the largest array in the
    XC build -- are evaluated once.  The cache is keyed on the identity of the
    grid arrays, on the geometry and on the working precision, so rebuilding the
    grid or moving an atom invalidates it.  AO arrays larger than
    ``max_memory_mb`` are not cached; they are evaluated block by block on
    every call instead.
    """

    def __init__(self, max_memory_mb: float) -> None:
        self.max_memory_mb = max_memory_mb
        self.key: Any = None
        self.coords: Any = None
        self.weights: Any = None
        self.ao: Any = None

    def prepare(self, mol: Any, grids: Any, ni: Any, dtype: torch.dtype) -> None:
        import numpy as np

        if getattr(grids, "coords", None) is None or getattr(grids, "weights", None) is None:
            grids.build(with_non0tab=True)
        key = (
            id(grids.coords),
            id(grids.weights),
            np.asarray(grids.coords).shape,
            mol.atom_coords().tobytes(),
            mol.nao_nr(),
            dtype,
        )
        if key == self.key:
            return
        coords = np.asarray(grids.coords)
        weights = np.asarray(grids.weights)
        usable = _usable_points(weights, dtype)
        self.coords = np.ascontiguousarray(coords[usable])
        self.weights = np.ascontiguousarray(weights[usable])
        size_mb = 4 * self.coords.shape[0] * mol.nao_nr() * 8 / 1.0e6
        self.ao = ni.eval_ao(mol, self.coords, deriv=1) if size_mb <= self.max_memory_mb else None
        self.key = key

    def ao_block(self, mol: Any, ni: Any, block: slice) -> Any:
        if self.ao is not None:
            return self.ao[:, block]
        return ni.eval_ao(mol, self.coords[block], deriv=1)


def _block_energy(part: GridFunctionalDerivatives, weights: Any) -> float:
    """``E_xc`` of one block, summed over its grid points in float64.

    Summed in float32, an energy of -10 Eh moves in steps of 1e-6 Eh.  That is
    above the SCF threshold, so the iterations stopped only by chance.  The terms
    are still float32 numbers; only their sum is not.
    """

    import numpy as np

    if part.xc_energy_density is None:
        return float(part.total_xc_energy.detach().cpu())
    energy = float(np.dot(weights, part.xc_energy_density.detach().cpu().double().numpy()))
    if part.dispersion_energy is not None:
        energy += float(part.dispersion_energy.detach().cpu())
    return energy


def evaluate_acha_xc_on_pyscf_grid(
    mol: Any,
    grids: Any,
    dm: Any,
    model: torch.nn.Module,
    *,
    numint: Any | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    block_size: int | None = DEFAULT_BLOCK_SIZE,
    cache: _GridCache | None = None,
) -> tuple[float, Any, GridFunctionalDerivatives]:
    """Return ``(E_xc, V_xc_spin, derivatives)`` for a PySCF grid and DM.

    A pointwise model (``model.pointwise``) is evaluated ``block_size`` grid
    points at a time -- density, functional derivatives and the XC matrix
    together -- so memory scales with the block, not the grid.  A nonlocal
    model, or ``block_size=None``, takes the whole grid in one block.
    """

    import numpy as np
    from pyscf.dft import numint as pyscf_numint

    if dtype is None or device is None:
        model_device, model_dtype = _model_device_dtype(model)
        dtype = model_dtype if dtype is None else dtype
        device = model_device if device is None else torch.device(device)
    device = torch.device(device)
    ni = numint if numint is not None else pyscf_numint
    if cache is None:
        cache = _GridCache(max_memory_mb=float(getattr(mol, "max_memory", 4000)) / 2.0)
    cache.prepare(mol, grids, ni, dtype)
    dm_spin = np.asarray(_as_spin_density_matrix(dm))
    n_grid = cache.coords.shape[0]
    pointwise = bool(getattr(model, "pointwise", False))
    step = n_grid if (block_size is None or not pointwise) else max(1, int(block_size))
    atom_positions = torch.as_tensor(mol.atom_coords().copy(), dtype=dtype, device=device)
    atomic_numbers = torch.as_tensor(mol.atom_charges().copy(), dtype=torch.long, device=device)

    def as_tensor(array: Any) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)

    nao = mol.nao_nr()
    vxc = np.zeros((2, nao, nao))
    energy = 0.0
    electrons = 0.0
    parts: list[GridFunctionalDerivatives] = []
    for start in range(0, n_grid, step):
        block = slice(start, min(start + step, n_grid))
        ao = cache.ao_block(mol, ni, block)
        weights = cache.weights[block]
        rho_up = ni.eval_rho(mol, ao, dm_spin[0], xctype="MGGA", hermi=1)
        rho_down = ni.eval_rho(mol, ao, dm_spin[1], xctype="MGGA", hermi=1)
        if rho_up.shape[0] < 6 or rho_down.shape[0] < 6:
            raise RuntimeError("PySCF MGGA density did not return rho, grad, laplacian, and tau")
        electrons += float(np.dot(weights, rho_up[0] + rho_down[0]))
        whole_grid = step >= n_grid
        part = grid_functional_derivatives(
            model,
            rho_up=as_tensor(rho_up[0]),
            rho_down=as_tensor(rho_down[0]),
            grad_rho_up=as_tensor(rho_up[1:4].T),
            grad_rho_down=as_tensor(rho_down[1:4].T),
            tau_up=as_tensor(rho_up[5]),
            tau_down=as_tensor(rho_down[5]),
            grid_positions=as_tensor(cache.coords[block]),
            quadrature_weights=as_tensor(weights),
            # dispersion and any nonlocal block see the atoms only once
            atom_positions=atom_positions if (whole_grid or start == 0) else None,
            atomic_numbers=atomic_numbers if (whole_grid or start == 0) else None,
        )
        energy += _block_energy(part, weights)
        for spin, (v_rho, v_grad, v_tau) in enumerate((
            (part.v_rho_up, part.v_grad_rho_up, part.v_tau_up),
            (part.v_rho_down, part.v_grad_rho_down, part.v_tau_down),
        )):
            vxc[spin] += _assemble_spin_block(
                ao,
                weights,
                v_rho.detach().cpu().double().numpy(),
                v_grad.detach().cpu().double().numpy(),
                v_tau.detach().cpu().double().numpy(),
            )
        parts.append(part)

    # The electron count is checked on the grid actually used (see
    # check_grid_electron_count); non-strict, since a coarse SCF grid is allowed.
    expected = float(np.einsum("sij,ji->", dm_spin, mol.intor_symmetric("int1e_ovlp")))
    if abs(electrons - expected) > 1.0e-3 * max(1.0, abs(expected)):
        import warnings

        warnings.warn(
            f"the grid integrates {electrons:.6f} electrons but Tr[DS] = {expected:.6f}; "
            "the quadrature is biased (too coarse, or were grid points dropped?)",
            RuntimeWarning,
            stacklevel=2,
        )
    if len(parts) == 1:
        derivatives = parts[0]
    else:
        def joined(name: str) -> torch.Tensor:
            return torch.cat([getattr(p, name).detach() for p in parts], dim=0)

        total = torch.as_tensor(energy, dtype=dtype, device=device)
        derivatives = GridFunctionalDerivatives(
            total_xc_energy=total,
            differentiated_energy=total,
            v_rho_up=joined("v_rho_up"),
            v_rho_down=joined("v_rho_down"),
            v_grad_rho_up=joined("v_grad_rho_up"),
            v_grad_rho_down=joined("v_grad_rho_down"),
            v_tau_up=joined("v_tau_up"),
            v_tau_down=joined("v_tau_down"),
            xc_energy_density=(
                None if parts[0].xc_energy_density is None else joined("xc_energy_density")
            ),
            dispersion_energy=parts[0].dispersion_energy,
        )
    return energy, vxc, derivatives


def make_acha_uks(
    mol: Any,
    model: torch.nn.Module,
    *,
    grid_level: int = 3,
    conv_tol: float | None = None,
    max_cycle: int = 50,
    damping: float = 0.0,
    diis: bool = True,
    diis_space: int = 8,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    block_size: int | None = DEFAULT_BLOCK_SIZE,
) -> Any:
    """Create a PySCF UKS object whose XC matrix is supplied by ACHA-XC.

    The AO values on the grid are evaluated once and reused on every iteration
    while they fit in half of ``mol.max_memory``.  A pointwise model is
    evaluated ``block_size`` points at a time (see
    :func:`evaluate_acha_xc_on_pyscf_grid`).

    ``conv_tol`` defaults to 1e-8 Eh in float64 and 1e-7 in float32.  The energy
    of a float32 calculation fluctuates by a few 1e-8 Eh between iterations, so
    a tighter threshold there costs iterations and gains nothing: over eight
    small systems 1e-8 took 59 iterations and 1e-7 took 44, against 45 in
    float64, with the same energies.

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
    mf.grids.level = grid_level
    if conv_tol is None:
        conv_tol = 1.0e-8 if torch.finfo(dtype).bits > 32 else 1.0e-7
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.damp = damping
    mf.diis = diis
    mf.diis_space = diis_space
    cache = _GridCache(max_memory_mb=float(getattr(mol, "max_memory", 4000)) / 2.0)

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
        dm_total = dm_spin[0] + dm_spin[1]
        vj = mf.get_j(mol_current, dm_total, hermi=hermi)
        ecoul = 0.5 * np.einsum("ij,ji->", dm_total, vj).real
        exc, vxc, _derivatives = evaluate_acha_xc_on_pyscf_grid(
            mol=mol_current,
            grids=mf.grids,
            dm=dm_spin,
            model=model,
            numint=mf._numint,
            dtype=dtype,
            device=device,
            block_size=block_size,
            cache=cache,
        )
        veff = vxc + vj.reshape(1, vj.shape[0], vj.shape[1])
        return lib.tag_array(veff, ecoul=float(ecoul), exc=float(exc), vj=vj, vk=None)

    mf.get_veff = get_veff
    mf._acha_grid_cache = cache
    return mf
