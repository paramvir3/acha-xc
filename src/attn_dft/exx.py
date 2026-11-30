r"""Exact-exchange energy density in the conventional (hole) gauge.

The :math:`\lambda\to0` end of the adiabatic connection is Fock exchange, and
its energy *density* in the gauge in which :math:`E_x` is the Coulomb energy of
the exchange hole is

.. math::

    w_0(\mathbf r)
    = -\frac12\sum_\sigma\int
      \frac{\left|\rho_\sigma(\mathbf r,\mathbf r')\right|^2}
           {\left|\mathbf r-\mathbf r'\right|}\,d\mathbf r',
    \qquad
    \rho_\sigma(\mathbf r,\mathbf r')=\sum_{\mu\nu}D^\sigma_{\mu\nu}
      \chi_\mu(\mathbf r)\chi_\nu(\mathbf r').

Expanding the density matrix and collecting the electron-repulsion integral over
the primed coordinate,

.. math::

    V_{\nu\lambda}(\mathbf r)
    = \int\frac{\chi_\nu(\mathbf r')\chi_\lambda(\mathbf r')}
                {\left|\mathbf r-\mathbf r'\right|}\,d\mathbf r',

gives the working expression

.. math::

    w_0(\mathbf r)
    = -\frac12\sum_\sigma
      \bm\chi(\mathbf r)^{\mathsf T}
      \left[D^\sigma V(\mathbf r)D^\sigma\right]
      \bm\chi(\mathbf r).

``V`` is PySCF's ``int1e_grids`` integral, evaluated on the quadrature points.
It is the only expensive object here: it has shape ``[N_grid, n_ao, n_ao]``, so
it is built and contracted in chunks.

Why this matters
----------------
For a one-electron density the density matrix has rank one,
:math:`\rho_\sigma(\mathbf r,\mathbf r')=\varphi(\mathbf r)\varphi(\mathbf r')`,
so :math:`|\rho_\sigma|^2=n(\mathbf r)n(\mathbf r')` and

.. math::  w_0(\mathbf r)=-\tfrac12 n(\mathbf r)\,v_{\rm H}(\mathbf r),
           \qquad E_x=-E_{\rm H},

which is the exact one-electron self-interaction cancellation.  For a
two-electron singlet the density matrix factorizes in the same way within each
spin channel, giving :math:`h_x^{\sigma\sigma}(\mathbf r,\mathbf r')
=-n_\sigma(\mathbf r')` -- the same-spin pair density vanishes identically.
Both statements are exact and neither can be reproduced by a hole that is local
in the interelectronic distance, which is precisely why the interpolation of
:mod:`attn_dft.ac_interpolation` uses this object as its upper endpoint.
"""

from __future__ import annotations

from typing import Any

import torch


def exact_exchange_energy_density(
    mol: Any,
    coords: Any,
    dm_spin: Any,
    ao_value: Any,
    chunk_size: int = 512,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    r"""Return :math:`w_0(\mathbf r)` on the supplied grid points.

    Parameters
    ----------
    mol
        PySCF molecule.
    coords
        Grid coordinates, shape ``[N_grid, 3]``.
    dm_spin
        Spin density matrices, shape ``[2, n_ao, n_ao]``.
    ao_value
        Atomic-orbital values on the grid, shape ``[N_grid, n_ao]``.

    The contraction is
    ``w_0 = -1/2 sum_sigma (chi^T D_sigma V D_sigma chi)``, evaluated in chunks
    of grid points so that the ``[chunk, n_ao, n_ao]`` integral never has to be
    held for the whole grid at once.
    """

    import numpy as np

    device = torch.device(device)
    coords = np.asarray(coords)
    dm_spin = np.asarray(dm_spin)
    if dm_spin.ndim != 3 or dm_spin.shape[0] != 2:
        raise ValueError("dm_spin must have shape [2, n_ao, n_ao]")
    ao = torch.as_tensor(np.asarray(ao_value), dtype=dtype, device=device)
    if ao.ndim != 2 or ao.shape[0] != coords.shape[0]:
        raise ValueError("ao_value must have shape [N_grid, n_ao]")
    density = torch.as_tensor(dm_spin, dtype=dtype, device=device)

    out = torch.zeros(coords.shape[0], dtype=dtype, device=device)
    for start in range(0, coords.shape[0], chunk_size):
        stop = min(start + chunk_size, coords.shape[0])
        # [chunk, n_ao, n_ao] electron-repulsion integrals against the grid
        potential = torch.as_tensor(
            np.asarray(mol.intor("int1e_grids", grids=coords[start:stop])),
            dtype=dtype,
            device=device,
        )
        block = ao[start:stop]
        for spin in range(2):
            middle = density[spin] @ potential @ density[spin]     # [chunk, nao, nao]
            out[start:stop] = out[start:stop] - 0.5 * torch.einsum(
                "gm,gmn,gn->g", block, middle, block
            )
    return out


def exchange_energy_density_from_pyscf(
    mol: Any,
    grids: Any,
    dm: Any,
    numint: Any | None = None,
    chunk_size: int = 512,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Convenience wrapper: build the grid, the AO values and ``w_0`` together.

    Returns a dict with ``w0``, ``rho_up``, ``rho_down``, ``grid_positions``
    and ``quadrature_weights``, on the positive-weight subset of the grid.
    """

    import numpy as np
    from pyscf.dft import numint as pyscf_numint

    from .pyscf_interface import _as_spin_density_matrix

    device = torch.device(device)
    if getattr(grids, "coords", None) is None or getattr(grids, "weights", None) is None:
        grids.build(with_non0tab=True)
    ni = numint if numint is not None else pyscf_numint
    coords = np.asarray(grids.coords)
    weights = np.asarray(grids.weights)
    keep = weights != 0.0   # negative weights are legitimate quadrature weights
    coords, weights = coords[keep], weights[keep]
    dm_spin = _as_spin_density_matrix(dm)
    ao = ni.eval_ao(mol, coords, deriv=0)
    rho_up = ni.eval_rho(mol, ao, dm_spin[0], xctype="LDA")
    rho_down = ni.eval_rho(mol, ao, dm_spin[1], xctype="LDA")
    w0 = exact_exchange_energy_density(
        mol, coords, dm_spin, ao, chunk_size=chunk_size, dtype=dtype, device=device
    )
    as_tensor = lambda value: torch.as_tensor(  # noqa: E731
        np.ascontiguousarray(value), dtype=dtype, device=device
    )
    return {
        "w0": w0,
        "rho_up": as_tensor(rho_up),
        "rho_down": as_tensor(rho_down),
        "grid_positions": as_tensor(coords),
        "quadrature_weights": as_tensor(weights),
    }
