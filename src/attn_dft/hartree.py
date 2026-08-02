r"""The Hartree potential as a nonlocal descriptor.

Why this module exists
----------------------
A semilocal functional cannot satisfy fractional-charge linearity.  The exact
requirement for a one-electron density scaled by an occupation :math:`f` is

.. math::  E_{\rm xc}[f n_{1s}] = -f^2\,U[n_{1s}],

but every functional built from :math:`n^{4/3}` produces
:math:`e_x^{\rm S}[fn]=f^{4/3}e_x^{\rm S}[n]`, and the exponents cannot be
reconciled: :math:`U[fn]=f^2U[n]` is a *nonlocal* quantity.

The resolution does not require exact exchange.  In the gauge in which
:math:`E_x` is the Coulomb energy of the exchange hole, a one-electron density
has the exact exchange energy density

.. math::

    w_0^{\rm SIC}(\mathbf r) = -\tfrac12\,n(\mathbf r)\,v_{\rm H}(\mathbf r),
    \qquad
    v_{\rm H}(\mathbf r)=\int\frac{n(\mathbf r')}{|\mathbf r-\mathbf r'|}\,
    \mathrm d\mathbf r' ,

because for a single orbital the density matrix has rank one,
:math:`\rho(\mathbf r,\mathbf r')=\varphi(\mathbf r)\varphi(\mathbf r')`, so
:math:`|\rho|^2=n(\mathbf r)n(\mathbf r')` and the exchange hole is exactly
:math:`-n(\mathbf r')`.

Under :math:`n\to fn` the potential is linear, :math:`v_{\rm H}\to fv_{\rm H}`,
so the product carries the **correct** power:

.. math::

    -\tfrac12 (fn)(f v_{\rm H}) = -f^2\,\tfrac12 n v_{\rm H}
    \;\Longrightarrow\;
    E_{\rm xc}[f n_{1s}] = -f^2 U[n_{1s}] .

So using :math:`v_{\rm H}` as a descriptor makes one-electron self-interaction
cancellation and fractional-charge linearity *both* exact, for every occupation,
with no orbitals and no exact exchange.

Cost
----
:math:`v_{\rm H}` is a pure functional of the density -- so the result remains a
genuine density functional, unlike an atom-centered feature -- and every
self-consistent code already builds it for the Hartree energy.  In that setting
the descriptor is free.  Standalone it is one Poisson solve,
:math:`O(N\log N)` by FFT, against :math:`O(N^2)`--:math:`O(N^3)` for exact
exchange.

Relation to prior work
----------------------
Multiplying a semilocal energy density by an iso-orbital indicator to remove
one-electron self-interaction is the Perdew--Zunger idea in its orbital-free
("Slater-type SIC") form.  What is done here is narrower and, as far as we know,
new: the object is used as the :math:`\lambda\to0` *endpoint of an adiabatic
connection* whose other endpoint is the strictly-correlated-electron limit, so
the exactness survives the interpolation rather than being an additive
correction that must then be damped.
"""

from __future__ import annotations

import math

import torch

from .constants import PI


def hydrogenic_hartree_potential(
    radius: torch.Tensor, atomic_number: float
) -> torch.Tensor:
    r"""Exact :math:`v_{\rm H}` of a hydrogenic :math:`1s` density.

    For :math:`n(r)=(Z^3/\pi)e^{-2Zr}` Gauss's law gives, with
    :math:`N_e(r)=1-(1+2Zr+2Z^2r^2)e^{-2Zr}` the enclosed charge,

    .. math::

        v_{\rm H}(r)=\frac1r-\left(\frac1r+Z\right)e^{-2Zr},

    which tends to :math:`Z` as :math:`r\to0` and to :math:`1/r` as
    :math:`r\to\infty`.  Its self-energy is the familiar
    :math:`U=\tfrac12\int n v_{\rm H}=5Z/16`.

    The :math:`r\to0` limit is evaluated from the series
    :math:`v_{\rm H}=Z-2Z^3r^2/3+O(r^3)` to avoid cancelling
    :math:`1/r` against itself.
    """

    z = float(atomic_number)
    if z <= 0.0:
        raise ValueError("atomic_number must be positive")
    r = radius
    small = r < 1.0e-4
    safe = torch.where(small, torch.ones_like(r), r)
    outer = 1.0 / safe - (1.0 / safe + z) * torch.exp(-2.0 * z * safe)
    inner = z - (2.0 * z**3 / 3.0) * r.pow(2)
    return torch.where(small, inner, outer)


def hartree_potential_direct(
    rho: torch.Tensor,
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
    smoothing: float | None = None,
    chunk_size: int = 2048,
) -> torch.Tensor:
    r"""Direct :math:`O(N^2)` quadrature of :math:`v_{\rm H}` on the grid.

    .. math::

        v_{\rm H}(\mathbf r_i)\approx
        \sum_j \frac{w_j\,n(\mathbf r_j)}{\sqrt{|\mathbf r_i-\mathbf r_j|^2+a^2}}

    The Coulomb kernel is singular at :math:`i=j`, and a bare quadrature there
    is meaningless.  The softening length :math:`a` regularizes it; it defaults
    to the local cell size :math:`a_i=(3w_i/4\pi)^{1/3}`, the radius of the
    sphere with the same volume as the quadrature cell, which is the standard
    choice and integrates the :math:`1/u` singularity of a locally uniform
    density correctly to leading order.

    This routine exists for tests, dataset construction and reference checks.
    **It is not the production path**: a self-consistent code already has
    :math:`v_{\rm H}`, and standalone it should come from an FFT or
    density-fitting Poisson solve.  Pass the result in as ``v_hartree``.
    """

    if rho.ndim != 1:
        raise ValueError("rho must be a 1-D tensor of grid values")
    if grid_positions.shape != (rho.shape[0], 3):
        raise ValueError("grid_positions must have shape [N, 3]")
    if quadrature_weights.shape != rho.shape:
        raise ValueError("quadrature_weights must match the density grid")

    charge = rho * quadrature_weights
    if smoothing is None:
        soft = (3.0 * quadrature_weights.abs() / (4.0 * PI)).pow(1.0 / 3.0)
    else:
        soft = torch.full_like(rho, float(smoothing))
    soft2 = soft.pow(2)

    out = torch.zeros_like(rho)
    for start in range(0, rho.shape[0], chunk_size):
        stop = min(start + chunk_size, rho.shape[0])
        delta = grid_positions[start:stop, None, :] - grid_positions[None, :, :]
        # symmetric softening: a^2 = (a_i^2 + a_j^2)/2, so the kernel is
        # symmetric in (i, j) and the resulting energy is variational-safe
        denom = torch.sqrt(
            delta.pow(2).sum(-1) + 0.5 * (soft2[start:stop, None] + soft2[None, :])
        )
        out[start:stop] = (charge[None, :] / denom).sum(-1)
    return out


def self_interaction_energy_density(
    rho: torch.Tensor, v_hartree: torch.Tensor
) -> torch.Tensor:
    r"""Return :math:`w_0^{\rm SIC}=-\tfrac12 n\,v_{\rm H}`.

    Exact for any one-electron density at any occupation.  Non-positive
    wherever the density is, since :math:`v_{\rm H}\ge0` for a non-negative
    density.
    """

    if rho.shape != v_hartree.shape:
        raise ValueError("rho and v_hartree must have matching shape")
    return -0.5 * rho * v_hartree


def hartree_energy(
    rho: torch.Tensor, v_hartree: torch.Tensor, quadrature_weights: torch.Tensor
) -> torch.Tensor:
    r""":math:`U[n]=\tfrac12\int n\,v_{\rm H}`."""

    return 0.5 * torch.sum(rho * v_hartree * quadrature_weights)


def hartree_potential_from_pyscf(
    mol,
    coords,
    dm,
    chunk_size: int = 512,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    r"""Exact :math:`v_{\rm H}` on a grid, from a PySCF density matrix.

    .. math::

        v_{\rm H}(\mathbf r)=\sum_{\mu\nu}D_{\mu\nu}
        \int\frac{\chi_\mu(\mathbf r')\chi_\nu(\mathbf r')}
                 {|\mathbf r-\mathbf r'|}\,\mathrm d\mathbf r'
        = \sum_{\mu\nu}D_{\mu\nu}V_{\mu\nu}(\mathbf r),

    with :math:`V` PySCF's ``int1e_grids``.  This is analytic in the basis --
    no quadrature of the Coulomb singularity is involved -- and it is the same
    integral :mod:`attn_dft.exx` uses, so the two share a cost model.  Here it
    is contracted with the *total* density matrix rather than with each spin
    block, which makes it far cheaper than exact exchange: one contraction
    instead of a matrix triple product per spin.

    ``dm`` may be a single matrix or a ``[2, n_ao, n_ao]`` spin pair, which is
    summed.
    """

    import numpy as np

    device = torch.device(device)
    coords = np.asarray(coords)
    density = np.asarray(dm)
    if density.ndim == 3:
        density = density.sum(axis=0)
    if density.ndim != 2:
        raise ValueError("dm must be [n_ao, n_ao] or [2, n_ao, n_ao]")
    total = torch.as_tensor(density, dtype=dtype, device=device)

    out = torch.zeros(coords.shape[0], dtype=dtype, device=device)
    for start in range(0, coords.shape[0], chunk_size):
        stop = min(start + chunk_size, coords.shape[0])
        potential = torch.as_tensor(
            np.asarray(mol.intor("int1e_grids", grids=coords[start:stop])),
            dtype=dtype,
            device=device,
        )
        out[start:stop] = torch.einsum("gmn,mn->g", potential, total)
    return out
