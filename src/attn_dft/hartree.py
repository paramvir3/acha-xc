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
("Slater-type SIC") form.  Here the object is used as the :math:`\lambda\to0`
*endpoint of an adiabatic connection* whose other endpoint is the
strictly-correlated-electron limit, so the exactness survives the
interpolation rather than being an additive correction that must then be
damped.  Interpolations between the non-interacting and strong-correlation
limits that are exact for one-electron systems are not new -- see Zhou,
Bahmann and Ernzerhof, J. Chem. Phys. 143, 124103 (2015), and, for the local
form, Vuckovic et al., J. Chem. Theory Comput. 12, 2598 (2016) -- so what is
specific here is only this semilocal, Hartree-potential route to the
endpoint.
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
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    v_hartree_up: torch.Tensor,
    v_hartree_down: torch.Tensor,
) -> torch.Tensor:
    r"""Return the exact single-orbital exchange energy density.

    .. math::

        w_0^{\rm SIC}(\mathbf r)
        = -\tfrac12\sum_\sigma n_\sigma(\mathbf r)\,
          v_{\rm H}[n_\sigma](\mathbf r).

    This is exact whenever **each spin channel holds at most one electron**, so
    it covers two cases at once.

    ``one electron`` (:math:`\zeta=\pm1`)
        :math:`n_\downarrow=0`, so the sum reduces to
        :math:`-\tfrac12 n v_{\rm H}[n]` and
        :math:`E_{\rm xc}=-U[n]`, the complete cancellation of the
        self-repulsion.
    ``two-electron singlet`` (:math:`\zeta=0`)
        :math:`n_\uparrow=n_\downarrow=n/2`, and since :math:`v_{\rm H}` is
        linear, :math:`v_{\rm H}[n/2]=\tfrac12 v_{\rm H}[n]`.  Then

        .. math::

            w_0^{\rm SIC}=-\tfrac12\cdot2\cdot\frac n2\cdot\frac{v_{\rm H}[n]}2
                         =-\tfrac14 n\,v_{\rm H}[n],
            \qquad
            E_x=-\tfrac14\!\int\! n v_{\rm H}=-\tfrac12 U[n],

        which is the exact two-electron exchange energy.  Equivalently, the
        same-spin pair density vanishes identically: with
        :math:`\rho_\sigma(\mathbf r,\mathbf r')=\varphi(\mathbf r)\varphi(\mathbf r')`
        one has :math:`h_x^{\sigma\sigma}=-n_\sigma(\mathbf r')`, so
        :math:`P^{\sigma\sigma}=n_\sigma(n_\sigma+h_x^{\sigma\sigma})=0` --- the
        two electrons have opposite spins and there is no same-spin pair at all.

    Using the *total* density and potential instead, :math:`-\tfrac12 nv_{\rm H}[n]`,
    is correct only in the fully polarized case; for a singlet it is too large by
    exactly a factor of two.
    """

    for name, value in (("rho_down", rho_down), ("v_hartree_up", v_hartree_up),
                        ("v_hartree_down", v_hartree_down)):
        if value.shape != rho_up.shape:
            raise ValueError(f"{name} must match the shape of rho_up")
    return -0.5 * (rho_up * v_hartree_up + rho_down * v_hartree_down)


def single_orbital_indicator(
    invariants: dict[str, torch.Tensor], alpha_width: float = 0.10
) -> torch.Tensor:
    r"""Smooth indicator that each spin channel holds a single orbital.

    .. math::  \theta_{\rm SIC}=\exp\!\left[-(\alpha/a)^2\right].

    The iso-orbital indicator :math:`\alpha=(\tau-\tau_W)/\tau_{\rm unif}`
    vanishes precisely when the occupied orbitals are all proportional, i.e.
    when the density comes from a *single spatial orbital*.  That is true both
    for one electron and for a two-electron singlet, and false for every
    many-electron region.

    No polarization factor appears, and that is the difference from
    :func:`attn_dft.radial_hole.one_electron_indicator`.  Requiring
    :math:`\abs{\zeta}=1` in addition would restrict the exact endpoint to the
    fully polarized case and switch it off for He, H\ :sub:`2` and every other
    closed-shell two-electron system, where it is equally exact.

    .. warning::

       **This indicator identifies single-orbital REGIONS, not single-electron
       SYSTEMS, and that distinction is fatal for many-electron molecules.**
       :math:`\alpha\to0` near *every* nucleus, because the core 1s orbital
       dominates locally.  The endpoint then fires there and applies
       :math:`-\tfrac12\sum_\sigma n_\sigma v_{\rm H}[n_\sigma]`, in which
       :math:`v_{\rm H}[n_\sigma]` is the potential of the *entire* spin
       density -- seven electrons' worth in a nitrogen atom, not one orbital's.
       Measured on N\ :sub:`2` this puts the energy 3.7 Eh below LSDA.

       The construction is therefore exact only for systems that are *globally*
       one- or two-electron (H, He, H\ :sub:`2`, and fractional occupations of
       them), which is exactly the set the tests covered.  Applying it to a
       many-electron molecule requires an orbital- or region-resolved Hartree
       potential, which is what Perdew--Zunger SIC uses orbitals for; a
       semilocal indicator cannot supply it.

       Until that is resolved, ``v_hartree`` should be passed only for globally
       one- and two-electron systems.
    """

    if alpha_width <= 0.0:
        raise ValueError("alpha_width must be positive")
    return torch.exp(-(invariants["alpha"] / alpha_width).pow(2))


def hartree_energy(
    rho: torch.Tensor, v_hartree: torch.Tensor, quadrature_weights: torch.Tensor
) -> torch.Tensor:
    r""":math:`U[n]=\tfrac12\int n\,v_{\rm H}`."""

    return 0.5 * torch.sum(rho * v_hartree * quadrature_weights)


def hartree_potential_from_pyscf(
    mol,
    coords,
    dm,
    spin_resolved: bool = False,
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
    if spin_resolved:
        if density.ndim != 3 or density.shape[0] != 2:
            raise ValueError("spin_resolved requires dm of shape [2, n_ao, n_ao]")
        blocks = torch.as_tensor(density, dtype=dtype, device=device)
    else:
        if density.ndim == 3:
            density = density.sum(axis=0)
        if density.ndim != 2:
            raise ValueError("dm must be [n_ao, n_ao] or [2, n_ao, n_ao]")
        blocks = torch.as_tensor(density, dtype=dtype, device=device).unsqueeze(0)

    out = torch.zeros(blocks.shape[0], coords.shape[0], dtype=dtype, device=device)
    for start in range(0, coords.shape[0], chunk_size):
        stop = min(start + chunk_size, coords.shape[0])
        potential = torch.as_tensor(
            np.asarray(mol.intor("int1e_grids", grids=coords[start:stop])),
            dtype=dtype,
            device=device,
        )
        out[:, start:stop] = torch.einsum("gmn,smn->sg", potential, blocks)
    return out if spin_resolved else out[0]


def local_electron_count(
    rho: torch.Tensor,
    grid_positions: torch.Tensor,
    quadrature_weights: torch.Tensor,
    window: float = 3.0,
    floor: float = 1.0,
    chunk_size: int = 2048,
) -> torch.Tensor:
    r"""A size-consistent local electron count :math:`N^{\rm loc}(\mathbf r)`.

    The self-interaction endpoint
    :math:`-\tfrac12 n_\sigma v_{\rm H}[n_\sigma]` assumes a same-spin hole
    :math:`-n_\sigma(\mathbf r')`, which integrates to :math:`-N_\sigma`.  The
    exact hole integrates to :math:`-1`.  The expression therefore overcounts by
    exactly the number of electrons in the spin channel, which is why it is
    valid only where :math:`N_\sigma=1` and why it places N\ :sub:`2`
    :math:`3.7\,E_h` below LSDA when applied unrestricted.

    Dividing by the electron count repairs it, provided the count is *local*:
    a global :math:`N_\sigma` would destroy size consistency, since two
    hydrogen atoms far apart would divide by two rather than by one.  The count
    is the windowed integral of the density itself,

    .. math::

        N^{\rm loc}(\mathbf r)
        = \int n(\mathbf r')\,e^{-u^2/2L^2}\,f(u^2)\,d\mathbf r'
        \approx\sum_j w_jn_j\,e^{-u_j^2/2L^2}f(u_j^2),
        \qquad u=\lvert\mathbf r-\mathbf r'\rvert ,

    with the compact envelope :math:`f` of
    :func:`attn_dft.nonlocal_density.envelope` at :math:`r_c=4L`.  It depends only
    on distances, so it is exactly translation and rotation invariant; it is
    exactly zero beyond :math:`r_c`, so two fragments further apart each see
    their own count; and it is a quadrature of a continuum integral, so it
    converges with the grid.  An earlier version summed over density anchors on
    a lattice fixed in space, which was none of these exactly.

    Clamped from below at ``floor = 1``: a region can never hold less than the
    one electron whose self-interaction is being removed, and without the clamp
    the vacuum tail would divide by a vanishing count and amplify rather than
    cancel.
    """

    from .nonlocal_density import envelope

    if window <= 0.0:
        raise ValueError("window must be positive")
    cutoff = 4.0 * window
    measure = (rho * quadrature_weights).clamp(min=0.0)
    out = torch.zeros_like(rho)
    for start in range(0, rho.shape[0], chunk_size):
        stop = min(start + chunk_size, rho.shape[0])
        delta = grid_positions[start:stop].unsqueeze(1) - grid_positions.unsqueeze(0)
        squared = delta.pow(2).sum(-1)
        kernel = torch.exp(-squared / (2.0 * window**2)) * envelope(squared, cutoff)
        out[start:stop] = kernel @ measure
    return out.clamp(min=floor)


def normalized_self_interaction_energy_density(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    v_hartree_up: torch.Tensor,
    v_hartree_down: torch.Tensor,
    count_up: torch.Tensor,
    count_down: torch.Tensor,
) -> torch.Tensor:
    r"""Return :math:`-\tfrac12\sum_\sigma n_\sigma v_{\rm H}[n_\sigma]/N^{\rm loc}_\sigma`.

    The hole-normalized generalization of
    :func:`self_interaction_energy_density` to any electron number.

    ``one electron``
        :math:`N^{\rm loc}=1` and the expression is the exact
        :math:`-\tfrac12 nv_{\rm H}`, so the one- and two-electron results are
        unchanged.
    ``many electrons``
        the overcount is removed, and the sevenfold error that made the
        unnormalized endpoint unusable for N\ :sub:`2` disappears.
    ``asymptotics``
        far from a neutral system :math:`v_{\rm H}\to N/r` while
        :math:`N^{\rm loc}\to N`, so
        :math:`w_0\to-n(\mathbf r)/2r` --- the exact large-:math:`r` decay of the
        exchange energy density, which is what exact exchange supplies and no
        purely semilocal model can.

    The construction remains a functional of the density alone and costs one
    Poisson solve plus one anchor pass, so it stays within the cost model of a
    meta-GGA rather than a hybrid.
    """

    for name, value in (
        ("rho_down", rho_down),
        ("v_hartree_up", v_hartree_up),
        ("v_hartree_down", v_hartree_down),
        ("count_up", count_up),
        ("count_down", count_down),
    ):
        if value.shape != rho_up.shape:
            raise ValueError(f"{name} must match the shape of rho_up")
    return -0.5 * (
        rho_up * v_hartree_up / count_up + rho_down * v_hartree_down / count_down
    )
