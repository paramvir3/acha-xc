"""Exchange-correlation energy assembly."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import PI


@dataclass(frozen=True)
class XCResult:
    """Energy outputs returned by the functional core."""

    energy_density: torch.Tensor | None
    epsilon_xc: torch.Tensor | None
    semilocal_xc_energy: torch.Tensor
    dispersion_energy: torch.Tensor | None
    total_xc_energy: torch.Tensor
    hole_residual_energy: torch.Tensor | None = None
    #: Per-point positivity line-search step in ``[0, 1]``.  A value below
    #: one means the neural deviation had to be shortened to keep the pair
    #: density non-negative; values near zero mean the model is pinned
    #: against the constraint and its gradient is nearly blocked.
    feasible_step: torch.Tensor | None = None


#: Densities at or below this value contribute exactly zero energy density.
#: Chosen far below any physical density but far above float64 denormals, so
#: that fractional powers and their gradients stay finite.
VACUUM_DENSITY_FLOOR = 1.0e-30


def vacuum_floor(dtype: torch.dtype) -> float:
    r"""The smallest density treated as occupied, in the working precision.

    :data:`VACUUM_DENSITY_FLOOR` (``1e-30``) in float64 and ``1e-15`` in
    float32.  The semilocal invariants need :math:`|\nabla n|^2` and their
    derivatives need :math:`\tau/n^2`.  At the float32 floor
    :math:`n^2=10^{-30}`, so the first stays above the float32 minimum of
    :math:`10^{-38}` and the second below its maximum of
    :math:`3\times10^{38}`, also near a nodal plane, where :math:`\tau` stays
    finite while :math:`n` vanishes.  Both floors are physical vacuum: the
    energy density there is :math:`\lesssim n^{4/3}`, under :math:`10^{-20}`.
    """

    return VACUUM_DENSITY_FLOOR if torch.finfo(dtype).bits > 32 else 1.0e-15


def screened_power(
    rho: torch.Tensor,
    exponent: float,
    floor: float | None = None,
) -> torch.Tensor:
    r"""Return ``rho**exponent``, exactly zero in vacuum, with finite gradients.

    Clamping the density from *below* by a stabilizer ``eps`` -- as the earlier
    implementation did -- makes the exchange energy density tend to
    ``-C eps^{4/3} \neq 0`` instead of ``0`` as ``n \to 0``.  On a Becke grid the
    far tail cells have enormous volumes (measured: ``w`` up to ``10^{10}``
    bohr^3 on an unbounded radial grid), so a floor of ``10^{-7}`` can
    contribute tens of Hartree of pure artefact.

    The correct behaviour is that a vacuum point contributes nothing.  Masking
    with :func:`torch.where` also blocks the ``rho^{-2/3} -> inf`` gradient that
    a bare ``0**(4/3)`` would produce in the backward pass.  ``floor`` defaults
    to :func:`vacuum_floor` of the working precision.
    """

    if floor is None:
        floor = vacuum_floor(rho.dtype)
    positive = rho > floor
    safe = torch.where(positive, rho, torch.full_like(rho, floor))
    return torch.where(positive, safe.pow(exponent), torch.zeros_like(rho))


def spin_lda_exchange_energy_density(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
) -> torch.Tensor:
    r"""Spin-resolved Slater exchange energy density used as a constraint.

    ``e_x = -\frac34(6/\pi)^{1/3}[n_\uparrow^{4/3}+n_\downarrow^{4/3}]``, which
    vanishes exactly in vacuum -- see :func:`screened_power`.
    """

    spin_sum = screened_power(rho_up, 4.0 / 3.0) + screened_power(rho_down, 4.0 / 3.0)
    return -0.75 * (6.0 / PI) ** (1.0 / 3.0) * spin_sum


#: Perdew--Wang 1992 parameters, ``(A, alpha_1, beta_1, beta_2, beta_3, beta_4)``
#: with ``p = 1``, for the unpolarized gas, the fully polarized gas, and minus
#: the spin stiffness.  The values of ``A`` carry the extra digits of libxc's
#: ``LDA_C_PW_MOD`` -- the form PBE is defined with -- rather than the
#: five-figure values printed in the paper (``LDA_C_PW``).
#: J. P. Perdew and Y. Wang, Phys. Rev. B 45, 13244 (1992).
PW92_PARAMETERS = {
    "unpolarized": (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294),
    "polarized": (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517),
    "minus_stiffness": (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671),
}
#: ``f''(0) = 8 / (9 (2^{4/3} - 2))`` for ``f(zeta) = [(1+zeta)^{4/3} +
#: (1-zeta)^{4/3} - 2] / (2^{4/3} - 2)``, to the precision libxc uses.
PW92_FZ20 = 1.709920934161365617563962776245


def _pw92_g(rs: torch.Tensor, parameters: tuple[float, ...]) -> torch.Tensor:
    r"""The Perdew--Wang interpolant

    .. math::

        G(r_s)=-2A(1+\alpha_1r_s)\,
        \ln\!\left[1+\frac{1}{2A\left(\beta_1r_s^{1/2}+\beta_2r_s
                   +\beta_3r_s^{3/2}+\beta_4r_s^2\right)}\right],

    one analytic form for every density: it reproduces the high-density
    expansion :math:`A\ln r_s+\ldots` and decays as :math:`-\alpha_1/(\beta_4r_s)`
    at low density, with no branch.  ``log1p`` keeps it accurate where the
    argument is tiny, i.e. at the low densities of a molecular tail.
    """

    a, alpha1, beta1, beta2, beta3, beta4 = parameters
    root = rs.sqrt()
    series = beta1 * root + beta2 * rs + beta3 * rs * root + beta4 * rs * rs
    return -2.0 * a * (1.0 + alpha1 * rs) * torch.log1p(1.0 / (2.0 * a * series))


def lda_correlation_per_particle_pw92(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
) -> torch.Tensor:
    r"""Perdew--Wang 1992 correlation energy per electron of the uniform gas.

    .. math::

        \varepsilon_c(r_s,\zeta)=\varepsilon_c^0
          +\alpha_c\,\frac{f(\zeta)}{f''(0)}\left(1-\zeta^4\right)
          +\left(\varepsilon_c^1-\varepsilon_c^0\right)f(\zeta)\,\zeta^4,

    with :math:`\varepsilon_c^0=G_{\rm unpol}`, :math:`\varepsilon_c^1=G_{\rm pol}`
    and the spin stiffness :math:`\alpha_c=-G_{-\alpha}`.  Matches libxc's
    ``LDA_C_PW_MOD`` to rounding (tested).

    It replaces Perdew--Zunger 1981, which had two defects here.  Its two
    branches meet at :math:`r_s=1` with a jump of :math:`3.2\times10^{-5}\,E_h`
    per electron in value and :math:`1.3\times10^{-5}` in slope, so every
    molecule carried a discontinuity in :math:`v_{\rm xc}` on the surface
    :math:`r_s=1`; and it interpolated in spin with :math:`f(\zeta)` alone, with
    no spin stiffness.  The implementation also clamped the density at
    :math:`10^{-7}` before computing :math:`r_s`, which froze
    :math:`\varepsilon_c` at its :math:`r_s=134` value over the whole tail of
    every molecule -- 16.5 % of the grid points of N\ :sub:`2`.  Here the density
    is used as it is down to the vacuum floor, and the result is exactly zero
    below it.
    """

    rho = rho_up + rho_down
    occupied = rho > vacuum_floor(rho.dtype)
    safe = torch.where(occupied, rho, torch.ones_like(rho))
    rs = (3.0 / (4.0 * PI * safe)).pow(1.0 / 3.0)
    zeta = ((rho_up - rho_down) / safe).clamp(min=-1.0, max=1.0)
    unpolarized = _pw92_g(rs, PW92_PARAMETERS["unpolarized"])
    polarized = _pw92_g(rs, PW92_PARAMETERS["polarized"])
    stiffness = -_pw92_g(rs, PW92_PARAMETERS["minus_stiffness"])
    f_zeta = ((1.0 + zeta).pow(4.0 / 3.0) + (1.0 - zeta).pow(4.0 / 3.0) - 2.0) / (
        2.0 ** (4.0 / 3.0) - 2.0
    )
    zeta4 = zeta.pow(4)
    eps_c = (
        unpolarized
        + stiffness * f_zeta / PW92_FZ20 * (1.0 - zeta4)
        + (polarized - unpolarized) * f_zeta * zeta4
    )
    return torch.where(occupied, eps_c, torch.zeros_like(eps_c))


def spin_lda_xc_energy_density(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
) -> torch.Tensor:
    r"""Spin-LSDA: Slater exchange plus Perdew--Wang 1992 correlation.

    Both terms vanish exactly in vacuum; see
    :func:`lda_correlation_per_particle_pw92`.  No stabilizer enters either
    term.
    """

    rho = rho_up + rho_down
    correlation = rho * lda_correlation_per_particle_pw92(rho_up, rho_down)
    return spin_lda_exchange_energy_density(rho_up, rho_down) + correlation


