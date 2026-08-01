"""Exchange-correlation energy assembly."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import DEFAULT_EPS, PI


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


def screened_power(
    rho: torch.Tensor,
    exponent: float,
    floor: float = VACUUM_DENSITY_FLOOR,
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
    a bare ``0**(4/3)`` would produce in the backward pass.
    """

    positive = rho > floor
    safe = torch.where(positive, rho, torch.full_like(rho, floor))
    return torch.where(positive, safe.pow(exponent), torch.zeros_like(rho))


def spin_lda_exchange_energy_density(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    r"""Spin-resolved Slater exchange energy density used as a constraint.

    ``e_x = -\frac34(6/\pi)^{1/3}[n_\uparrow^{4/3}+n_\downarrow^{4/3}]``, which
    vanishes exactly in vacuum -- see :func:`screened_power`.
    """

    del eps  # the vacuum floor, not the log stabilizer, is what matters here
    spin_sum = screened_power(rho_up, 4.0 / 3.0) + screened_power(rho_down, 4.0 / 3.0)
    return -0.75 * (6.0 / PI) ** (1.0 / 3.0) * spin_sum


def _pz81_correlation_unpolarized(rs: torch.Tensor) -> torch.Tensor:
    high_density = 0.0311 * torch.log(rs) - 0.048 + 0.0020 * rs * torch.log(rs) - 0.0116 * rs
    low_density = -0.1423 / (1.0 + 1.0529 * torch.sqrt(rs) + 0.3334 * rs)
    return torch.where(rs < 1.0, high_density, low_density)


def _pz81_correlation_polarized(rs: torch.Tensor) -> torch.Tensor:
    high_density = 0.01555 * torch.log(rs) - 0.0269 + 0.0007 * rs * torch.log(rs) - 0.0048 * rs
    low_density = -0.0843 / (1.0 + 1.3981 * torch.sqrt(rs) + 0.2611 * rs)
    return torch.where(rs < 1.0, high_density, low_density)


def lda_correlation_per_particle_pz81(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Perdew-Zunger 1981 LSDA correlation energy per particle.

    This is the standard Ceperley-Alder uniform-electron-gas parameterization
    used here as the exact-condition baseline for the uniform-gas limit. The
    spin interpolation is symmetric in the sign of the spin polarization.
    """

    rho = torch.clamp(rho_up + rho_down, min=eps)
    rs = torch.clamp((3.0 / (4.0 * PI * rho)).pow(1.0 / 3.0), min=eps)
    zeta = torch.clamp((rho_up - rho_down) / rho, min=-1.0 + eps, max=1.0 - eps)
    eps_c_unpolarized = _pz81_correlation_unpolarized(rs)
    eps_c_polarized = _pz81_correlation_polarized(rs)
    spin_interpolation = (
        (1.0 + zeta).pow(4.0 / 3.0)
        + (1.0 - zeta).pow(4.0 / 3.0)
        - 2.0
    ) / (2.0 ** (4.0 / 3.0) - 2.0)
    return eps_c_unpolarized + spin_interpolation * (eps_c_polarized - eps_c_unpolarized)


def spin_lda_xc_energy_density(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    r"""Spin-LSDA exchange plus PZ81 uniform-gas correlation energy density.

    Both terms vanish exactly in vacuum: the correlation contribution is
    ``n \varepsilon_c``, so it is multiplied by the *unclamped* density and
    masked below the vacuum floor.  Using the clamped density here previously
    left a spurious ``eps \varepsilon_c(r_s[eps])`` in every empty cell.
    """

    rho = rho_up + rho_down
    correlation = rho * lda_correlation_per_particle_pz81(rho_up, rho_down, eps=eps)
    correlation = torch.where(
        rho > VACUUM_DENSITY_FLOOR, correlation, torch.zeros_like(correlation)
    )
    return spin_lda_exchange_energy_density(rho_up, rho_down, eps=eps) + correlation


