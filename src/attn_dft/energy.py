"""Exchange-correlation energy assembly."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import DEFAULT_EPS, PI


@dataclass(frozen=True)
class B3LYPCoefficients:
    """Conventional B3LYP-like coefficients used by the 2026 paper appendix."""

    hf_alpha: float = 0.20
    slater: float = 0.80
    b88: float = 0.72
    vwn: float = 0.19
    lyp: float = 0.81


@dataclass(frozen=True)
class XCResult:
    """Energy outputs returned by functional cores."""

    energy_density: torch.Tensor | None
    epsilon_xc: torch.Tensor | None
    semilocal_xc_energy: torch.Tensor
    hf_exchange_energy: torch.Tensor | None
    dispersion_energy: torch.Tensor | None
    total_xc_energy: torch.Tensor
    hole_residual_energy: torch.Tensor | None = None
    pair_interaction_energy: torch.Tensor | None = None
    hartree_energy: torch.Tensor | None = None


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


def lda_exchange_per_particle(rho: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Slater LDA exchange energy per particle from the 2025 paper."""

    rho13 = torch.clamp(rho, min=eps).pow(1.0 / 3.0)
    return -0.75 * (3.0 / PI) ** (1.0 / 3.0) * rho13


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


def constrained_enhancement_energy_density(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    enhancement_factor: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Skala-like constrained neural enhancement energy density.

    ``enhancement_factor=1`` recovers spin-polarized Slater LDA exchange. Values
    above one allow the bounded neural factor to also represent correlation-like
    stabilization while retaining the correct density scaling prefactor.
    """

    return spin_lda_exchange_energy_density(rho_up, rho_down, eps=eps) * enhancement_factor


def paper2025_postprocess(
    h1: torch.Tensor,
    h2: torch.Tensor,
    rho: torch.Tensor,
    zeta: torch.Tensor,
    beta: float = 0.03,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """2025 Eqs. 4 and output postprocessing for epsilon_xc."""

    one_plus = torch.clamp(1.0 + zeta, min=eps)
    one_minus = torch.clamp(1.0 - zeta, min=eps)
    spin_scaling = 0.5 * (one_plus.pow(4.0 / 3.0) + one_minus.pow(4.0 / 3.0))
    f_sigma = h1 * lda_exchange_per_particle(rho, eps=eps) * spin_scaling
    f_beta = beta - h2 * torch.clamp(rho, min=eps).pow(1.0 / 6.0)
    return f_sigma + f_beta


def integrate_xc_energy(
    epsilon_xc: torch.Tensor,
    rho: torch.Tensor,
    quadrature_weights: torch.Tensor,
    hf_exchange_energy: torch.Tensor | float | None = None,
    alpha: float = 0.25,
    dispersion_energy: torch.Tensor | float | None = None,
) -> XCResult:
    """Integrate ``rho * epsilon_xc`` and add optional HF/dispersion terms."""

    energy_density = rho * epsilon_xc
    semilocal = torch.sum(energy_density * quadrature_weights)
    total = semilocal
    hf_tensor = None
    disp_tensor = None
    if hf_exchange_energy is not None:
        hf_tensor = torch.as_tensor(hf_exchange_energy, dtype=semilocal.dtype, device=semilocal.device)
        total = total + alpha * hf_tensor
    if dispersion_energy is not None:
        disp_tensor = torch.as_tensor(dispersion_energy, dtype=semilocal.dtype, device=semilocal.device)
        total = total + disp_tensor
    return XCResult(
        energy_density=energy_density,
        epsilon_xc=epsilon_xc,
        semilocal_xc_energy=semilocal,
        hf_exchange_energy=hf_tensor,
        dispersion_energy=disp_tensor,
        total_xc_energy=total,
    )


def enhanced_b3lyp_energy_density(
    exchange_factor_up: torch.Tensor,
    exchange_factor_down: torch.Tensor,
    correlation_factor: torch.Tensor,
    slater_x_up: torch.Tensor,
    slater_x_down: torch.Tensor,
    b88_x_up: torch.Tensor,
    b88_x_down: torch.Tensor,
    vwn_c: torch.Tensor,
    lyp_c: torch.Tensor,
    coefficients: B3LYPCoefficients | None = None,
) -> torch.Tensor:
    """2026 Appendix B, Eqs. A15-A16.

    Inputs are pointwise energy densities from the host DFT code.
    """

    if coefficients is None:
        coefficients = B3LYPCoefficients()
    ex_up = exchange_factor_up * (
        coefficients.slater * slater_x_up + coefficients.b88 * b88_x_up
    )
    ex_down = exchange_factor_down * (
        coefficients.slater * slater_x_down + coefficients.b88 * b88_x_down
    )
    ec = correlation_factor * (coefficients.vwn * vwn_c + coefficients.lyp * lyp_c)
    return ex_up + ex_down + ec
