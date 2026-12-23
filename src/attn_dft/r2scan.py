r"""r2SCAN exchange and correlation in PyTorch: the anchor of the production functional.

J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew and J. Sun,
J. Phys. Chem. Lett. 11, 8208 (2020); erratum 11, 9248 (2020).

The functional is written in the variables :func:`attn_dft.radial_hole.semilocal_invariants`
already provides, so the production model and this anchor share one set of
invariants.  It matches libxc's ``MGGA_X_R2SCAN`` and ``MGGA_C_R2SCAN`` pointwise
to rounding (``tests/test_bounded_mgga.py``).

Exchange is written per spin, as an enhancement over polarized Slater exchange,
because the exact spin-scaling relation makes exchange a sum of one-spin
functionals:

.. math::

    e_x = \sum_\sigma e_x^{S}(n_\sigma)\,F_x(s_\sigma,\bar\alpha_\sigma),\qquad
    F_x = \bigl[h_x^1(p) + f_x(\bar\alpha)\,(h_x^0-h_x^1(p))\bigr]\,g_x(p),

with :math:`p=s_\sigma^2`, the regularized iso-orbital indicator
:math:`\bar\alpha=(\tau-\tau_W)/(\tau_{\rm unif}+\eta\tau_W)` and the rSCAN
polynomial interpolation :math:`f_x`.  Correlation is the SCAN form with the same
regularization and the r2SCAN gradient-expansion correction :math:`\Delta y`.

Both corrections that restore the second-order gradient expansion are derived
here, not only quoted, because the derivation fixes their constants.  For a
slowly varying density
:math:`\bar\alpha-1\approx d_s^{-1}[-(\tfrac{40}{27}+\tfrac{5\eta}{3})p+\tfrac{20}{9}q]`.
Integrating the Laplacian term by parts against :math:`n^{4/3}` turns
:math:`q` into :math:`p/3`, so exchange acquires the spurious term
:math:`-C_\eta f_x'(1)(h_x^0-1)p` with :math:`C_\eta=\tfrac{20}{27}+\tfrac{5\eta}{3}`,
which :math:`x(p)` cancels.  Against :math:`n\,D(r_s)`,
:math:`D=\varepsilon_c^{\rm LDA0}G_c-\varepsilon_c^{\rm LSDA1}`, the same
integration gives the correlation term
:math:`f_c'(1)\,p\,[20r_sD'-45\eta D]/(27d_s)`, which :math:`\Delta y` cancels.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb

import torch

from .constants import PI
from .energy import PW92_FZ20, PW92_PARAMETERS

#: Regularization of the iso-orbital indicator, shared by exchange and correlation.
ETA = 1.0e-3
#: Damping scale of the gradient-expansion corrections, :math:`e^{-p^2/d_{p2}^4}`.
DP2 = 0.361

#: rSCAN interpolation polynomials :math:`f(\alpha)=\sum_{i=0}^7c_i\alpha^i` for
#: :math:`\alpha\le2.5`, exchange and correlation.
FX_COEFFICIENTS = (
    1.0, -0.667, -0.4445555, -0.663086601049, 1.451297044490,
    -0.887998041597, 0.234528941479, -0.023185843322,
)
FC_COEFFICIENTS = (
    1.0, -0.64, -0.4352, -1.535685604549, 3.061560252175,
    -1.915710236206, 0.516884468372, -0.051848879792,
)
#: Beyond :math:`\alpha=2.5` the SCAN tail :math:`-d\,e^{c_2/(1-\alpha)}`.
X_TAIL = (0.8, 1.24)
C_TAIL = (1.5, 0.7)
ALPHA_JOIN = 2.5


def _about_one(coefficients) -> tuple[float, ...]:
    r"""The same polynomial in powers of :math:`\alpha-1`, expanded in exact arithmetic.

    In powers of :math:`\alpha` the terms near :math:`\alpha=2.5` reach 230
    (exchange) and 490 (correlation) and cancel to below one, which costs
    float32 four significant digits.  About :math:`\alpha=1` the largest sum of
    term magnitudes on :math:`[0,2.5]` is 5.7 and 9.5.
    """

    exact = [Fraction(repr(c)) for c in coefficients]
    return tuple(
        float(sum(exact[j] * comb(j, i) for j in range(i, len(exact))))
        for i in range(len(exact))
    )


_FX_ABOUT_ONE = _about_one(FX_COEFFICIENTS)
_FC_ABOUT_ONE = _about_one(FC_COEFFICIENTS)

# exchange
H0X = 1.174
K1 = 0.065
A1 = 4.9479
MU_AK = 10.0 / 81.0
C_ETA = 20.0 / 27.0 + 5.0 * ETA / 3.0
#: :math:`f_x'(1)(h_x^0-1)`, the spurious gradient coefficient of the interpolation.
C2X = sum(i * c for i, c in enumerate(FX_COEFFICIENTS)) * (H0X - 1.0)

# correlation
GAMMA = (1.0 - 0.6931471805599453) / PI**2
# Three constants carry the digits libxc uses rather than those printed in the
# SCAN paper (0.066725, 0.128026, 2.3631), so that the anchor matches the
# r2SCAN every code runs; the differences are 1e-6 to 4e-5 relative.
BETA_MB = 0.06672455060314922
B1C, B2C, B3C = 0.0285764, 0.0889, 0.125541
CHI_INFINITY = 0.12802585262625815
GC_COEFFICIENT = 2.363
#: :math:`f_c'(1)`.
DF2C = sum(i * c for i, c in enumerate(FC_COEFFICIENTS))

#: Polarized Slater exchange per unit :math:`n_\sigma^{4/3}`.
POLARIZED_SLATER = -0.75 * (6.0 / PI) ** (1.0 / 3.0)
#: Below this reduced gradient :math:`g_x=1` to all precision, and its slope is 0.
_S_NEGLIGIBLE = 1.0e-20
#: libxc's floor on :math:`1\pm\zeta` (``DBL_EPSILON``), used in every precision.
ZETA_THRESHOLD = 2.220446049250313e-16


def _interpolation(alpha: torch.Tensor, coefficients, tail) -> torch.Tensor:
    r"""rSCAN's :math:`f(\alpha)`: a polynomial up to 2.5, SCAN's exponential beyond.

    ``coefficients`` are those of :func:`_about_one`, in powers of :math:`\alpha-1`.

    Each branch is evaluated on an argument clamped into its own range, so the
    branch :func:`torch.where` discards is finite and contributes a zero
    gradient.
    """

    c2, d = tail
    shifted = alpha.clamp(max=ALPHA_JOIN) - 1.0
    poly = torch.full_like(shifted, coefficients[-1])
    for c in reversed(coefficients[:-1]):
        poly = poly * shifted + c
    outer = alpha.clamp(min=ALPHA_JOIN)
    exponential = -d * torch.exp(c2 / (1.0 - outer))
    return torch.where(alpha <= ALPHA_JOIN, poly, exponential)


def regularized_alpha(
    alpha: torch.Tensor, weizsaecker_ratio: torch.Tensor, eta: float = ETA
) -> torch.Tensor:
    r""":math:`\bar\alpha=\alpha/(1+\eta\,\tau_W/\tau_{\rm unif})`.

    Exact rewriting of :math:`(\tau-\tau_W)/(\tau_{\rm unif}+\eta\tau_W)` in terms of
    the unregularized :math:`\alpha=(\tau-\tau_W)/\tau_{\rm unif}`, with
    ``weizsaecker_ratio`` :math:`=\tau_W/\tau_{\rm unif}`: :math:`\tfrac53s_\sigma^2`
    per spin, :math:`\tfrac53s^2/d_s` for the total density.  ``eta`` is r2SCAN's
    unless given; the learned terms of :mod:`attn_dft.bounded_mgga` pass 0.3.
    """

    return alpha / (1.0 + eta * weizsaecker_ratio)


def exchange_enhancement(s_sigma: torch.Tensor, alpha_sigma: torch.Tensor) -> torch.Tensor:
    r"""r2SCAN :math:`F_x(s_\sigma,\alpha_\sigma)` over polarized Slater exchange.

    Takes the *unregularized* :math:`\alpha_\sigma` of the invariants.  Lies in
    :math:`(0,h_x^0]` for every input: :math:`h_x^1\le1+k_1<h_x^0`, the
    interpolation weight is at most one, and :math:`0<g_x\le1`.
    """

    p = s_sigma * s_sigma
    alpha = regularized_alpha(alpha_sigma, (5.0 / 3.0) * p)
    x = (C_ETA * C2X * torch.exp(-(p * p) / DP2**4) + MU_AK) * p
    h1 = 1.0 + K1 - K1 * K1 / (K1 + x)
    f = _interpolation(alpha, _FX_ABOUT_ONE, X_TAIL)
    present = s_sigma > _S_NEGLIGIBLE
    safe = torch.where(present, s_sigma, torch.ones_like(s_sigma))
    g = torch.where(present, -torch.expm1(-A1 / safe.sqrt()), torch.ones_like(s_sigma))
    return (h1 + f * (H0X - h1)) * g


def _pw92_g_and_slope(rs: torch.Tensor, parameters) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Perdew--Wang :math:`G(r_s)` and :math:`dG/dr_s`, analytically."""

    a, alpha1, beta1, beta2, beta3, beta4 = parameters
    root = rs.sqrt()
    q = beta1 * root + beta2 * rs + beta3 * rs * root + beta4 * rs * rs
    dq = 0.5 * beta1 / root + beta2 + 1.5 * beta3 * root + 2.0 * beta4 * rs
    log_term = torch.log1p(1.0 / (2.0 * a * q))
    g = -2.0 * a * (1.0 + alpha1 * rs) * log_term
    dg = -2.0 * a * alpha1 * log_term + 2.0 * a * (1.0 + alpha1 * rs) * dq / (q * (2.0 * a * q + 1.0))
    return g, dg


def _lsda1(rs: torch.Tensor, zeta: torch.Tensor, f_zeta: torch.Tensor):
    r"""PW92 :math:`\varepsilon_c(r_s,\zeta)` and its :math:`r_s`-derivative at fixed :math:`\zeta`."""

    unpolarized, d_unpolarized = _pw92_g_and_slope(rs, PW92_PARAMETERS["unpolarized"])
    polarized, d_polarized = _pw92_g_and_slope(rs, PW92_PARAMETERS["polarized"])
    minus_stiffness, d_minus_stiffness = _pw92_g_and_slope(rs, PW92_PARAMETERS["minus_stiffness"])
    zeta4 = zeta.pow(4)
    stiffness_weight = f_zeta / PW92_FZ20 * (1.0 - zeta4)
    polarized_weight = f_zeta * zeta4
    value = unpolarized - minus_stiffness * stiffness_weight + (polarized - unpolarized) * polarized_weight
    slope = (
        d_unpolarized - d_minus_stiffness * stiffness_weight
        + (d_polarized - d_unpolarized) * polarized_weight
    )
    return value, slope


def correlation_per_particle(
    rs: torch.Tensor,
    zeta: torch.Tensor,
    s: torch.Tensor,
    alpha: torch.Tensor,
    spin_fractions: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    r"""r2SCAN correlation energy per electron, :math:`\varepsilon_c(r_s,\zeta,s,\alpha)`.

    Takes the total-density invariants with the *unregularized* :math:`\alpha`.
    :math:`\varepsilon_c=\varepsilon_c^1+f_c(\bar\alpha)(\varepsilon_c^0-\varepsilon_c^1)`,
    which vanishes exactly for a fully polarized single orbital
    (:math:`\bar\alpha=0`, :math:`G_c(\pm1)=0`).

    ``spin_fractions``, if given, is :math:`(1+\zeta,1-\zeta)=(2n_\uparrow/n,2n_\downarrow/n)`
    computed from the spin densities.  Near full polarization ``1 - zeta`` loses
    every digit of the minority density to cancellation; in float32 that alone
    moves :math:`\phi` by :math:`10^{-5}`.

    The fractional powers of :math:`1\pm\zeta` are taken on arguments floored at
    :data:`ZETA_THRESHOLD`, as libxc does: :math:`(1\pm\zeta)^{2/3}` has an
    infinite slope at full polarization, which would otherwise put
    ``inf * 0 = nan`` into the potential of every one-electron region.
    """

    if spin_fractions is None:
        spin_fractions = (1.0 + zeta, 1.0 - zeta)
    plus = spin_fractions[0].clamp(min=ZETA_THRESHOLD)
    minus = spin_fractions[1].clamp(min=ZETA_THRESHOLD)
    plus13, minus13 = plus.pow(1.0 / 3.0), minus.pow(1.0 / 3.0)
    phi = 0.5 * (plus13 * plus13 + minus13 * minus13)
    d_x = 0.5 * (plus * plus13 + minus * minus13)
    d_s = 0.5 * (plus * plus13 * plus13 + minus * minus13 * minus13)
    f_zeta = (2.0 * d_x - 2.0) / (2.0 ** (4.0 / 3.0) - 2.0)
    p = s * s
    alpha_bar = regularized_alpha(alpha, (5.0 / 3.0) * p / d_s)
    root_rs = rs.sqrt()

    # eps_c^1: PW92 + H_1, with the r2SCAN correction Delta y
    lsda1, d_lsda1 = _lsda1(rs, zeta, f_zeta)
    phi3 = phi * phi * phi
    w1 = torch.expm1(-lsda1 / (GAMMA * phi3))
    beta = BETA_MB * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
    t2 = (3.0 * PI**2 / 16.0) ** (2.0 / 3.0) * p / (phi * phi * rs)
    y = beta / (GAMMA * w1) * t2

    # eps_c^0: the alpha -> 0 limit
    denominator = 1.0 + B2C * root_rs + B3C * rs
    lda0 = -B1C / denominator
    d_lda0 = B1C * (0.5 * B2C / root_rs + B3C) / (denominator * denominator)
    zeta12 = zeta.pow(12)
    g_c = (1.0 - GC_COEFFICIENT * (d_x - 1.0)) * (1.0 - zeta12)
    w0 = torch.expm1(-lda0 / B1C)
    g_infinity = (1.0 + 4.0 * CHI_INFINITY * p).pow(-0.25)
    h0 = B1C * torch.log1p(w0 * (1.0 - g_infinity))
    eps0 = (lda0 + h0) * g_c

    difference = lda0 * g_c - lsda1
    d_difference = d_lda0 * g_c - d_lsda1
    delta_y = (
        DF2C / (27.0 * GAMMA * d_s * phi3 * w1)
        * (20.0 * rs * d_difference - 45.0 * ETA * difference)
        * p * torch.exp(-(p * p) / DP2**4)
    )
    g = (1.0 + 4.0 * (y - delta_y)).pow(-0.25)
    h1 = GAMMA * phi3 * torch.log1p(w1 * (1.0 - g))
    eps1 = lsda1 + h1

    f = _interpolation(alpha_bar, _FC_ABOUT_ONE, C_TAIL)
    return eps1 + f * (eps0 - eps1)
