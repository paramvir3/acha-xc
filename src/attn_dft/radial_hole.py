r"""ACHA-XC v4: local coupling-constant-averaged XC hole in relative coordinates.

Why this replaces grid-pair transport
-------------------------------------
The v2/v3 models represent the pair density on the *grid-pair* index ``(i,j)``.
That choice forces three defects that no amount of training can remove:

* the Sinkhorn marginal ``sum_j Gamma_{i sigma, j sigma'} = m_{i sigma}
  (N_{sigma'} - delta)`` uses the **global** electron count, so two fragments at
  infinite separation share pair mass and the functional is not size consistent;
* the pair energy is contracted against ``1/|r_i-r_j|`` on a Becke grid and a
  Hartree energy of the same magnitude is subtracted, so chemical accuracy is
  destroyed by quadrature error;
* the transport costs ``O(N_grid^2)``.

This module represents the same physical object -- the coupling-constant
averaged exchange-correlation hole -- in **relative coordinates**,

.. math::

    \bar h^{\sigma\sigma'}(\mathbf r, u), \qquad u = |\mathbf r' - \mathbf r|,

spherically averaged in ``u``.  Every exact condition then becomes a *pointwise
linear constraint* on a small coefficient vector, and the ``u`` integral is done
analytically.  The result is ``O(N_grid K)`` with ``K = 13``, is manifestly size
consistent, needs no pair quadrature, and reduces **exactly** to LSDA when the
inhomogeneity gate vanishes.

Representation
--------------
With a per-point, per-source-spin length scale :math:`\lambda_\sigma(\mathbf r)`
and :math:`x = u/\lambda_\sigma`,

.. math::

    \bar h^{\sigma\sigma}(\mathbf r,u)
      &= \frac{1}{\lambda_\sigma^3}\sum_k C_k^{\sigma\sigma}(\mathbf r) B_k(x), \\
    \bar h^{\sigma\sigma'}(\mathbf r,u)
      &= \frac{\chi_{\sigma'}(\mathbf r)}{\lambda_\sigma^3}
         \sum_k C_k^{\sigma\sigma'}(\mathbf r) B_k(x),
         \qquad \sigma'\neq\sigma,\ \ \chi_{\sigma'}=n_{\sigma'}/n .

Every basis function carries unit charge,
:math:`4\pi\int_0^\infty x^2B_k(x)dx=1`, with moments

.. math::
    \mu_k = 4\pi\!\int_0^\infty\! xB_k\,dx,\quad b_k=B_k(0),\quad b'_k=B'_k(0).

Exact conditions as linear constraints
--------------------------------------
=================================  ==========================================
condition                          constraint on ``C``
=================================  ==========================================
same-spin hole charge ``-1``       ``sum_k C_k = -1``
same-spin Pauli on-top             ``sum_k C_k b_k = -\ell^3/(6\pi^2)``
opposite-spin hole charge ``0``    ``sum_k C_k = 0``
opposite-spin cusp ratio           ``sum_k C_k[b'_k-\kappa\lambda b_k]
                                    = \kappa n \lambda^4``
=================================  ==========================================

The same-spin rows contain **no density** -- with
:math:`\lambda_\sigma=\ell/k_{F\sigma}` one has
:math:`n_\sigma\lambda_\sigma^3=\ell^3/(6\pi^2)`.  Hence if the same-spin
coefficients depend only on scaling-invariant descriptors, the same-spin channel
obeys :math:`E_x[n_\gamma]=\gamma E_x[n]` **exactly**.

Energy
------
.. math::

    E_{\rm xc}
      = \tfrac12\sum_\sigma\int d\mathbf r\,\frac{n_\sigma}{\lambda_\sigma}
        \Big[\sum_k C_k^{\sigma\sigma}\mu_k
           + \chi_{\bar\sigma}\sum_k C_k^{\sigma\bar\sigma}\mu_k\Big].

No pair quadrature, no softened Coulomb kernel, no Hartree subtraction.

Guarantees, for every parameter value
-------------------------------------
#. hole charge, Pauli on-top and cusp ratio hold pointwise and exactly;
#. ``G(s,alpha)=0``  =>  ``E_xc = E_xc^{LSDA}`` exactly (uniform-gas limit);
#. size consistency, because nothing depends on a global electron count;
#. the local Lieb-Oxford bound ``e_xc >= 2.273 e_x^{LDA}`` when enabled;
#. exact spin-label symmetry, from a shared network evaluated in both spin
   orders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math

import torch
from torch import nn

from .constants import DEFAULT_EPS, PI
from .energy import vacuum_floor

# Fermi-hole shape in the scaled variable x = k_F u:
#
#   f(x) = 3 j_1(x)/x = 3(sin x - x cos x)/x^3,   s_F(x) = f(x)^2/(6 pi^2)
#
# With  int_0^inf j_l(x)^2 dx = pi/(2(2l+1))  and  int_0^inf j_l(x)^2/x dx =
# 1/(2 l(l+1)):
#     4 pi int x^2 s_F dx = 4 pi * 9 * (pi/6) / (6 pi^2) = 1        (unit charge)
#     4 pi int x   s_F dx = 4 pi * 9 * (1/4) / (6 pi^2)  = 3/(2 pi)
#             s_F(0)      = 1/(6 pi^2)
#            s_F'(0)      = 0,   since f(x)^2 = 1 - x^2/5 + O(x^4)
FERMI_ENERGY_MOMENT = 3.0 / (2.0 * PI)
FERMI_ON_TOP = 1.0 / (6.0 * PI**2)

#: Local Lieb-Oxford bound expressed as an enhancement over the spin-unpolarized
#: LDA exchange energy density.  The theorem is
#: ``E_xc[n] >= -C_LO int n^{4/3}``; Lieb and Oxford (1981) proved
#: ``C_LO = 1.68`` and Chan and Handy (1999) tightened it to ``C_LO = 1.6358``.
#: With ``e_x^{LDA} = -(3/4)(3/pi)^{1/3} n^{4/3} = -0.73856 n^{4/3}`` these give
#: ``F_xc <= 2.274`` and ``F_xc <= 2.215`` respectively.  We use the tighter,
#: still rigorous value.  Note that applying the bound *pointwise* is a
#: sufficient condition, strictly stronger than the integral theorem; this is
#: the same choice PBE and SCAN make.
LIEB_OXFORD_FACTOR = 2.215

#: Exponent of the p-norm soft minimum in the positivity step.  Larger is
#: closer to the hard step and less smooth; s never exceeds the hard step.
FEASIBLE_STEP_SHARPNESS = 8

#: Positivity nodes sit at ``x_m = R t_m^p``, ``t_m`` uniform on ``[0, 1]``.
CONSTRAINT_NODE_POWER = 2.5

#: Two same-spin channels and one opposite-spin channel.  A single
#: opposite-spin channel is exact: the local spherically-averaged pair
#: factor is identical for the two spin orders, because the partner
#: density cancels against the chi prefactor.  Carrying one channel
#: therefore makes pair symmetry exact rather than approximate.
_CHANNELS = ("uu", "dd", "os")

#: Enhancement of Slater exchange required to make a *hydrogenic* one-electron
#: density exact.  For ``n_{1s}^Z = (Z^3/pi)e^{-2Zr}``,
#:
#:     int n^{4/3} = (27 pi/64) pi^{-4/3} Z,
#:     e_x^Slater  = -(81/256) 6^{1/3} pi^{-2/3} Z,     E_x^exact = -5Z/16,
#:
#: so the ratio is the pure number ``(80/81) 6^{-1/3} pi^{2/3} = 1.16588``,
#: *independent of Z*.  Uniform coordinate scaling is what makes it universal:
#: ``n^Z(r) = Z^3 n^1(Zr)`` and both energies are linear in ``Z``.  Imposing it
#: therefore makes every hydrogenic one-electron density exact at once, not just
#: the hydrogen atom -- the same one-parameter move TPSS and SCAN make.
ONE_ELECTRON_ENHANCEMENT = (80.0 / 81.0) * 6.0 ** (-1.0 / 3.0) * PI ** (2.0 / 3.0)

#: Bathtub bound on the per-spin enhancement of a hole with -n <= h <= 0 and
#: unit charge: F <= (9 pi/2)^{2/3} 2 pi/(3 * 3) = 1.2993 against polarized
#: Slater.  The learned single-orbital enhancement is kept in
#: F_1 +- (F_max - F_1), i.e. [1.0325, 1.2993].
BATHTUB_ENHANCEMENT = (4.5 * PI) ** (2.0 / 3.0) / (3.0 * PI) / FERMI_ENERGY_MOMENT
SINGLE_ORBITAL_RANGE = BATHTUB_ENHANCEMENT - ONE_ELECTRON_ENHANCEMENT

#: The same-spin pair-factor unit ``n_sigma lambda_sigma^3 = ell^3/(6 pi^2)`` at
#: ``ell = 1``: ``gbar = 1 + (sum_k C_k B_k)/unit``.
SAME_SPIN_PAIR_UNIT = 1.0 / (6.0 * PI**2)

#: Powers t^j, t = s/(1 + s), j = 1..J, of the learned single-orbital
#: enhancement F(s) = F_1 + R sum_j w_j (t^j - m_j).
SINGLE_ORBITAL_POWERS = 4


def averaged_density_ratio(s_sigma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    r"""``<n_sigma>(r, u) / n_sigma(r) ~ sinh(z)/z``, ``z = 2 s_sigma x``, ``x = k_F u``.

    The density averaged over the sphere of radius ``u`` about ``r``, for the
    exponential tangent to ``n_sigma`` at ``r`` (decay ``|grad n|/n =
    2 s k_F``); shape ``s.shape + x.shape``.  Pair-density positivity is
    ``h >= -<n>``, i.e. ``gbar >= 1 - <n>/n``, which the local bound
    ``gbar >= 0`` replaces by ``<n> = n``: that excludes the exact hydrogen
    exchange hole wherever ``lap n > 0`` (68% of the electron).  The ratio is 1
    at ``s = 0``, so the uniform-gas limit is untouched, and ``s`` and ``x``
    are scale invariant.  ``z`` is capped at 50, where the bound is already
    ``-5e19`` (no constraint).
    """

    if torch.is_grad_enabled() and s_sigma.requires_grad:
        return _AveragedDensityRatio.apply(s_sigma, x)
    # no derivative wanted: skip forming it
    return _averaged_density_ratio_reference(s_sigma, x)


_RATIO_Z_CAP = 50.0
_RATIO_SERIES_BELOW = 1.0e-3


def _averaged_density_ratio_reference(s_sigma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The direct expression of :func:`averaged_density_ratio`, for autograd."""

    z = ((2.0 * s_sigma).unsqueeze(-1) * x).clamp(max=_RATIO_Z_CAP)
    small = z < _RATIO_SERIES_BELOW
    safe = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, 1.0 + z * z / 6.0, torch.sinh(safe) / safe)


class _AveragedDensityRatio(torch.autograd.Function):
    r"""``sinh(z)/z`` with its derivative formed alongside it.

    ``f = sinh z/z`` has ``f' = (cosh z - f)/z`` (``z/3`` on the series branch,
    zero where the cap binds), and ``dz/ds = 2x``.  Autograd through the direct
    expression re-evaluated every mask and both hyperbolic functions in the
    backward pass, which then cost twice the forward; here the first backward
    pass is one multiply-and-sum.  ``x`` is a constant grid and gets no
    gradient; second derivatives go through :func:`_second_order_by_reference`.
    """

    @staticmethod
    def forward(ctx, s_sigma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        two_x = 2.0 * x
        z = s_sigma.unsqueeze(-1) * two_x
        open_ = z < _RATIO_Z_CAP
        z = z.clamp_(max=_RATIO_Z_CAP)
        small = z < _RATIO_SERIES_BELOW
        safe = torch.where(small, torch.ones_like(z), z)
        ratio = torch.where(small, 1.0 + z * z / 6.0, torch.sinh(safe).div_(safe))
        slope = torch.where(small, z / 3.0, (torch.cosh(safe) - ratio).div_(safe))
        slope = torch.where(open_, slope, torch.zeros_like(slope)).mul_(two_x)
        ctx.save_for_backward(s_sigma, x, slope)
        return ratio

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        s_sigma, x, slope = ctx.saved_tensors
        return _AveragedDensityRatioVJP.apply(grad, s_sigma, x, slope), None


class _AveragedDensityRatioVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, s_sigma, x, slope):
        ctx.save_for_backward(grad, s_sigma, x)
        return (grad * slope).sum(dim=-1)

    @staticmethod
    def backward(ctx, cotangent):
        grad, s_sigma, x = ctx.saved_tensors
        d_grad, d_s, _ = _second_order_by_reference(
            _averaged_density_ratio_reference, (s_sigma, x), grad, (cotangent, None)
        )
        return d_grad, d_s, None, None


def hydrogenic_feature_means(powers: int = SINGLE_ORBITAL_POWERS) -> torch.Tensor:
    r"""``m_j = <t^j>``, Slater-weighted over any hydrogenic 1s density.

    For ``n = (Z^3/pi) e^{-2Zr}`` (one spin), ``s = Z/k_F`` depends on ``Zr``
    only, so the distribution of ``s`` under the weight ``n^{4/3}`` -- the
    polarized Slater energy density -- is the same for every ``Z``.  With
    ``y = 8Zr/3`` the weight is ``y^2 e^{-y}`` and ``s = (6 pi)^{-1/3} e^{y/4}``;
    Gauss-Laguerre quadrature of 160 nodes is exact to rounding here.
    """

    import numpy as np

    nodes, weights = np.polynomial.laguerre.laggauss(160)
    s = (6.0 * np.pi) ** (-1.0 / 3.0) * np.exp(nodes / 4.0)
    t = s / (1.0 + s)
    w = weights * nodes**2
    means = [float(np.sum(w * t**j) / np.sum(w)) for j in range(1, powers + 1)]
    return torch.tensor(means, dtype=torch.float64)


def gauss_legendre_coupling_constants(
    n_nodes: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Gauss-Legendre quadrature nodes and weights on ``[0, 1]``.

    Used for the adiabatic-connection average
    ``\bar P = \int_0^1 P_\lambda d\lambda \approx \sum_q w_q P_{\lambda_q}``
    and, here, for the coupling-averaged cusp target of
    :func:`coupling_averaged_cusp_ratio`.
    """

    if n_nodes == 1:
        nodes = torch.tensor([0.5], dtype=dtype, device=device)
        weights = torch.tensor([1.0], dtype=dtype, device=device)
    elif n_nodes == 2:
        nodes = torch.tensor(
            [0.2113248654051871, 0.7886751345948129], dtype=dtype, device=device
        )
        weights = torch.tensor([0.5, 0.5], dtype=dtype, device=device)
    elif n_nodes == 3:
        nodes = torch.tensor(
            [0.1127016653792583, 0.5, 0.8872983346207417], dtype=dtype, device=device
        )
        weights = torch.tensor(
            [0.2777777777777778, 0.4444444444444444, 0.2777777777777778],
            dtype=dtype,
            device=device,
        )
    elif n_nodes == 4:
        nodes = torch.tensor(
            [0.0694318442029737, 0.3300094782075719, 0.6699905217924281, 0.9305681557970262],
            dtype=dtype,
            device=device,
        )
        weights = torch.tensor(
            [0.1739274225687269, 0.3260725774312731, 0.3260725774312731, 0.1739274225687269],
            dtype=dtype,
            device=device,
        )
    else:
        raise ValueError("n_nodes must be one of 1, 2, 3, or 4")
    return nodes, weights


def _integer_power(x: torch.Tensor, exponent: int) -> torch.Tensor:
    """``x**exponent`` for a positive integer by repeated squaring.

    ``Tensor.pow`` with a non-special exponent takes the generic ``exp(k log x)``
    path, about six times the cost of a multiplication, and its backward pass
    evaluates a second power.  The soft minimum of the feasible step raised a
    ``[N, 48]`` tensor to the eighth power: in the exchange sub-model that was
    the single most expensive operation.
    """

    result = None
    base = x
    while exponent:
        if exponent & 1:
            result = base if result is None else result * base
        exponent >>= 1
        if exponent:
            base = base * base
    return result


def fermi_hole_shape_factor(x: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Return ``f(x) = 3 j_1(x)/x`` with a stable small-``x`` series."""

    x2 = x * x
    # The closed form cancels as x^3/3 - (rounding), so it loses digits as
    # eps/x^2; the series is used below x = 0.05, where its first omitted term,
    # x^8/1330560, is below 3e-17.  (An earlier version switched at 1e-3 and
    # clamped x^3 at eps = 1e-8, which returned f ~ 0.01 instead of 1 for
    # 1e-3 <= x < 2e-3.)
    small = x.abs() < 0.05
    series = 1.0 - x2 / 10.0 + x2 * x2 / 280.0 - x2 * x2 * x2 / 15120.0
    safe = torch.where(small, torch.ones_like(x), x)
    regular = 3.0 * (torch.sin(safe) - safe * torch.cos(safe)) / (safe * safe * safe)
    return torch.where(small, series, regular)


@dataclass(frozen=True)
class RadialHoleBasis:
    """Unit-charge radial basis with analytic energy, on-top and cusp moments."""

    energy_moment: torch.Tensor
    on_top: torch.Tensor
    on_top_slope: torch.Tensor
    kinds: tuple[str, ...]
    exponents: torch.Tensor

    @property
    def size(self) -> int:
        return int(self.energy_moment.shape[0])

    @property
    def on_top_curvature(self) -> torch.Tensor:
        r"""``B''_k(0)``, analytic for every family.

        ``fermi``: ``f^2 = 1 - x^2/5 + O(x^4)``, so ``-2/(5 \cdot 6\pi^2)``;
        ``gaussian``: ``-2\beta(\beta/\pi)^{3/2}``; ``shell_gaussian``: twice
        its normalization; ``slater``: ``\beta^5/(8\pi)``.
        """

        values = []
        for kind, beta in zip(self.kinds, self.exponents):
            if kind == "fermi":
                values.append(torch.full_like(beta, -2.0 / (5.0 * 6.0 * PI**2)))
            elif kind == "gaussian":
                values.append(-2.0 * beta * (beta / PI).pow(1.5))
            elif kind == "shell_gaussian":
                values.append(4.0 * beta.pow(2.5) / (3.0 * PI**1.5))
            elif kind == "slater":
                values.append(beta.pow(5) / (8.0 * PI))
            else:  # pragma: no cover - guarded by the constructor
                raise ValueError(f"unknown basis kind {kind!r}")
        return torch.stack(values)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate every basis function on ``x``; shape ``x.shape + (K,)``."""

        columns = []
        for kind, beta in zip(self.kinds, self.exponents):
            beta = beta.to(dtype=x.dtype, device=x.device)
            if kind == "fermi":
                columns.append(fermi_hole_shape_factor(x).pow(2) / (6.0 * PI**2))
            elif kind == "gaussian":
                columns.append((beta / PI).pow(1.5) * torch.exp(-beta * x.pow(2)))
            elif kind == "shell_gaussian":
                norm = 2.0 * beta.pow(2.5) / (3.0 * PI**1.5)
                columns.append(norm * x.pow(2) * torch.exp(-beta * x.pow(2)))
            elif kind == "slater":
                columns.append(beta.pow(3) / (8.0 * PI) * torch.exp(-beta * x))
            else:  # pragma: no cover - guarded by the constructor
                raise ValueError(f"unknown basis kind {kind!r}")
        return torch.stack(columns, dim=-1)


def make_radial_hole_basis(
    n_gaussian: int = 4,
    n_shell: int = 5,
    n_slater: int = 3,
    gaussian_range: tuple[float, float] = (0.15, 12.0),
    # Extended down from 0.15 to 0.02.  The shell family is the only source of
    # null-space directions -- elements with zero charge, zero on-top value and
    # zero cusp -- and how much energy moment such a direction can deliver
    # before the Pauli condition g(0)=0 makes it infeasible is governed by how
    # far its lobes sit from contact.  Measured as |d.mu|/max|d.B|:
    #   (0.15, 8.00) = 1.8   (0.15, 0.57) = 15.8   (0.02, 0.05) = 152.7
    # The old range simply had no element broad enough to carry the exchange
    # enhancement; a pair drawn from it capped F_x at 1.09 against the 1.166
    # the one-electron limit requires.
    shell_range: tuple[float, float] = (0.02, 8.0),
    slater_range: tuple[float, float] = (0.6, 6.0),
    dtype: torch.dtype | None = None,
) -> RadialHoleBasis:
    r"""Build the default unit-charge radial basis.

    ``fermi``
        :math:`s_F(x)=f(x)^2/(6\pi^2)`; :math:`\mu=3/(2\pi)`,
        :math:`B(0)=1/(6\pi^2)`, :math:`B'(0)=0`.  Coefficient ``-1`` with
        :math:`\lambda=1/k_{F\sigma}` reproduces spin-Slater exchange exactly.
    ``gaussian``
        :math:`\gamma_\beta=(\beta/\pi)^{3/2}e^{-\beta x^2}`;
        :math:`\mu=2\sqrt{\beta/\pi}`, :math:`B(0)=(\beta/\pi)^{3/2}`,
        :math:`B'(0)=0`.  Carries on-top weight (opposite-spin Coulomb hole).
    ``shell_gaussian``
        :math:`\eta_\beta=\frac{2\beta^{5/2}}{3\pi^{3/2}}x^2e^{-\beta x^2}`;
        :math:`\mu=\frac{4}{3\sqrt\pi}\sqrt\beta`, :math:`B(0)=B'(0)=0`.
        Reshapes the hole without touching the Pauli on-top value.
    ``slater``
        :math:`\xi_\beta=\frac{\beta^3}{8\pi}e^{-\beta x}`;
        :math:`\mu=\beta/2`, :math:`B(0)=\beta^3/(8\pi)`,
        :math:`B'(0)=-\beta^4/(8\pi)`.  The only family with a cusp at the
        origin, so it carries the electron-electron cusp condition.
    """

    if min(n_gaussian, n_shell, n_slater) < 1:
        raise ValueError("each basis family needs at least one exponent")
    if dtype is None:
        # These are analytic constants; there is never a reason to accumulate
        # them in single precision.  Consumers cast once, at registration.
        dtype = torch.float64

    def geometric(bounds: tuple[float, float], count: int) -> torch.Tensor:
        low, high = bounds
        if low <= 0.0 or high <= low:
            raise ValueError("basis exponent range must satisfy 0 < low < high")
        if count == 1:
            return torch.tensor([math.sqrt(low * high)], dtype=dtype)
        return torch.exp(torch.linspace(math.log(low), math.log(high), count, dtype=dtype))

    kinds: list[str] = ["fermi"]
    exponents: list[torch.Tensor] = [torch.zeros((), dtype=dtype)]
    energy: list[torch.Tensor] = [torch.tensor(FERMI_ENERGY_MOMENT, dtype=dtype)]
    on_top: list[torch.Tensor] = [torch.tensor(FERMI_ON_TOP, dtype=dtype)]
    slope: list[torch.Tensor] = [torch.zeros((), dtype=dtype)]

    for beta in geometric(gaussian_range, n_gaussian):
        kinds.append("gaussian")
        exponents.append(beta)
        energy.append(2.0 * torch.sqrt(beta / PI))
        on_top.append((beta / PI).pow(1.5))
        slope.append(torch.zeros((), dtype=dtype))
    for beta in geometric(shell_range, n_shell):
        kinds.append("shell_gaussian")
        exponents.append(beta)
        energy.append(4.0 / (3.0 * math.sqrt(PI)) * torch.sqrt(beta))
        on_top.append(torch.zeros((), dtype=dtype))
        slope.append(torch.zeros((), dtype=dtype))
    for beta in geometric(slater_range, n_slater):
        kinds.append("slater")
        exponents.append(beta)
        energy.append(0.5 * beta)
        on_top.append(beta.pow(3) / (8.0 * PI))
        slope.append(-beta.pow(4) / (8.0 * PI))

    return RadialHoleBasis(
        energy_moment=torch.stack(energy),
        on_top=torch.stack(on_top),
        on_top_slope=torch.stack(slope),
        kinds=tuple(kinds),
        exponents=torch.stack(exponents),
    )


# ----------------------------------------------------------------------
# exact affine / null-space projections
# ----------------------------------------------------------------------
def _gram_solve(constraint: torch.Tensor, residual: torch.Tensor, ridge: float) -> torch.Tensor:
    gram = constraint @ constraint.transpose(-1, -2)
    rank = gram.shape[-1]
    # One to three constraints per point is the only case the model uses.  A
    # batched LAPACK solve of N 2x2 systems costs about fifty times the closed
    # form below, in the forward pass and again in the backward; it was the
    # largest single item in the exchange sub-model.  The ridge enters exactly
    # as in the general branch, and the Gram matrix is symmetric positive
    # semi-definite, so with the ridge the determinant is strictly positive.
    if rank == 1:
        return residual / (gram[..., 0, 0] + ridge).unsqueeze(-1)
    if rank == 2:
        a = gram[..., 0, 0] + ridge
        b = gram[..., 0, 1]
        d = gram[..., 1, 1] + ridge
        r0, r1 = residual[..., 0], residual[..., 1]
        determinant = a * d - b * b
        return torch.stack([d * r0 - b * r1, a * r1 - b * r0], dim=-1) / determinant.unsqueeze(-1)
    if rank == 3:
        # symmetric 3x3 by its adjugate (the same-spin channel: charge, on-top
        # and contact slope)
        a = gram[..., 0, 0] + ridge
        b = gram[..., 0, 1]
        c = gram[..., 0, 2]
        d = gram[..., 1, 1] + ridge
        e = gram[..., 1, 2]
        f = gram[..., 2, 2] + ridge
        A = d * f - e * e
        B = c * e - b * f
        C = b * e - c * d
        D = a * f - c * c
        E = b * c - a * e
        F = a * d - b * b
        determinant = (a * A + b * B + c * C).unsqueeze(-1)
        r0, r1, r2 = residual[..., 0], residual[..., 1], residual[..., 2]
        return torch.stack(
            [A * r0 + B * r1 + C * r2, B * r0 + D * r1 + E * r2, C * r0 + E * r1 + F * r2],
            dim=-1,
        ) / determinant
    eye = torch.eye(rank, dtype=gram.dtype, device=gram.device)
    return torch.linalg.solve(gram + ridge * eye, residual.unsqueeze(-1)).squeeze(-1)


def project_onto_affine_constraints(
    coefficients: torch.Tensor,
    constraint: torch.Tensor,
    target: torch.Tensor,
    ridge: float = 1.0e-12,
) -> torch.Tensor:
    r"""Minimum-norm correction enforcing ``A C = t`` exactly.

    ``C = C_raw + A^T (A A^T)^{-1}(t - A C_raw)``.  Closed form, differentiable,
    and ``O(N R^2 K)`` with ``R = 2`` constraints here.
    """

    if constraint.shape[-1] != coefficients.shape[-1]:
        raise ValueError("constraint and coefficients must share the basis size")
    if target.shape != constraint.shape[:-1]:
        raise ValueError("target must have shape [..., n_constraints]")
    residual = target - torch.einsum("...rk,...k->...r", constraint, coefficients)
    multiplier = _gram_solve(constraint, residual, ridge)
    return coefficients + torch.einsum("...rk,...r->...k", constraint, multiplier)


def project_onto_constraint_null_space(
    vectors: torch.Tensor,
    constraint: torch.Tensor,
    ridge: float = 1.0e-12,
) -> torch.Tensor:
    r"""``Pi_0 v = v - A^T(AA^T)^{-1}Av`` so that ``A(Pi_0 v) = 0`` exactly.

    Adding ``Pi_0 v`` to a constraint-satisfying vector preserves every
    constraint, which is how the neural deviation is prevented from ever
    breaking a sum rule.
    """

    projected = torch.einsum("...rk,...k->...r", constraint, vectors)
    multiplier = _gram_solve(constraint, projected, ridge)
    return vectors - torch.einsum("...rk,...r->...k", constraint, multiplier)


# ----------------------------------------------------------------------
# dimensionless descriptors
# ----------------------------------------------------------------------
def nonnegative(value: torch.Tensor) -> torch.Tensor:
    r""":math:`\max(x,0)`, with the derivative of :math:`x` everywhere.

    For a quantity that is non-negative except for rounding, such as
    :math:`\alpha\ge0`, which :math:`\tau\ge\tau_W` makes exact.  Where a spin
    channel holds one orbital :math:`\alpha=0`, and rounding puts about half of
    the grid points below it.  A plain clamp dropped the derivative at those
    points.  The occupied orbital does not notice, since :math:`\alpha` stays zero
    whatever that orbital does, but the virtual levels do: those of He and
    H\ :sub:`2` came out 0.01 to 0.03 Eh below r\ :sup:`2`\ SCAN's.
    """

    return torch.where(value > 0.0, value, value - value.detach())


def semilocal_invariants(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
) -> dict[str, torch.Tensor]:
    r"""Dimensionless meta-GGA invariants, exactly covariant under scaling.

    Under :math:`n_\gamma(\mathbf r)=\gamma^3n(\gamma\mathbf r)` the reduced
    gradient :math:`s`, the iso-orbital indicator :math:`\alpha` and the
    polarization :math:`\zeta` are invariant, while :math:`r_s\to r_s/\gamma`.
    Consumers that must respect exact uniform coordinate scaling of exchange
    use :math:`(s_\sigma,\alpha_\sigma)` only; :math:`r_s` is reserved for
    correlation.

    With :math:`k_F=(3\pi^2n)^{1/3}`, :math:`k_{F\sigma}=(6\pi^2n_\sigma)^{1/3}`,
    :math:`\tau_{\rm unif}=\tfrac3{10}(3\pi^2)^{2/3}n^{5/3}d_s(\zeta)`,
    :math:`d_s=\tfrac12[(1+\zeta)^{5/3}+(1-\zeta)^{5/3}]` and
    :math:`\tau_{\rm unif}^\sigma=\tfrac3{10}(6\pi^2)^{2/3}n_\sigma^{5/3}`,

    .. math::

        s=\frac{|\nabla n|}{2k_Fn},\qquad
        \alpha=\frac{\tau}{\tau_{\rm unif}}-\frac53\frac{s^2}{d_s},\qquad
        s_\sigma=\frac{|\nabla n_\sigma|}{2k_{F\sigma}n_\sigma},\qquad
        \alpha_\sigma=\frac{\tau_\sigma}{\tau^\sigma_{\rm unif}}-\frac53s_\sigma^2 .

    The forms for :math:`\alpha` are exact rewritings of
    :math:`(\tau-\tau_W)/\tau_{\rm unif}`, since
    :math:`\tau_W/\tau_{\rm unif}=\tfrac53s^2/d_s` identically.

    They are evaluated from quantities per electron, the decay rate
    :math:`b=|\nabla n|/n` and :math:`\tau/n`:

    .. math::

        s=\frac{b}{2(3\pi^2)^{1/3}}\,n^{-1/3},\qquad
        \alpha=\frac{\tau/n-b^2/8}{\tfrac3{10}(3\pi^2)^{2/3}d_s}\,n^{-2/3},

    and likewise per spin.  Both stay of ordinary size in a density tail, so no
    intermediate quantity leaves the float32 range.  Dividing by
    :math:`\tau_{\rm unif}\propto n^{5/3}` in one step does not have this
    property: its derivative contains :math:`(\tau/\tau_{\rm unif})/\tau_{\rm unif}`,
    which overflows float32 below :math:`n\approx10^{-17}`, although
    :math:`\partial\alpha/\partial n` itself does not.  The potential was then
    not finite there, and a float32 SCF of water stopped at its first Fock
    matrix.

    Every ratio is evaluated on the true densities wherever they exceed the
    vacuum floor of :func:`vacuum_floor`, and below it the invariants take their
    uniform-gas values :math:`s=0`, :math:`\alpha=1`, which switch every learned
    term off; the energy there is zero anyway.  An earlier version clamped the
    densities, :math:`\tau` and :math:`\tau_{\rm unif}` at :math:`10^{-7}`.
    Those are absolute scales, so the invariants were wrong wherever
    :math:`\tau_{\rm unif}<10^{-7}` -- below :math:`n\approx10^{-5}`, across every
    molecular tail -- and uniform scaling held only to :math:`4\times10^{-5}`.
    In the tail of a one-electron density they made :math:`\alpha` tend to one
    instead of zero, which reopened the network there and made the
    one-electron energy depend on the parameters.

    Precision.  In a one-orbital tail :math:`\alpha` is a difference of two
    equal quantities of size :math:`\tau/\tau_{\rm unif}\propto n^{-2/3}`, so in
    any algebraic form its absolute rounding error is about
    :math:`\epsilon_{\rm mach}\tau/\tau_{\rm unif}`.  Measured on exponential
    one-orbital tails with decay rates 1 to 3: in float64 below
    :math:`2\times10^{-13}` for :math:`n>10^{-5}` and :math:`10^{-6}` for
    :math:`n>10^{-15}`, and of order one only near :math:`n\sim10^{-24}`, where
    the energy density is below :math:`10^{-31}`; in float32 below
    :math:`10^{-4}` for :math:`n>10^{-5}`, and of order one from
    :math:`n\sim10^{-11}`, where the energy density is below :math:`10^{-14}`.

    The returned ``rho``, ``rho_up``, ``rho_down`` and the Fermi wavevectors are
    floored at the vacuum floor, so a consumer may divide by them.
    """

    floor = vacuum_floor(rho_up.dtype)
    total = rho_up + rho_down
    occupied = total > floor
    occupied_up, occupied_down = rho_up > floor, rho_down > floor
    rho = torch.where(occupied, total, torch.full_like(total, floor))
    up = torch.where(occupied_up, rho_up, torch.full_like(rho_up, floor))
    down = torch.where(occupied_down, rho_down, torch.full_like(rho_down, floor))
    zeta = torch.where(occupied, (rho_up - rho_down) / rho, torch.zeros_like(rho))
    zeta = zeta.clamp(min=-1.0, max=1.0)

    # One cube root per density; every other fractional power is a product of
    # it or of its reciprocal.  A fractional pow costs about six multiplications
    # on the CPU, in the forward pass and again in the backward, and this
    # function ran eighteen of them per point.  All three densities are floored
    # above zero here, so the cube roots and their derivatives are finite.
    cbrt = rho.pow(1.0 / 3.0)
    cbrt_up = up.pow(1.0 / 3.0)
    cbrt_down = down.pow(1.0 / 3.0)

    inverse_cbrt = 1.0 / cbrt
    decay = torch.linalg.norm(grad_rho_up + grad_rho_down, dim=-1) / rho    # |grad n| / n
    s = torch.where(
        occupied, 0.5 / (3.0 * PI**2) ** (1.0 / 3.0) * decay * inverse_cbrt, torch.zeros_like(rho)
    )
    # (1 +- zeta) reaches zero for a fully polarized point, where only the
    # direct power has the finite derivative; keep it.
    d_s = 0.5 * ((1.0 + zeta).pow(5.0 / 3.0) + (1.0 - zeta).pow(5.0 / 3.0))
    alpha = nonnegative(torch.where(
        occupied,
        ((tau_up + tau_down) / rho - 0.125 * decay * decay)
        * inverse_cbrt * inverse_cbrt / (0.3 * (3.0 * PI**2) ** (2.0 / 3.0) * d_s),
        torch.ones_like(rho),
    ))

    spin = {}
    for name, raw_grad, tau, density, cbrt_sigma, present in (
        ("up", grad_rho_up, tau_up, up, cbrt_up, occupied_up),
        ("down", grad_rho_down, tau_down, down, cbrt_down, occupied_down),
    ):
        # Exchange is diagonal in spin, so a same-spin channel may only see its
        # own spin's variables; using the total-density invariants there breaks
        # the Oliver-Perdew relation.  alpha_sigma = 1 for a uniform density and
        # 0 wherever the channel holds a single orbital -- a one-electron system
        # and each channel of a two-electron singlet alike.
        inverse_sigma = 1.0 / cbrt_sigma
        decay_sigma = torch.linalg.norm(raw_grad, dim=-1) / density
        spin[f"s_{name}"] = torch.where(
            present,
            0.5 / (6.0 * PI**2) ** (1.0 / 3.0) * decay_sigma * inverse_sigma,
            torch.zeros_like(density),
        )
        spin[f"alpha_{name}"] = nonnegative(torch.where(
            present,
            (tau / density - 0.125 * decay_sigma * decay_sigma)
            * inverse_sigma * inverse_sigma / (0.3 * (6.0 * PI**2) ** (2.0 / 3.0)),
            torch.ones_like(density),
        ))
    return {
        **spin,
        "rho": rho,
        "rho_up": up,
        "rho_down": down,
        "zeta": zeta,
        "d_s": d_s,
        "rs": (3.0 / (4.0 * PI)) ** (1.0 / 3.0) * inverse_cbrt,
        "s": s,
        "alpha": alpha,
        "kf_up": (6.0 * PI**2) ** (1.0 / 3.0) * cbrt_up,
        "kf_down": (6.0 * PI**2) ** (1.0 / 3.0) * cbrt_down,
    }


def one_electron_indicator(
    invariants: dict[str, torch.Tensor],
    alpha_width: float = 0.30,
    polarization_width: float = 0.30,
) -> torch.Tensor:
    r"""Smooth indicator of a one-electron region, in ``[0, 1]``.

    Two facts must hold together.  The kinetic energy density must be von
    Weizsaecker, ``alpha = (tau - tau_W)/tau_unif = 0``, so that a single
    orbital is occupied; and the polarization must be complete, ``|zeta| = 1``,
    so that orbital holds one electron rather than two:

    .. math::

        \theta_1=\exp\!\left[-(\alpha/a_1)^2\right]
                 \exp\!\left[-((1-\zeta^2)/b_1)^2\right].

    Both factors are needed.  A two-electron singlet also has ``alpha = 0`` but
    ``zeta = 0``, and it has genuine correlation; a spin-polarized many-electron
    region has ``|zeta| = 1`` but ``alpha != 0``.
    """

    alpha = invariants["alpha"]
    zeta = invariants["zeta"]
    # 1 - zeta^2 rather than 1 - |zeta|: both vanish only at |zeta| = 1, but
    # |zeta| has a cusp at zeta = 0, where every closed shell sits, and it put
    # a 4e-4 relative jump into v_xc there.
    return torch.exp(-(alpha / alpha_width).pow(2)) * torch.exp(
        -((1.0 - zeta.pow(2)) / polarization_width).pow(2)
    )


def inhomogeneity_gate(invariants: dict[str, torch.Tensor], scale: float = 4.0) -> torch.Tensor:
    r"""``G = 1 - exp[-c(s^2+(alpha-1)^2)]``; exactly zero for the UEG.

    ``G`` is dimensionless and scaling invariant, so gating any neural deviation
    by ``G`` removes it from the uniform-gas limit without disturbing the
    exchange scaling relation.
    """

    measure = invariants["s"].pow(2) + (invariants["alpha"] - 1.0).pow(2)
    return torch.clamp(1.0 - torch.exp(-scale * measure), min=0.0, max=1.0)


def bounded_scaling_features(
    invariants: dict[str, torch.Tensor],
    swap: bool = False,
    feature_map: str = "mobius",
) -> torch.Tensor:
    r"""Scaling-*invariant* bounded descriptors, shape ``[..., 5]``.

    Every entry lies in ``[-1,1]``, so the first network layer is well
    conditioned without any dataset-dependent standardization.  ``swap``
    returns the spin-exchanged vector, which is what makes the shared-network
    average exactly spin-label symmetric.
    """

    s2 = invariants["s"].pow(2)
    alpha = invariants["alpha"]
    su2 = invariants["s_up"].pow(2)
    sd2 = invariants["s_down"].pow(2)
    first, second = (sd2, su2) if swap else (su2, sd2)
    zeta = -invariants["zeta"] if swap else invariants["zeta"]
    if feature_map == "log":
        # log(1 + s^2) rather than s^2/(1 + s^2).
        #
        # The Moebius map is bounded, which is convenient, but it saturates:
        # its derivative is 2s/(1+s^2)^2, which is 1.5e-2 at s = 5 and 2.0e-3 at
        # s = 10, so a network cannot distinguish s = 10 from s = 20.  Molecular
        # density tails routinely reach s > 5, and that is exactly where the
        # exchange enhancement has to do its work.  The logarithm has derivative
        # 2s/(1+s^2), a hundredfold larger at s = 10, and still grows only as
        # 2 log s so the input stays well scaled.  Skala log-transforms its
        # inputs for the same reason.
        #
        # Both maps are functions of s^2 and alpha alone, so uniform coordinate
        # scaling invariance -- the property this branch exists to protect -- is
        # untouched either way.
        return torch.stack(
            [
                torch.log1p(s2),
                (1.0 - alpha) / (1.0 + alpha),
                zeta,
                torch.log1p(first),
                torch.log1p(second),
            ],
            dim=-1,
        )
    return torch.stack(
        [
            s2 / (1.0 + s2),
            (1.0 - alpha) / (1.0 + alpha),
            zeta,
            first / (1.0 + first),
            second / (1.0 + second),
        ],
        dim=-1,
    )


def same_spin_features(
    invariants: dict[str, torch.Tensor],
    order: str = "up",
    feature_map: str = "mobius",
) -> torch.Tensor:
    r"""Features for a same-spin channel, from that spin **only**.

    The exchange hole is diagonal in spin,
    :math:`h_x^{\sigma\sigma'}=\delta_{\sigma\sigma'}h_x^{\sigma\sigma}`, so the
    exchange energy decomposes exactly,

    .. math::  E_x[n_\uparrow,n_\downarrow]=\sum_\sigma E_x^\sigma[n_\sigma],

    with each term a functional of one spin alone.  That decomposition *is* the
    Oliver--Perdew spin-scaling relation
    :math:`E_x[n_\uparrow,n_\downarrow]=\tfrac12(E_x[2n_\uparrow]+E_x[2n_\downarrow])`.

    :func:`bounded_scaling_features` cannot be used here: its :math:`s`,
    :math:`\alpha` and :math:`\zeta` are all built from the *total* density, so
    the up-channel coefficients depend on the down density and the sum does not
    decompose.  Measured, that broke the relation by :math:`2\times10^{-3}` at
    zero parameters and by order unity once the network was active.

    Only two invariants remain, and both are scaling invariant, so exact uniform
    coordinate scaling of exchange is preserved exactly as before.
    """

    if order not in {"up", "down"}:
        raise ValueError("order must be 'up' or 'down'")
    reduced = invariants[f"s_{order}"].pow(2)
    alpha = invariants[f"alpha_{order}"]
    gradient = torch.log1p(reduced) if feature_map == "log" else reduced / (1.0 + reduced)
    return torch.stack([gradient, (1.0 - alpha) / (1.0 + alpha)], dim=-1)


def same_spin_gate(
    invariants: dict[str, torch.Tensor], order: str = "up", scale: float = 4.0
) -> torch.Tensor:
    r"""Spin-resolved inhomogeneity gate, ``1 - exp[-c(s_sigma^2+(alpha_sigma-1)^2)]``.

    The blend of Eq. ``uniform_blend`` is
    :math:`e=G\,e_{\rm hole}+(1-G)e_{\rm anchor}`.  Even when both the hole and
    the anchor decompose over spin, a gate built from the *total* density does
    not, so the blend itself would break spin scaling.  This is the same
    quantity as :func:`inhomogeneity_gate` with the spin-resolved invariants
    substituted, and it vanishes for a uniform density exactly as that one does.
    """

    if order not in {"up", "down"}:
        raise ValueError("order must be 'up' or 'down'")
    measure = (
        invariants[f"s_{order}"].pow(2) + (invariants[f"alpha_{order}"] - 1.0).pow(2)
    )
    return torch.clamp(1.0 - torch.exp(-scale * measure), min=0.0, max=1.0)


def same_spin_one_electron_indicator(
    invariants: dict[str, torch.Tensor], order: str = "up", alpha_width: float = 0.30
) -> torch.Tensor:
    r"""Indicator that this spin channel holds a single orbital.

    .. math::  \theta_1^\sigma=\exp\!\left[-(\alpha_\sigma/a_1)^2\right].

    No polarization factor is needed or wanted.  :math:`\alpha_\sigma=0` says
    the *channel* is single-orbital, which is the condition the exchange of that
    channel actually depends on; it is satisfied by a one-electron system and by
    each channel of a two-electron singlet alike, and both are cases where the
    exchange energy of the channel is known exactly.
    """

    if order not in {"up", "down"}:
        raise ValueError("order must be 'up' or 'down'")
    if alpha_width <= 0.0:
        raise ValueError("alpha_width must be positive")
    return torch.exp(-(invariants[f"alpha_{order}"] / alpha_width).pow(2))


def bounded_correlation_features(
    invariants: dict[str, torch.Tensor],
    swap: bool = False,
    feature_map: str = "mobius",
) -> torch.Tensor:
    r"""Scaling features plus the bounded density scale ``r_s/(1+r_s)``.

    Correlation must break uniform scaling -- that is physics, not a defect --
    so the density scale enters here and only here.
    """

    rs = invariants["rs"]
    density_scale = (
        torch.log1p(rs) if feature_map == "log" else rs / (1.0 + rs)
    )
    return torch.cat(
        [
            bounded_scaling_features(invariants, swap=swap, feature_map=feature_map),
            density_scale.unsqueeze(-1),
        ],
        dim=-1,
    )


def coupling_averaged_cusp_ratio(
    invariants: dict[str, torch.Tensor],
    lambda_nodes: torch.Tensor,
    lambda_weights: torch.Tensor,
    on_top: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""``kappa = [sum_q w_q lambda_q g_q(0)]/[sum_q w_q g_q(0)]``.

    Kato's cusp condition holds at every coupling strength,
    ``dg_lambda/du|_0 = lambda g_lambda(0)``, so the coupling-*averaged* pair
    factor obeys ``d\bar g/du|_0 = sum_q w_q lambda_q g_{lambda_q}(0)``, which is
    **not** ``\bar g(0)``.  Imposing the ratio ``kappa`` instead of an absolute
    slope keeps the constraint linear in ``C`` while leaving the on-top value
    ``\bar g(0)`` free to be learned -- the on-top pair density is the single
    most important correlation degree of freedom and must not be frozen to a
    no-data prior.

    ``g_lambda(0) = 1 - lambda(1-g_*)`` with ``g_* = 1/(1+r_s)`` is the same
    analytic, QMC-free prior used elsewhere in this package.
    """

    rs = invariants["rs"]
    g_star = torch.reciprocal(1.0 + rs) if on_top is None else on_top
    view = (-1,) + (1,) * rs.ndim
    lam = lambda_nodes.to(dtype=rs.dtype, device=rs.device).view(view)
    weight = lambda_weights.to(dtype=rs.dtype, device=rs.device).view(view)
    g0 = 1.0 - lam * (1.0 - g_star.unsqueeze(0))
    numerator = torch.sum(weight * lam * g0, dim=0)
    denominator = torch.clamp(torch.sum(weight * g0, dim=0), min=DEFAULT_EPS)
    return numerator / denominator


def basis_fourier_transform(
    basis: "RadialHoleBasis", q: torch.Tensor
) -> torch.Tensor:
    r"""Analytic Fourier transform of each basis element, shape ``[..., K]``.

    For a radial function the three-dimensional transform is

    .. math::

        \hat B(q)=\frac{4\pi}{q}\int_0^\infty u\,B(u)\sin(qu)\,\mathrm du ,

    and every element of the default basis has this in closed form.

    ``gaussian`` :math:`\gamma_\beta=(\beta/\pi)^{3/2}e^{-\beta x^2}`
        :math:`\hat\gamma=e^{-q^2/4\beta}`.
    ``shell_gaussian`` :math:`\eta_\beta\propto x^2e^{-\beta x^2}`
        Writing :math:`\eta_\beta=-A\,\partial_\beta e^{-\beta x^2}` and using
        :math:`\mathcal F[e^{-\beta x^2}]=(\pi/\beta)^{3/2}e^{-q^2/4\beta}`,

        .. math::  \hat\eta = e^{-q^2/4\beta}\left[1-\frac{q^2}{6\beta}\right].

    ``slater`` :math:`\xi_\beta=(\beta^3/8\pi)e^{-\beta x}`
        :math:`\hat\xi=\beta^4/(\beta^2+q^2)^2`.
    ``fermi``
        The uniform-gas exchange structure factor,
        :math:`S_x=\tfrac34 q-\tfrac1{16}q^3` for :math:`q\le2` and
        :math:`1` beyond, with :math:`\hat s_F=1-S_x`.

    Every element gives :math:`\hat B(0)=1`, which is the unit-charge
    normalization.  Verified against brute-force quadrature of the defining
    integral to :math:`5\times10^{-7}` for the Fermi element -- whose algebraic
    tail makes it the hardest to integrate -- and to :math:`10^{-14}` for the
    rest.
    """

    q = q.unsqueeze(-1)
    beta = basis.exponents.to(dtype=q.dtype, device=q.device)
    safe = torch.where(beta > 0.0, beta, torch.ones_like(beta))
    gaussian = torch.exp(-q.pow(2) / (4.0 * safe))
    shell = gaussian * (1.0 - q.pow(2) / (6.0 * safe))
    slater = safe.pow(4) / (safe.pow(2) + q.pow(2)).pow(2)
    fermi = torch.where(
        q <= 2.0, 1.0 - 0.75 * q + q.pow(3) / 16.0, torch.zeros_like(q)
    ).expand_as(gaussian)
    out = torch.zeros_like(gaussian)
    for index, kind in enumerate(basis.kinds):
        column = {
            "fermi": fermi,
            "gaussian": gaussian,
            "shell_gaussian": shell,
            "slater": slater,
        }[kind]
        out[..., index] = column[..., index]
    return out


def structure_factor_residual(
    coefficients: torch.Tensor, basis_fourier: torch.Tensor
) -> torch.Tensor:
    r"""Return :math:`\hat h(q)+1`, which N-representability requires to be
    non-negative.

    The static structure factor of a homogeneous system is
    :math:`S(q)=1+\hat h_{\rm xc}(q)`, and :math:`S(q)\ge0` for any
    N-representable pair density.  With the hole expanded in the unit-charge
    basis, :math:`\hat h(q)=\sum_kC_k\hat B_k(q)`, so the condition

    .. math::  \sum_k C_k\hat B_k(q)\ \ge\ -1 \qquad\text{for every }q

    is linear in the coefficients.  It is nonetheless **not imposed**, and the
    reason is a scoping error worth recording.

    :math:`S(q)\ge0` is exact for a *homogeneous* system, where
    :math:`h(u)=n[g(u)-1]` is the entire pair correlation.  The object here is
    the spherically averaged hole at a fixed :math:`\mathbf r`, which is a
    partial trace of the pair density of an *inhomogeneous* system.
    N-representability constrains the full two-point operator, and it does not
    follow that the radial transform of that partial trace must exceed
    :math:`-1`.

    Measured: at a uniform density, where the condition *is* exact, the model
    satisfies it to machine precision (:math:`+0.0000` at every :math:`r_s` and
    every parameter draw), and the pure exchange hole reproduces the analytic
    :math:`S_x=\tfrac34q-\tfrac1{16}q^3` exactly.  Violations appear only on
    inhomogeneous densities -- precisely where the condition is not required.
    Imposing it there would over-constrain, in the same way that imposing a
    GGA-strength exchange enhancement without its correlation partner did.

    The rigorous pointwise condition already imposed, :math:`g(\mathbf r,u)\ge0`
    from non-negativity of the pair density, is the correct one.  This function
    is therefore a **diagnostic**: it makes the model structure factor
    inspectable, and may serve as a bounded descriptor, but it is not a
    constraint.

    ``basis_fourier`` has shape ``[M, K]`` and ``coefficients`` ``[..., K]``;
    the result is ``[..., M]``.
    """

    return 1.0 + torch.einsum("mk,...k->...m", basis_fourier, coefficients)


def smooth_lieb_oxford_bound(
    energy_density: torch.Tensor,
    rho: torch.Tensor,
    factor: float = LIEB_OXFORD_FACTOR,
    onset: float = 1.8,
    lower_onset: float = 0.2,
) -> torch.Tensor:
    r"""Two-sided ``C^1`` cap on the XC enhancement factor.

    With ``e_x^{\rm LDA}(n) = -\frac34(3/\pi)^{1/3}n^{4/3} < 0`` and
    ``F = e_{\rm xc}/e_x^{\rm LDA}``, the two bounds are

    upper
        ``F \le`` ``factor`` -- the local Lieb-Oxford bound.
    lower
        ``F \ge 0``, i.e. ``e_{\rm xc} \le 0``.  The exchange hole is
        non-positive everywhere, so the exchange energy density is non-positive
        pointwise; correlation cannot change its sign in any physical system.
        Like the pointwise use of Lieb-Oxford this is a *sufficient* condition,
        stronger than the corresponding statement about the integral, and it is
        imposed for the same reason: it costs nothing and it excludes a region
        of parameter space that is certainly unphysical.

    Both caps are the identity in the physically relevant window
    ``[lower_onset, onset]`` and are continuously differentiable at the joins,
    because ``\tanh'(0) = 1`` and ``\exp(0) = 1``:

    .. math::

        F \mapsto \begin{cases}
          F_{\rm lo}\,e^{(F-F_{\rm lo})/F_{\rm lo}}, & F < F_{\rm lo},\\
          F, & F_{\rm lo}\le F\le F_0,\\
          F_0 + (F_{\max}-F_0)\tanh\frac{F-F_0}{F_{\max}-F_0}, & F > F_0 .
        \end{cases}

    The lower branch is strictly positive for every input, so ``e_xc \le 0``
    holds for any coefficient vector whatsoever.
    """

    from .energy import screened_power

    if not 0.0 < lower_onset < onset < factor:
        raise ValueError("require 0 < lower_onset < onset < factor")
    # The reference must vanish in vacuum.  Using `clamp(rho, min=eps)` here
    # reintroduces exactly the artefact that `screened_power` exists to remove:
    # the lower branch of the cap maps F = 0 to F_lo/e ~ 0.074, so an empty cell
    # acquires an energy density 0.074 * e_x^LDA(eps) != 0.  Multiplied by the
    # far-tail quadrature weights of an unbounded radial grid (up to 1e10 a_0^3)
    # that summed to -19 Ha for a hydrogen atom.
    lda = -0.75 * (3.0 / PI) ** (1.0 / 3.0) * screened_power(rho, 4.0 / 3.0)
    # F = e / e_x^LDA wherever the reference is non-zero.  An earlier version
    # divided by max(|e_x^LDA|, 1e-7): an absolute floor that is reached below
    # n ~ 1e-5, so across every molecular tail F was underestimated by orders of
    # magnitude, fell below lower_onset, and the cap REPLACED the exchange
    # energy density there by ~0.074 e_x^LDA.  Where the reference vanishes the
    # output does too, whatever F is set to.
    occupied = lda < 0.0
    safe = torch.where(occupied, lda, -torch.ones_like(lda))
    enhancement = torch.where(occupied, energy_density / safe, torch.ones_like(lda))
    span = factor - onset
    capped_above = onset + span * torch.tanh((enhancement - onset) / span)
    # exp is evaluated on a clamped argument so the unused branch cannot overflow
    below = torch.clamp((enhancement - lower_onset) / lower_onset, max=0.0)
    capped_below = lower_onset * torch.exp(below)
    bounded = torch.where(
        enhancement > onset,
        capped_above,
        torch.where(enhancement < lower_onset, capped_below, enhancement),
    )
    return bounded * lda


class SingleOrbitalExchange(nn.Module):
    r"""The exchange enhancement where a spin channel holds one orbital.

    At ``alpha_sigma = 0`` the only scale-invariant variable of one spin channel
    is ``s_sigma``, and only one exact condition constrains the enhancement
    there: every hydrogenic density must be exact.  Their ``s``-distribution is
    ``Z``-independent, so that is ONE linear condition on ``F(s)``, imposed by
    subtracting the hydrogenic means ``m_j``:

    .. math::

        F(s) = F_1 + R\sum_{j=1}^{J} w_j\,(t^j - m_j),\qquad
        t = \frac{s}{1+s},\quad w_j = \frac{\tanh c_j}{J}.

    ``|F - F_1| <= R = 0.1334`` for any parameters, which keeps ``F`` below the
    bathtub bound 1.2993; zero-initialized ``c`` gives ``F = F_1``.  ``F``
    depends on ``s_sigma`` alone, so exchange uniform and spin scaling hold.
    """

    def __init__(self, powers: int = SINGLE_ORBITAL_POWERS) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(powers))
        self.register_buffer(
            "means", hydrogenic_feature_means(powers).to(self.coefficients.dtype)
        )

    def _apply(self, fn, recurse: bool = True):
        module = super()._apply(fn, recurse)
        # exact float64 constants, recast rather than widened (see the analytic
        # buffers of LocalRadialHoleTransport)
        module.means = hydrogenic_feature_means(len(module.coefficients)).to(
            dtype=module.coefficients.dtype, device=module.coefficients.device
        )
        return module

    def forward(self, s_sigma: torch.Tensor) -> torch.Tensor:
        t = s_sigma / (1.0 + s_sigma)
        powers = torch.stack([t.pow(j) for j in range(1, len(self.coefficients) + 1)], dim=-1)
        weights = torch.tanh(self.coefficients) / len(self.coefficients)
        return ONE_ELECTRON_ENHANCEMENT + SINGLE_ORBITAL_RANGE * (
            (powers - self.means) @ weights
        )


@dataclass(frozen=True)
class RadialHoleResult:
    """Outputs and constraint diagnostics of the local radial-hole functional.

    ``coefficients`` is ordered ``(uu, dd, os)``: the two same-spin channels and
    the single opposite-spin channel.
    """

    xc_energy: torch.Tensor
    xc_energy_density: torch.Tensor
    baseline_xc_energy: torch.Tensor
    coefficients: torch.Tensor
    #: ``[N, 3]`` -- the raw dimensionless scale factors
    #: ``(ell_up, ell_down, ell_os)``, i.e. ``lambda_sigma k_{F sigma}``.  These
    #: are what the network actually emits, bounded to
    #: ``[exp(-L_max), exp(+L_max)]``; :meth:`LocalRadialHoleTransport.scale_saturation`
    #: measures how close they sit to those bounds.
    scale_factor: torch.Tensor
    #: ``[N, 3]`` -- the three length scales ``(lambda_up, lambda_down,
    #: lambda_os)``.  See :attr:`correction_length_scale` for what these
    #: actually control; the name ``hole_scale`` is kept only for
    #: compatibility and is misleading for the same-spin entries.
    hole_scale: torch.Tensor
    inhomogeneity_gate: torch.Tensor
    hole_charge: torch.Tensor
    same_spin_on_top: torch.Tensor
    opposite_spin_pair_factor: torch.Tensor
    cusp_residual: torch.Tensor
    feasible_step: torch.Tensor
    #: Evaluates :attr:`min_pair_factor`; see there.
    min_pair_factor_fn: object = field(default=None, repr=False, compare=False)

    @functools.cached_property
    def min_pair_factor(self) -> torch.Tensor:
        r"""Minimum over the nodes of the positivity margin: the pair factor for
        the opposite-spin channel, and ``gbar - (1 - <n>/n)`` for the same-spin
        ones (the pair factor itself where ``s_sigma = 0``).  Non-negative by
        construction.

        Recomputed from the final coefficients, independently of the step that
        enforces it, so it is a genuine check.  It is evaluated on first access
        and without gradients: it is a diagnostic, and building it on every call
        (two ``sinh`` and two contractions over all nodes) was paid in every SCF
        step, where no one reads it.
        """

        return self.min_pair_factor_fn()

    @property
    def correction_length_scale(self) -> torch.Tensor:
        r"""The same thing as :attr:`hole_scale`, under its accurate name.

        For the **same-spin** channels ``lambda_sigma = ell/k_{F sigma}`` does
        *not* set the width of the hole.  The analytic prior is written as
        ``gbar = 1 - f(ell x)^2`` in the reduced variable ``x = u/lambda``, so
        the argument is ``ell x = ell (u k_F/ell) = k_F u`` and **``ell``
        cancels identically**: the prior is the same function of the physical
        separation ``u``, and carries the same energy, for every ``ell``.
        Verified numerically -- the energy moment agrees to ten decimals across
        a factor of ten in ``ell``.

        What ``ell`` actually sets is the length scale on which the *learned
        correction* lives.  The width of the total hole remains a genuine
        degree of freedom, expressed through the correction, which can move
        weight from small to large ``u`` at fixed charge and fixed on-top
        value.  Nothing is lost; but ``ell`` cannot be used to calibrate an
        energy, because in a one-electron region the correction is gated off
        and only the ``ell``-independent prior survives.

        The **opposite-spin** entry is different and genuinely physical: its
        cusp target ``kappa n lambda_os^4`` carries the density explicitly, so
        ``lambda_os`` is a real correlation length rather than a coordinate
        label.

        This distinction is recorded because it has already prompted two
        attempts to calibrate ``ell`` as though it were the hole width.
        """

        return self.hole_scale




def _second_order_by_reference(reference, inputs, grad, cotangents):
    r"""Second-order terms of a vector-Jacobian product, from autograd on the
    reference expression.

    ``reference(*inputs)`` is the function; the VJP ``v -> J^T v`` at ``grad``
    was evaluated in closed form.  Its own derivatives -- with respect to the
    inputs (a Hessian-vector product) and to ``grad`` (a Jacobian-vector
    product) -- are needed only by second-order objectives such as the
    coupling-constant curve penalty, so they are recomputed exactly, and
    slowly, through the reference.
    """

    with torch.enable_grad():
        leaves = [value.detach().requires_grad_() for value in inputs]
        vector = grad.detach().requires_grad_()
        value = reference(*leaves)
        first = torch.autograd.grad(value, leaves, vector, create_graph=True)
        pairs = [(f, c) for f, c in zip(first, cotangents) if c is not None]
        return torch.autograd.grad(
            [f for f, _ in pairs], [vector, *leaves], [c for _, c in pairs], allow_unused=True
        )


class _SoftFeasibleStep(torch.autograd.Function):
    r"""The soft feasible step with its first derivatives in closed form.

    On the blocking rows ``q_m = -d_m/p_m``, so with ``s q_m <= 1``

    .. math::

        \frac{\partial s}{\partial q_m} = -s^{k+1} q_m^{k-1}
            = -s^2 (s q_m)^{k-1},\qquad
        \frac{\partial s}{\partial d_m} = \frac{s^2 (s q_m)^{k-1}}{p_m},\qquad
        \frac{\partial s}{\partial p_m} = q_m \frac{\partial s}{\partial d_m}.

    Rows that do not block, and rows whose ``q`` is capped at ``1e30`` (no
    headroom), carry no gradient, exactly as in the autograd reference.  The
    partials are formed in the forward pass from the same ``q``, so the first
    backward pass is one multiplication per input; second derivatives go
    through :func:`_second_order_by_reference`.
    """

    @staticmethod
    def forward(ctx, p: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        q, denominator, blocking = LocalRadialHoleTransport._step_ratios(p, d)
        step = LocalRadialHoleTransport._soft_step(q)
        live = blocking & (p > 1.0e-30 * (-d))
        s = step.unsqueeze(-1)
        partial_d = torch.where(
            live,
            (s * s) * _integer_power(s * q, FEASIBLE_STEP_SHARPNESS - 1) / denominator,
            torch.zeros_like(q),
        )
        ctx.save_for_backward(p, d, partial_d * q, partial_d)
        return step

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        p, d, partial_p, partial_d = ctx.saved_tensors
        return _SoftFeasibleStepVJP.apply(grad, p, d, partial_p, partial_d)


class _SoftFeasibleStepVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, p, d, partial_p, partial_d):
        ctx.save_for_backward(grad, p, d)
        scale = grad.unsqueeze(-1)
        return scale * partial_p, scale * partial_d

    @staticmethod
    def backward(ctx, cotangent_p, cotangent_d):
        grad, p, d = ctx.saved_tensors
        d_grad, d_p, d_d = _second_order_by_reference(
            LocalRadialHoleTransport._step_from_margins_autograd,
            (p, d), grad, (cotangent_p, cotangent_d),
        )
        return d_grad, d_p, d_d, None, None


class LocalRadialHoleTransport(nn.Module):
    r"""Constraint-exact local XC hole with attention-driven shape coefficients.

    Three channels are carried: ``uu`` and ``dd`` for the two same-spin holes,
    and a single ``os`` channel for the opposite-spin hole.  One opposite-spin
    channel suffices because the local spherically-averaged pair factor is
    *identical* for the two spin orders,

    .. math::

        \bar g^{\uparrow\downarrow}
          = 1 + \frac{\bar h^{\uparrow\downarrow}}{n_\downarrow}
          = 1 + \frac{1}{n\lambda_{\rm os}^3}\sum_k C_k B_k
          = 1 + \frac{\bar h^{\downarrow\uparrow}}{n_\uparrow}
          = \bar g^{\downarrow\uparrow},

    because the partner density cancels against the ``chi`` prefactor.  Using
    one channel therefore makes pair symmetry
    ``P^{\sigma\sigma'}(r,r') = P^{\sigma'\sigma}(r',r)`` exact by construction
    rather than merely approximate.

    A shared network is evaluated on both spin orderings, so ``uu <-> dd`` under
    a spin-label swap and the opposite-spin channel is fed the *average* of the
    two orderings; the energy is then exactly spin-label invariant.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        num_layers: int = 2,
        basis: RadialHoleBasis | None = None,
        gate_scale: float = 4.0,
        max_log_scale: float = 0.5,
        deviation_scale: float = 0.15,
        n_coupling_nodes: int = 3,
        nonlocal_block: nn.Module | None = None,
        enforce_lieb_oxford: bool = True,
        enforce_sce_bound: bool = True,
        sce_calibration: str = "wigner",
        enforce_positivity: bool = True,
        feature_map: str = "mobius",
        exchange_only: bool = False,
        n_constraint_samples: int = 48,
        constraint_range: float = 24.0,
        eps: float = DEFAULT_EPS,
    ) -> None:
        super().__init__()
        from .attention import ResidualMLP  # local import avoids an import cycle

        if max_log_scale < 0.0 or deviation_scale < 0.0:
            raise ValueError("bounding scales must be non-negative")
        if n_constraint_samples < 2 or constraint_range <= 0.0:
            raise ValueError("the positivity sample grid must be non-trivial")
        basis = basis if basis is not None else make_radial_hole_basis()
        # Keep an exact float64 master copy of the analytic basis.  Every
        # derived buffer -- the sample grid, the peak amplitudes, the augmented
        # design matrix and its pseudo-inverse -- is recomputed from this master
        # in float64 and cast to the working dtype only at registration.
        #
        # Deriving them in the module dtype instead is wrong twice over.  The
        # basis Gram matrix has a condition number of ~5e10, so a float32 chain
        # yields a pseudo-inverse that differs from the exact one by ~3e-4; and
        # a subsequent ``.double()`` *widens* that error rather than removing
        # it, leaving float64 buffers that carry only float32 information.
        # Buffers must still match the parameter dtype, because a mixed-dtype
        # contraction raises, so the cast is redone by :meth:`_apply` whenever
        # the module dtype or device changes.
        self._basis64 = RadialHoleBasis(
            energy_moment=basis.energy_moment.double(),
            on_top=basis.on_top.double(),
            on_top_slope=basis.on_top_slope.double(),
            kinds=basis.kinds,
            exponents=basis.exponents.double(),
        )
        self.gate_scale = gate_scale
        self.max_log_scale = max_log_scale
        self.deviation_scale = deviation_scale
        self.enforce_lieb_oxford = enforce_lieb_oxford
        self.enforce_sce_bound = enforce_sce_bound
        self.sce_calibration = sce_calibration
        if feature_map not in {"mobius", "log"}:
            raise ValueError('feature_map must be "mobius" or "log"')
        self.feature_map = feature_map
        self.enforce_positivity = enforce_positivity
        self.exchange_only = exchange_only
        self.eps = eps
        self.n_basis = basis.size
        self.kinds = basis.kinds
        self.n_coupling_nodes = n_coupling_nodes
        self.n_constraint_samples = n_constraint_samples
        self.constraint_range = constraint_range
        self.moment_weight = 30.0
        self.on_top_scale = 2.0
        self._build_analytic_buffers(torch.get_default_dtype(), torch.device("cpu"))

        # Scaling-invariant branch: drives the hole scale and the same-spin
        # (exchange-dominant) shape, so exact uniform scaling survives.
        # Two inputs, not five: a same-spin channel may see only s_sigma and
        # alpha_sigma.  See same_spin_features for why the total-density
        # invariants cannot appear here.
        self.scaling_encoder = ResidualMLP(
            in_dim=2, hidden_dim=hidden_dim, out_dim=hidden_dim,
            num_layers=num_layers, activation="silu",
        )
        # Correlation branch: may see r_s.
        self.correlation_encoder = ResidualMLP(
            in_dim=6, hidden_dim=hidden_dim, out_dim=hidden_dim,
            num_layers=num_layers, activation="silu",
        )
        self.nonlocal_block = nonlocal_block
        self.same_spin_head = nn.Linear(hidden_dim, self.n_basis)
        self.same_spin_correlation_head = nn.Linear(hidden_dim, self.n_basis)
        self.opposite_spin_head = nn.Linear(hidden_dim, self.n_basis)
        self.opposite_scale_head = nn.Linear(hidden_dim, 1)
        # The on-top pair factor g(0).  Measured against exact FCI, the analytic
        # prior g_* = 1/(1+r_s) is ~50% too small at equilibrium geometries and
        # has the WRONG SIGN at dissociation: at H2 stretched to 4 a0 the exact
        # on-top collapses towards 0.01 as the electrons localize on separate
        # atoms, while a function of r_s alone returns 0.32 and rises.  That
        # collapse is static correlation, and no local function of the density
        # can see it -- so this head reads h_os, the branch that carries the
        # nonlocal message.
        self.on_top_head = nn.Linear(hidden_dim, 1)
        # The exchange enhancement where a spin channel holds one orbital
        # (alpha_sigma = 0).  Only one exact condition constrains it there:
        # every hydrogenic density must be exact.  Since its s-distribution is
        # Z-independent that is ONE linear condition on F(s), imposed by
        # subtracting the hydrogenic means.  Zero-initialized: F = F_1.
        self.single_orbital = SingleOrbitalExchange()
        for head in (
            self.same_spin_head,
            self.same_spin_correlation_head,
            self.opposite_spin_head,
            self.opposite_scale_head,
            self.on_top_head,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------
    # analytic buffers
    # ------------------------------------------------------------------
    def _build_analytic_buffers(self, dtype: torch.dtype, device: torch.device) -> None:
        """Derive every constant buffer from the float64 master basis.

        All of the arithmetic below is done in float64 and cast once, at
        registration, to the module's working dtype.  See the note in
        ``__init__`` for why deriving in the working dtype is not acceptable.
        """

        basis = self._basis64
        cast = lambda value: value.to(dtype=dtype, device=device)  # noqa: E731

        self.register_buffer("basis_energy_moment", cast(basis.energy_moment))
        self.register_buffer("basis_on_top", cast(basis.on_top))
        self.register_buffer("basis_on_top_slope", cast(basis.on_top_slope))
        self.register_buffer("basis_exponents", cast(basis.exponents))
        nodes, weights = gauss_legendre_coupling_constants(
            self.n_coupling_nodes, dtype=torch.float64
        )
        self.register_buffer("lambda_nodes", cast(nodes))
        self.register_buffer("lambda_weights", cast(weights))

        # Sample points for the pointwise positivity constraint, and the peak
        # amplitude of each basis function.  Unit *charge* does not bound the
        # pointwise hole: the peaks of the default basis span more than three
        # orders of magnitude, so a single coefficient bound would permit wildly
        # different hole excursions depending on which element the network
        # loads.  Dividing the raw deviation by the peak makes one unit of
        # network output mean the same fractional change in the hole for every
        # element.
        fine = torch.linspace(0.0, self.constraint_range, 4001, dtype=torch.float64)
        peaks = basis.evaluate(fine).abs().amax(dim=0).clamp(min=self.eps)
        # Nodes cluster at contact, x_m = R t_m^p with t_m uniform on [0, 1].
        # Evenly spaced nodes put the first one at x = 0.51, and the pair
        # factor dipped to -0.02 below it for every parameter value (-0.38 for
        # random ones) while every node read >= 0.  Near contact the hole
        # changes on the scale of the Fermi wavelength; far out it relaxes
        # slowly to g = 1, where coarse nodes suffice.
        unit = torch.linspace(0.0, 1.0, self.n_constraint_samples, dtype=torch.float64)
        samples = self.constraint_range * unit.pow(CONSTRAINT_NODE_POWER)
        sampled = basis.evaluate(samples)  # [M, K]
        self.register_buffer("basis_on_top_curvature", cast(basis.on_top_curvature))
        # Same-spin channel at ell = 1: the prior is the Fermi element with
        # coefficient -1, exactly, and the three equality rows (charge, on-top,
        # slope) are density free, so the null-space projector is one constant
        # K x K matrix.
        fermi = torch.zeros(basis.size, dtype=torch.float64)
        fermi[0] = -1.0
        same_rows = torch.stack(
            [torch.ones(basis.size, dtype=torch.float64), basis.on_top, basis.on_top_slope]
        )
        projector = torch.eye(basis.size, dtype=torch.float64) - same_rows.T @ torch.linalg.solve(
            same_rows @ same_rows.T, same_rows
        )
        self.register_buffer("same_spin_prior", cast(fermi))
        self.register_buffer("same_spin_null_projector", cast(projector))
        self.register_buffer("basis_peak", cast(peaks))
        self.register_buffer("constraint_samples", cast(samples))
        self.register_buffer("basis_at_samples", cast(sampled))
        # Same-spin positivity rows -- the nodes past contact, then the contact
        # curvature -- and their values on the two FIXED vectors that make up
        # the same-spin prior, C_prior = Fermi + A * direction.  With those two
        # constant [R] vectors the prior's margins are an affine function of
        # the per-point amplitude A, and the two [N, R] x [R, K] contractions
        # that used to recompute them every call (once for the prior's own
        # clip, once for the step) are gone.
        #
        # The null direction is a difference of the two BROADEST shell
        # Gaussians; see the note in forward for why that pair.
        shells = [i for i, kind in enumerate(basis.kinds) if kind == "shell_gaussian"]
        direction = torch.zeros(basis.size, dtype=torch.float64)
        direction[shells[0]] = 1.0
        direction[shells[1]] = -1.0
        same_positivity_rows = torch.cat(
            [sampled[1:], basis.on_top_curvature.unsqueeze(0)], dim=0
        )  # [R, K]
        # Not persistent: derived from the basis on every build, so they stay out
        # of the state dict and checkpoints written before they existed load
        # strictly.
        self.register_buffer("null_direction", cast(direction), persistent=False)
        self.register_buffer(
            "same_spin_prior_rows", cast(same_positivity_rows @ fermi), persistent=False
        )
        self.register_buffer(
            "null_direction_rows", cast(same_positivity_rows @ direction), persistent=False
        )
        self.register_buffer(
            "same_spin_positivity_rows", cast(same_positivity_rows), persistent=False
        )
        # The prior's amplitude clip, p_m + A d_m >= 0 in pair-factor units with
        # d_m = (direction row m)/unit: rows with d_m < 0 bound A from above by
        # p_m/|d_m|, rows with d_m > 0 from below by -p_m/d_m.
        slope = same_positivity_rows @ direction / SAME_SPIN_PAIR_UNIT
        upper_rows = torch.nonzero(slope < -1.0e-12).squeeze(-1)
        lower_rows = torch.nonzero(slope > 1.0e-12).squeeze(-1)
        if upper_rows.numel() == 0 or lower_rows.numel() == 0:
            raise ValueError("the null direction must change sign over the positivity nodes")
        self.register_buffer("clip_upper_rows", upper_rows.to(device), persistent=False)
        self.register_buffer("clip_lower_rows", lower_rows.to(device), persistent=False)
        self.register_buffer(
            "clip_upper_scale", cast(slope[upper_rows].abs().reciprocal()), persistent=False
        )
        self.register_buffer(
            "clip_lower_scale", cast(-slope[lower_rows].reciprocal()), persistent=False
        )

        # Least-squares map from a sampled radial shape onto basis coefficients.
        # Used to seed the opposite-spin channel with an analytic pair factor
        # instead of with zero: a minimum-norm solution of the equality
        # constraints has no physical content and loads whichever elements have
        # the largest constraint-row entries, which produces a hole that is far
        # too deep at contact.
        #
        # The design matrix is augmented with the three analytic moment
        # conditions -- charge, on-top value and cusp slope -- each given a
        # large weight.  Fitting values alone is not enough: the basis Gram
        # matrix has a condition number of ~5e10, so a fit that is accurate at
        # every sample point can still have a badly wrong derivative at the
        # origin, and the subsequent equality projection then makes a huge
        # correction.  With the moments in the fit, that projection becomes a
        # small correction to an already correct shape.
        weight = self.moment_weight
        design = torch.cat(
            [
                sampled,
                weight * torch.ones(1, self.n_basis, dtype=torch.float64),
                weight * basis.on_top.unsqueeze(0),
                weight * basis.on_top_slope.unsqueeze(0),
            ],
            dim=0,
        )  # [M+3, K]
        gram = design.transpose(0, 1) @ design
        ridge = 1.0e-10 * torch.trace(gram) / gram.shape[0]
        eye = torch.eye(gram.shape[0], dtype=torch.float64)
        self.register_buffer(
            "basis_pseudo_inverse",
            cast(torch.linalg.solve(gram + ridge * eye, design.transpose(0, 1))),
        )  # [K, M+3]

    def scale_head_parameters(self):
        """Yield the parameters of the two scale heads.

        ``(ell, Delta C)`` has a soft flat direction: a stretched correction
        with a reduced amplitude is nearly the same hole as an unstretched one
        with a larger amplitude.  This is not a physics error, but it can slow
        optimization, the symptom being ``ell`` drifting towards its bounds
        while the loss plateaus.  Exposing these parameters lets a trainer put
        them in their own group with a little extra weight decay, which removes
        the degeneracy by preferring the smaller ``|log ell|``.
        """

        yield from self.opposite_scale_head.parameters()

    def scale_saturation(self, result: "RadialHoleResult") -> dict[str, float]:
        r"""Report how close the learned scales sit to their bounds.

        ``ell`` is produced as ``exp[G_net * L_max * tanh(.)]``, so
        ``|log ell| / (G_net L_max) -> 1`` means the ``tanh`` has saturated and
        the head has stopped receiving gradient.  A ``saturated_fraction``
        creeping up while the loss plateaus is the signature of the
        ``(ell, Delta C)`` degeneracy described in
        :meth:`scale_head_parameters`.
        """

        # the RAW factors, not lambda = ell/k_F: log(lambda) also carries
        # log(1/k_F), which spans orders of magnitude across a molecule and has
        # nothing to do with saturation of the head.
        log_scale = torch.log(result.scale_factor.clamp(min=1.0e-30)).abs()
        normalized = (log_scale / max(self.max_log_scale, 1.0e-30)).clamp(max=1.0)
        return {
            "mean_abs_log_scale": float(log_scale.mean()),
            "max_abs_log_scale": float(log_scale.max()),
            "saturated_fraction": float((normalized > 0.95).to(log_scale.dtype).mean()),
        }

    def _apply(self, fn, recurse: bool = True):
        """Re-derive the analytic buffers after any dtype or device change.

        ``nn.Module.float()`` and ``.double()`` cast buffers in place, which for
        these buffers would widen float32 round-off instead of removing it.
        Rebuilding from the float64 master gives the correctly rounded constants
        at whatever precision the module now runs in.
        """

        module = super()._apply(fn, recurse)
        reference = getattr(module, "basis_on_top", None)
        if reference is not None:
            module._build_analytic_buffers(reference.dtype, reference.device)
        return module

    # ------------------------------------------------------------------
    # equality constraints
    # ------------------------------------------------------------------
    def _opposite_spin_constraints(
        self, rho: torch.Tensor, lam: torch.Tensor, kappa: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Charge ``sum_k C_k = 0`` and the linearized cusp ratio.

        With ``\bar h^{\sigma\sigma'} = (\chi_{\sigma'}/\lambda^3)\sum C_k B_k``
        the pair factor is ``\bar g = 1 + \sum C_k B_k/(n\lambda^3)`` -- the
        partner density cancels -- so ``d\bar g/du|_0 = \kappa \bar g(0)``
        becomes ``sum_k C_k[b'_k - \kappa\lambda b_k] = \kappa n \lambda^4``.
        """

        ones = torch.ones_like(self.basis_on_top).expand(*rho.shape, self.n_basis)
        cusp_row = self.basis_on_top_slope - (kappa * lam).unsqueeze(-1) * self.basis_on_top
        constraint = torch.stack([ones, cusp_row], dim=-2)
        target = torch.stack([torch.zeros_like(rho), kappa * rho * lam.pow(4)], dim=-1)
        return constraint, target

    # ------------------------------------------------------------------
    # inequality constraints: the pair density must be non-negative
    # ------------------------------------------------------------------
    def _inequalities(
        self,
        channel: str,
        scale_cube: torch.Tensor,
        rho_lambda_cube: torch.Tensor,
        relaxation: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return ``(rows, lower)`` with ``rows @ C >= lower`` for ``g >= 0``.

        Same spin, ``relaxation`` (from :meth:`_same_spin_relaxation`) replaces
        ``gbar >= 0`` by ``gbar >= 1 - <n>/n`` at the nodes and
        ``g''(0) >= 0`` by ``g''(0) >= -(4/3) s^2``.

        A pair density is non-negative by definition, so
        ``\bar g^{\sigma\sigma'}(r,u) \ge 0`` for all ``u``.  Written out:

        same spin
            ``\bar g = 1 + (6\pi^2/\ell^3)\sum_k C_k B_k(x) \ge 0``
            i.e.  ``sum_k C_k B_k(x) \ge -\ell^3/(6\pi^2)``  -- density free.
        opposite spin
            ``\bar g = 1 + (1/(n\lambda^3))\sum_k C_k B_k(x) \ge 0``
            i.e.  ``sum_k C_k B_k(x) \ge -n\lambda^3``.

        The opposite-spin channel carries one extra row.  Every ``g_\lambda(0)``
        along the adiabatic connection lies in ``[0, 1]`` -- it equals one at
        ``\lambda = 0`` and correlation only depletes the on-top pair density --
        so the coupling-constant average obeys ``\bar g^{\uparrow\downarrow}(0)
        \le 1``, that is ``sum_k C_k b_k \le 0``.  The same-spin on-top value is
        already pinned to zero by the Pauli equality constraint.
        """

        samples = self.basis_at_samples  # [M, K]
        if channel == "os":
            # The opposite-spin hole is pure correlation, so C.mu <= 0 is
            # e_c^os <= 0.  Without it random parameters gave E_c = +3 Eh.
            rows = torch.cat(
                [samples, -self.basis_on_top.unsqueeze(0),
                 -self.basis_energy_moment.unsqueeze(0)],
                dim=0,
            )
            lower = torch.cat(
                [
                    (-rho_lambda_cube).unsqueeze(-1).expand(*rho_lambda_cube.shape, samples.shape[0]),
                    torch.zeros_like(rho_lambda_cube).unsqueeze(-1).expand(
                        *rho_lambda_cube.shape, 2
                    ),
                ],
                dim=-1,
            )
            return rows, lower
        # The contact sample x = 0 is left out.  There the Pauli equality makes
        # the pair factor exactly zero and the null-space deviation exactly
        # unable to move it, so the row is enforced as an equality already.
        # Kept as an inequality it is ACTIVE at the prior, p = 0, and in single
        # precision the "exactly zero" effect of the deviation on it rounds to
        # ~1e-7 of its largest effect elsewhere -- above any fixed tolerance a
        # double-precision code would choose -- so the line search read it as
        # blocking with no headroom and returned s = 0 almost everywhere.
        # Measured on N2 in float32: mean step 0.11 against 0.98 in float64, and
        # E_xc 281 mEh away from the float64 value.
        # Contact curvature.  With g(0) = 0 and g'(0) = 0 imposed as
        # equalities, positivity near contact is a condition on g''(0), one
        # exact linear row that no finite set of nodes can stand in for.
        rows = torch.cat([samples[1:], self.basis_on_top_curvature.unsqueeze(0)], dim=0)
        unit = (scale_cube / (6.0 * PI**2)).unsqueeze(-1)
        if relaxation is None:
            offset = torch.ones(rows.shape[0], dtype=rows.dtype, device=rows.device)
            offset[-1] = 0.0
            relaxation = offset.expand(*scale_cube.shape, rows.shape[0])
        lower = -unit * relaxation
        if self.exchange_only:
            # The exchange hole is non-positive, h_x <= 0, so its energy moment
            # is too: C.mu <= 0, i.e. e_x^sigma <= 0.  One linear row, imposed
            # in place of the pointwise rows sum_k C_k B_k(x_m) <= 0: far from
            # the reference point the prior hole is ~0, so the pointwise rows
            # are active there and the step would switch the network off almost
            # everywhere.  The moment row binds only when a deviation would
            # flip the sign of the exchange energy density; without it, once
            # the learned terms enter at O(s^2), the gradient coefficient
            # ranged over hundreds.  Correlation holes can be positive, so this
            # applies in exchange-only mode alone.
            rows = torch.cat([rows, -self.basis_energy_moment.unsqueeze(0)], dim=0)
            lower = torch.cat([lower, torch.zeros_like(lower[..., :1])], dim=-1)
        return rows, lower

    def _same_spin_relaxation(self, s_sigma: torch.Tensor) -> torch.Tensor:
        r"""``<n>/n`` at the nodes past contact, then ``(4/3) s^2`` for ``g''(0)``.

        With ``rows @ C >= -unit * relaxation`` these are ``gbar(x_m) >= 1 -
        <n>/n`` and, from ``<n>/n = 1 + z^2/6 + ...``, ``g''(0) >= -(4/3)s^2``.
        At ``s = 0`` they are the local bounds ``gbar >= 0``, ``g''(0) >= 0``.
        """

        ratio = averaged_density_ratio(s_sigma, self.constraint_samples[1:])
        return torch.cat([ratio, (4.0 / 3.0 * s_sigma * s_sigma).unsqueeze(-1)], dim=-1)

    @staticmethod
    def _feasible_step(
        prior: torch.Tensor,
        deviation: torch.Tensor,
        rows: torch.Tensor,
        lower: torch.Tensor,
    ) -> torch.Tensor:
        r"""A smooth step ``s in (0,1]`` with ``rows @ (prior + s*deviation) >= lower``.

        The feasible set ``{C : A C = t, R C \ge l}`` is convex, the prior lies
        in it, and the deviation lies in the null space of ``A``.  Moving along
        the segment from the prior therefore keeps every *equality* exact for
        any ``s``, and the largest admissible ``s`` follows in closed form from
        the one-dimensional conditions

        ``p_m + s d_m \ge 0``,  ``p_m = (R C_{\rm prior})_m - l_m``,
        ``d_m = (R \Delta C)_m``,

        namely ``s^\* = \min_{m:\,d_m<0} (-p_m/d_m)`` clipped to ``[0,1]``.
        This is exact -- not a penalty and not an iteration -- costs one
        matrix product, and is differentiable almost everywhere.
        """

        p = torch.einsum("mk,...k->...m", rows, prior) - lower
        d = torch.einsum("mk,...k->...m", rows, deviation)
        return LocalRadialHoleTransport._step_from_margins(p, d)

    @staticmethod
    def _step_from_margins(p: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        r"""The step of :meth:`_feasible_step` from the margins ``p = R C - l``
        and the slopes ``d = R \Delta C`` directly.

        The value is :meth:`_step_from_margins_autograd`; the gradient is its
        closed form (see :class:`_SoftFeasibleStep`), which replaces the
        backward pass of some twenty elementwise operations on ``[N, R]``."""

        if torch.is_grad_enabled() and (p.requires_grad or d.requires_grad):
            return _SoftFeasibleStep.apply(p, d)
        # no derivative wanted: skip forming the partials
        return LocalRadialHoleTransport._step_from_margins_autograd(p, d)

    @staticmethod
    def _step_from_margins_autograd(p: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        r"""Reference implementation of :meth:`_step_from_margins`, differentiated
        by autograd."""

        q, _, _ = LocalRadialHoleTransport._step_ratios(p, d)
        return LocalRadialHoleTransport._soft_step(q)

    @staticmethod
    def _step_ratios(
        p: torch.Tensor, d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""``(q, denominator, blocking)``: ``q_m = -d_m/max(p_m, 1e-30(-d_m))``
        on the blocking rows and 0 elsewhere."""

        # A relative tolerance is essential.  Some constraints are *active* at
        # the prior -- the same-spin pair factor is exactly zero at contact --
        # so p = 0 there.  Treating a numerically-zero d as blocking would then
        # force s = 0 and switch the neural correction off everywhere.  The
        # Pauli equality already guarantees the deviation cannot move that
        # point, so only genuinely negative directions may bind.
        # The tolerance follows the working precision: 1e-12 in float64, as
        # before, and 64 machine epsilons (~8e-6) in float32, where a fixed
        # 1e-12 would be below the rounding of the products themselves.
        relative = max(1.0e-12, 64.0 * torch.finfo(d.dtype).eps)
        floor = relative * d.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-30)
        blocking = d < -floor
        headroom = p.clamp(min=0.0)
        # The denominator is made safe on EVERY row, not only the blocking ones:
        # torch.where differentiates both branches, and a 0/0 in the unused one
        # turns into NaN in the backward pass.
        denominator = torch.where(
            blocking, torch.maximum(headroom, 1.0e-30 * (-d)), torch.ones_like(d)
        )
        q = torch.where(blocking, (-d) / denominator, torch.zeros_like(d))
        return q, denominator, blocking

    @staticmethod
    def _soft_step(q: torch.Tensor) -> torch.Tensor:
        r"""``s = (1 + sum_m q_m^k)^(-1/k)``, evaluated without overflow."""

        # SMOOTH STEP.  The hard rule s = min(1, min_m p_m/(-d_m)) is only C^0:
        # it kinks wherever the binding row changes or s reaches 1, which left
        # E_xc non-differentiable at finite-difference resolution on real
        # molecules; and for s < 1 it makes C invariant under dC -> c dC, so the
        # gradient along the output magnitude vanished identically.  With
        # q_m = -d_m/p_m on the blocking rows (the full step is feasible iff
        # max q <= 1) the p-norm soft minimum
        #
        #     s = (1 + sum_m q_m^k)^(-1/k) ,     k = FEASIBLE_STEP_SHARPNESS,
        #
        # is smooth, equals 1 when nothing blocks, and never exceeds the hard
        # step (s <= 1/max q), so every inequality still holds.  The floor on
        # p caps q at 1e30, which keeps q^k finite; for a row active at the
        # prior (p = 0) it gives s ~ 1e-30 instead of exactly 0.
        k = float(FEASIBLE_STEP_SHARPNESS)
        q_max = q.amax(dim=-1, keepdim=True)
        live = q_max > 0.0
        safe_max = torch.where(live, q_max, torch.ones_like(q_max))
        ratio_sum = _integer_power(q / safe_max, FEASIBLE_STEP_SHARPNESS).sum(
            dim=-1, keepdim=True
        )
        ratio_sum = torch.where(live, ratio_sum, torch.ones_like(ratio_sum))
        norm = torch.where(live, safe_max * ratio_sum.pow(1.0 / k), torch.zeros_like(q_max))
        norm = norm.squeeze(-1)
        small = norm <= 1.0
        safe_small = torch.where(small, norm, torch.zeros_like(norm))
        safe_large = torch.where(small, torch.ones_like(norm), norm)
        return torch.where(
            small,
            (1.0 + _integer_power(safe_small, FEASIBLE_STEP_SHARPNESS)).pow(-1.0 / k),
            (1.0 + _integer_power(torch.reciprocal(safe_large), FEASIBLE_STEP_SHARPNESS)).pow(
                -1.0 / k
            ) / safe_large,
        )

    # ------------------------------------------------------------------
    # energy
    # ------------------------------------------------------------------
    def _energy_density(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        rho: torch.Tensor,
        lam_up: torch.Tensor,
        lam_down: torch.Tensor,
        lam_os: torch.Tensor,
        channels: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        r"""Closed-form XC energy density.

        .. math::

            e_{\rm xc} = \tfrac12\Big[\frac{n_\uparrow}{\lambda_\uparrow}
            \mathbf C^{uu}\!\cdot\!\boldsymbol\mu
            + \frac{n_\downarrow}{\lambda_\downarrow}
            \mathbf C^{dd}\!\cdot\!\boldsymbol\mu\Big]
            + \frac{n_\uparrow n_\downarrow}{n\,\lambda_{\rm os}}
            \mathbf C^{os}\!\cdot\!\boldsymbol\mu .

        The opposite-spin prefactor is ``n_\uparrow\chi_\downarrow =
        n_\downarrow\chi_\uparrow = n_\uparrow n_\downarrow/n``, which is why the
        two spin orders merge into one term with no factor of one half.
        """

        moment = self.basis_energy_moment
        contract = lambda vector: torch.einsum("...k,k->...", vector, moment)  # noqa: E731
        same = 0.5 * (
            (rho_up / lam_up) * contract(channels["uu"])
            + (rho_down / lam_down) * contract(channels["dd"])
        )
        cross = (rho_up * rho_down / rho / lam_os) * contract(channels["os"])
        return same + cross

    def _energy_density_terms(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        rho: torch.Tensor,
        lam_up: torch.Tensor,
        lam_down: torch.Tensor,
        lam_os: torch.Tensor,
        channels: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        r"""The same expression, resolved into its three additive pieces.

        .. math::

            e^{\sigma\sigma}=\tfrac12\frac{n_\sigma}{\lambda_\sigma}
              \mathbf C^{\sigma\sigma}\!\cdot\!\boldsymbol\mu,
            \qquad
            e^{\rm os}=\frac{n_\uparrow n_\downarrow}{n\lambda_{\rm os}}
              \mathbf C^{\rm os}\!\cdot\!\boldsymbol\mu .

        Each same-spin term is a functional of its own spin alone, which is what
        makes the spin-resolved blend of :meth:`forward` exact rather than
        approximate.
        """

        moment = self.basis_energy_moment
        contract = lambda vector: torch.einsum("...k,k->...", vector, moment)  # noqa: E731
        return {
            "uu": 0.5 * (rho_up / lam_up) * contract(channels["uu"]),
            "dd": 0.5 * (rho_down / lam_down) * contract(channels["dd"]),
            "os": (rho_up * rho_down / rho / lam_os) * contract(channels["os"]),
        }

    # ------------------------------------------------------------------
    # LSDA-exact anchor
    # ------------------------------------------------------------------
    def _analytic_opposite_spin_seed(
        self,
        invariants: dict[str, torch.Tensor],
        lam_os: torch.Tensor,
        rho_lambda_cube: torch.Tensor,
        on_top: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Least-squares fit of the analytic coupling-averaged pair factor.

        At every coupling strength Kato's condition gives
        ``g_\lambda(u) = 1 - [1-g_\lambda(0)]e^{-\beta_\lambda u}`` with
        ``\beta_\lambda = \lambda g_\lambda(0)/[1-g_\lambda(0)]`` and
        ``g_\lambda(0) = 1 - \lambda[1 - 1/(1+r_s)]``.  Averaging over the
        coupling-constant quadrature gives a physically shaped, QMC-free target
        for ``\bar g^{\uparrow\downarrow}(u)``.  Since
        ``\bar g = 1 + \sum_k C_k B_k(x)/(n\lambda^3)``, the coefficients that
        reproduce it are the least-squares solution of

        ``\sum_k C_k B_k(x_m) = n\lambda^3[\bar g(\lambda x_m) - 1]``.
        """

        rs = invariants["rs"]
        g_star = torch.reciprocal(1.0 + rs) if on_top is None else on_top
        view = (-1,) + (1,) * rs.ndim
        lam_q = self.lambda_nodes.view(view)
        w_q = self.lambda_weights.view(view)
        g0 = 1.0 - lam_q * (1.0 - g_star.unsqueeze(0))
        beta = lam_q * g0 / torch.clamp(1.0 - g0, min=self.eps)
        u = lam_os.unsqueeze(-1) * self.constraint_samples          # [..., M]
        depletion = (1.0 - g0).unsqueeze(-1) * torch.exp(-beta.unsqueeze(-1) * u.unsqueeze(0))
        g_average = 1.0 - torch.sum(w_q.unsqueeze(-1) * depletion, dim=0)   # [..., M]
        shape_target = rho_lambda_cube.unsqueeze(-1) * (g_average - 1.0)
        # Analytic moments of the same prior:
        #   on-top   gbar(0)      = sum_q w_q g_q(0)
        #   slope    dgbar/du|_0  = sum_q w_q lambda_q g_q(0)   (Kato, averaged)
        # and zero hole charge, which the exponential shape alone does not obey
        # -- the fit trades the short-range shape against it, which is exactly
        # the compromise we want.
        on_top = torch.sum(w_q * g0, dim=0)
        slope = torch.sum(w_q * lam_q * g0, dim=0)
        weight = self.moment_weight
        moments = torch.stack(
            [
                torch.zeros_like(on_top),                 # zero hole charge
                weight * rho_lambda_cube * (on_top - 1.0),
                weight * rho_lambda_cube * lam_os * slope,
            ],
            dim=-1,
        )
        target = torch.cat([shape_target, moments], dim=-1)
        return torch.einsum("km,...m->...k", self.basis_pseudo_inverse, target)

    def _physical_prior(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
        constraints: dict[str, tuple[torch.Tensor, torch.Tensor]],
        active: tuple[str, ...],
        same_seed: dict[str, torch.Tensor],
        opposite_seed: torch.Tensor,
        one_electron: dict[str, torch.Tensor],
        direction: torch.Tensor,
        same_unit: dict[str, float],
        enhancement: dict[str, torch.Tensor] | None = None,
        relaxation: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        r"""Constraint-exact coefficients built from analytic hole shapes, and
        the same-spin priors' positivity margins ``R C_prior - l``.

        The same-spin channels are seeded with the exact uniform-gas Fermi hole
        (coefficient ``-1`` on the ``fermi`` element), which reproduces
        spin-Slater exchange exactly and satisfies ``0 <= g <= 1`` by
        construction.  The opposite-spin channel is seeded with the analytic
        coupling-averaged pair factor of
        :meth:`_analytic_opposite_spin_seed`, which lies in ``[g_0, 1]``.

        Both are then projected onto their equality constraints.  The projection
        is a *small* correction to an already physical shape -- which is the
        whole point.  An earlier version seeded the opposite-spin channel with
        zero and let the minimum-norm projection satisfy the cusp; minimum norm
        has no physical content, it loads whichever elements carry the largest
        constraint-row entries, and the resulting pair factor reached ``-1.8``
        at contact.
        """

        zero_seed = torch.zeros(*shape, self.n_basis, dtype=dtype, device=device)
        seeds = {"uu": same_seed["uu"], "dd": same_seed["dd"], "os": opposite_seed}
        # The same-spin seed is the Fermi element itself, which meets its
        # equality rows exactly, so only the opposite-spin fit is projected.
        prior = {
            channel: (
                zero_seed if channel not in active
                else seeds[channel] if channel != "os"
                else project_onto_affine_constraints(
                    seeds[channel], constraints[channel][0], constraints[channel][1]
                )
            )
            for channel in _CHANNELS
        }

        # One-electron exchange calibration.
        #
        # A width-scaled Fermi prior gives Slater exchange whatever `ell` is:
        # with x = u/lambda and lambda = ell/k_F, the argument of f is
        # ell*x = k_F u and the scale cancels identically.  So `ell` cannot be
        # the calibration knob.  What *can* change the energy while preserving
        # every constraint is a null-space direction -- here the difference of
        # two shell Gaussians, which has zero charge, zero on-top value and zero
        # cusp slope by construction.
        #
        # Requiring the total to be F_1 times Slater fixes its amplitude in
        # closed form.  The target is the *absolute* Slater moment
        # -F_1 * (3/2 pi), not F_1 times the prior's moment.  The same-spin
        # prior is now the Fermi element exactly, so the two coincide; the
        # absolute target keeps the calibration exact whatever the prior.
        # It applies the enhancement in one step,
        #
        #     C.mu + a (d.mu) = -F_1 * FERMI_ENERGY_MOMENT
        #        =>  a = [-F_1 * FERMI_ENERGY_MOMENT - C.mu] / (d.mu),
        #
        # and the whole correction is gated by theta_1 so that it acts only in
        # one-electron regions and leaves the uniform gas untouched.
        margins: dict[str, torch.Tensor] = {}
        moment = self.basis_energy_moment
        direction_moment = torch.einsum("...k,k->...", direction, moment)
        safe = torch.where(
            direction_moment.abs() > 1.0e-12,
            direction_moment,
            torch.ones_like(direction_moment),
        )
        for channel in ("uu", "dd"):
            if channel not in active:
                continue
            prior_moment = torch.einsum("...k,k->...", prior[channel], moment)
            # The target is the one-electron constant, gated by theta_1.
            #
            # An attempt to impose the full gradient-expansion enhancement
            # F_x(s, alpha) here was reverted.  It worked -- the exchange
            # tracked the target exactly once the basis carried a broad enough
            # null direction -- but it made atomization energies *worse*,
            # 32.95 -> 47.23 kcal/mol.  The reason is physics, not code: a
            # GGA-strength exchange enhancement paired with LSDA correlation
            # over-binds.  SCAN's F_xc actually *decreases* with s because its
            # correlation cancels most of the exchange rise, which is the same
            # reason PW86 exchange was never used with LSDA correlation.
            #
            # Imposing the gradient expansion therefore requires a matched
            # correlation enhancement, not an exchange one alone, and it is not
            # imposed: the second-order coefficient mu = 10/81 of the exchange
            # gradient expansion is not an exact condition of this functional.
            # The function that encoded the reverted target was removed as dead
            # code; the broadened shell family it needed remains.
            # The constant F_1 is now the hydrogenic MEAN of a learned F(s);
            # see single_orbital_enhancement.
            factor = ONE_ELECTRON_ENHANCEMENT if enhancement is None else enhancement[channel]
            target_moment = -factor * FERMI_ENERGY_MOMENT
            amplitude = torch.where(
                direction_moment.abs() > 1.0e-12,
                one_electron[channel] * (target_moment - prior_moment) / safe,
                torch.zeros_like(prior_moment),
            )
            # Clip the amplitude to the feasible set.
            #
            # The positivity line search downstream protects the *network
            # deviation*; it does not protect the analytic prior.  Asking for a
            # large enhancement therefore drove the prior's own pair factor
            # negative -- measured g_min = -1.82 at F_x ~ 1.47 -- because the
            # shell-Gaussian direction has finite range.  Writing the pair
            # factor at sample m as p_m = 1 + (C.B_m)/U and its change per unit
            # amplitude as d_m = (direction.B_m)/U, the requirement g >= 0 is
            #
            #     p_m + A d_m >= 0     for every m,
            #
            # a pair of one-sided bounds: A <= p_m/(-d_m) wherever d_m < 0, and
            # A >= -p_m/d_m wherever d_m > 0.  Clipping to that interval keeps
            # the prior feasible by construction, and where the clip binds the
            # enhancement is simply not fully delivered -- an accuracy cost,
            # never a violated constraint.
            unit = same_unit[channel]
            # the nodes past contact, and the contact curvature (g(0) = g'(0) = 0
            # hold exactly, so g >= 0 there is g''(0) >= 0).  The prior here is
            # the Fermi element, and the direction is fixed, so both sets of row
            # values are the constant vectors built in _build_analytic_buffers.
            if relaxation is None:
                offset = torch.ones_like(self.same_spin_prior_rows)
                offset[-1] = 0.0
            else:
                offset = relaxation[channel]
            pair = offset + self.same_spin_prior_rows / unit
            # The slope d_m is a constant vector, so which rows bound A from
            # above (d_m < 0) and which from below (d_m > 0) is fixed: the two
            # bounds are gathered over constant index sets, scaled by constant
            # 1/|d_m|, instead of masking every row at every point.
            upper = (pair.index_select(-1, self.clip_upper_rows) * self.clip_upper_scale).amin(-1)
            lower = (pair.index_select(-1, self.clip_lower_rows) * self.clip_lower_scale).amax(-1)
            amplitude = torch.maximum(torch.minimum(amplitude, upper), lower)
            prior[channel] = prior[channel] + amplitude.unsqueeze(-1) * direction
            # The prior's positivity margins, R C_prior - l, for the step: the
            # same affine function of the amplitude, so no contraction is needed.
            margins[channel] = (
                unit * offset + self.same_spin_prior_rows
                + amplitude.unsqueeze(-1) * self.null_direction_rows
            )
        return prior, margins

    # ------------------------------------------------------------------
    def forward(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        quadrature_weights: torch.Tensor,
        grid_positions: torch.Tensor | None = None,
        atom_positions: torch.Tensor | None = None,
        invariants: dict[str, torch.Tensor] | None = None,
    ) -> RadialHoleResult:
        from .energy import spin_lda_exchange_energy_density, spin_lda_xc_energy_density

        if rho_up.shape != rho_down.shape:
            raise ValueError("spin densities must have matching shape")
        if quadrature_weights.shape != rho_up.shape:
            raise ValueError("quadrature_weights must match the density grid")
        if torch.any(rho_up < 0.0) or torch.any(rho_down < 0.0):
            raise ValueError("spin densities must be non-negative")
        # A caller that already holds the invariants of these same densities may
        # pass them; they are a pure function of the six inputs.
        if invariants is None:
            invariants = semilocal_invariants(
                rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down
            )
        gate = inhomogeneity_gate(invariants, scale=self.gate_scale)
        # Everything the network controls must be switched off in a one-electron
        # region, where the physics is completely determined.  That includes the
        # hole *scale*: the same-spin energy goes as 1/ell, so a network-driven
        # ell would move the one-electron energy even with the shape frozen.
        one_electron = one_electron_indicator(invariants)
        # The learned terms are gated by (1 - theta) ONLY, not by G as well.
        # The energy blend below multiplies the hole by G again, so a G here made
        # every learned term O(G^2) = O(s^4): the second-order gradient
        # coefficient of exchange was frozen at 0.050 (exact 10/81) for every
        # parameter value.  With the outer blend alone the learned terms enter at
        # O(G) = O(s^2), so that coefficient is learnable, and the uniform-gas
        # limit still holds exactly because the outer G vanishes there.
        learned_gate = 1.0 - one_electron
        # Spin-resolved counterparts, used wherever a SAME-SPIN quantity is
        # produced.  Exchange is diagonal in spin, so E_x decomposes into
        # independent per-spin functionals; anything driving a same-spin channel
        # from the total density destroys that decomposition and with it the
        # Oliver-Perdew relation.
        spin_gate = {
            order: same_spin_gate(invariants, order, scale=self.gate_scale)
            for order in ("up", "down")
        }
        spin_one_electron = {
            order: same_spin_one_electron_indicator(invariants, order)
            for order in ("up", "down")
        }
        spin_learned_gate = {
            order: 1.0 - spin_one_electron[order]
            for order in ("up", "down")
        }

        h_scale, h_corr = {}, {}
        for order, swap in (("up", False), ("down", True)):
            h_scale[order] = self.scaling_encoder(
                same_spin_features(invariants, order, self.feature_map)
            )
            # In exchange-only mode nothing downstream reads the correlation
            # embedding, so the encoder (about half the parameters) is skipped.
            if not self.exchange_only:
                h_corr[order] = self.correlation_encoder(
                    bounded_correlation_features(invariants, swap, self.feature_map)
                )
        if self.nonlocal_block is not None and not self.exchange_only:
            if grid_positions is None or atom_positions is None:
                raise ValueError("the nonlocal block requires grid_positions and atom_positions")
            damping = self.nonlocal_block.dimensionless_damping(invariants)
            for order in ("up", "down"):
                context = self.nonlocal_block(
                    h=h_corr[order],
                    grid_positions=grid_positions,
                    atom_positions=atom_positions,
                    quadrature_weights=quadrature_weights,
                    damping=damping,
                )
                # The nonlocal message enters the CORRELATION branch only.
                #
                # It measures distances in bohr against a fixed cutoff, so it is
                # not covariant under n_gamma(r) = gamma^3 n(gamma r).  The
                # scaling branch drives the hole scale ell and the same-spin
                # exchange shape, which together carry the exact condition
                # E_x[n_gamma] = gamma E_x[n]; adding a non-covariant message to
                # it violated that condition by 6% -- measured, with the rest of
                # the model exact to 1e-16.  Correlation has no such
                # requirement: E_c is genuinely not scaling covariant, and its
                # high-density limit is a constant rather than linear in gamma.
                #
                # Making the cutoff dimensionless instead, x = k_F |r - R_A|,
                # would restore covariance but destroy size consistency: k_F
                # vanishes in the density tail, so every atom in the system
                # would fall inside the cutoff of every vacuum point.  Confining
                # the message to correlation keeps both properties.
                h_corr[order] = h_corr[order] + context
        # The opposite-spin channel is a single, spin-symmetric object, so it is
        # driven by the average of the two spin orderings.
        h_os = None if self.exchange_only else 0.5 * (h_corr["up"] + h_corr["down"])

        bounded_log = lambda head, h, g=None: (  # noqa: E731
            (learned_gate if g is None else g)
            * self.max_log_scale * torch.tanh(head(h).squeeze(-1))
        )
        # The same-spin length is 1/k_F sigma (ell = 1).  A learned ell only
        # stretched the learned correction, which the multi-width basis already
        # spans, and the prior gbar = 1 - f(ell x)^2 is in the basis only at
        # ell = 1: its least-squares fit elsewhere went negative (-0.70 at
        # ell = 0.61) and moved the prior energy by up to 15%.
        scale = {order: torch.ones_like(rho_up) for order in ("up", "down")}
        lam_up = scale["up"] / invariants["kf_up"]
        lam_down = scale["down"] / invariants["kf_down"]
        # The opposite-spin correlation length is set by the TOTAL density, not
        # by the source spin's Fermi wavelength.  That is both the physically
        # correct scale and the cure for a divergence: with lambda ~ 1/k_F sigma
        # the cusp target kappa n lambda^4 blows up as one spin channel empties
        # (measured: |C| ~ 4e4 at n_down = 1e-10), which poisons dE/dn_sigma in
        # exactly the spin-polarized systems the functional must handle.
        scale_os = (
            torch.ones_like(invariants["rho"]) if self.exchange_only
            else torch.exp(bounded_log(self.opposite_scale_head, h_os))
        )
        # invariants["rho"] is floored at the vacuum floor, so this is positive
        kf_total = (3.0 * PI**2 * invariants["rho"]).pow(1.0 / 3.0)
        lam_os = scale_os / kf_total

        rho = invariants["rho"]
        # g(0) is produced as a sigmoid about the analytic anchor, so it lies in
        # (0, 1) identically -- the positivity floor and the "no more correlated
        # than uncorrelated" ceiling both hold for any parameters -- and the
        # head is zero-initialised, so an untrained model is exactly the old
        # analytic prior.  The gate switches it off at the uniform gas.
        # Exchange-only mode has no opposite-spin hole, so its on-top value,
        # cusp ratio, equality rows and analytic seed are not built at all:
        # they were computed and discarded on every call before.
        if self.exchange_only:
            kappa = None
            constraints = {}
        else:
            analytic_on_top = torch.reciprocal(1.0 + invariants["rs"])
            on_top = torch.sigmoid(
                torch.log(analytic_on_top) - torch.log1p(-analytic_on_top)
                + learned_gate * self.on_top_scale
                * torch.tanh(self.on_top_head(h_os).squeeze(-1))
            )
            kappa = coupling_averaged_cusp_ratio(
                invariants, self.lambda_nodes, self.lambda_weights, on_top=on_top
            )
            constraints = {
                "os": self._opposite_spin_constraints(rho, lam_os, kappa),
            }

        # In the exchange-only limit (lambda -> 0 of the adiabatic connection)
        # there is no opposite-spin hole and no cusp, and the anchor must be
        # Slater exchange rather than LSDA: PW92 correlation is not covariant
        # under n_gamma(r) = gamma^3 n(gamma r).  Restricting to the two
        # same-spin channels -- whose constraint rows and targets contain no
        # density at all -- is what makes E_x[n_gamma] = gamma E_x[n] exact.
        if self.exchange_only:
            active = ("uu", "dd")
            anchor = spin_lda_exchange_energy_density(rho_up, rho_down)
        else:
            active = _CHANNELS
            anchor = spin_lda_xc_energy_density(rho_up, rho_down)

        energy_args = (rho_up, rho_down, rho, lam_up, lam_down, lam_os)
        rho_lambda_cube = rho * lam_os.pow(3)
        opposite_seed = None if self.exchange_only else self._analytic_opposite_spin_seed(
            invariants, lam_os, rho_lambda_cube, on_top=on_top
        )
        same_seed = {
            channel: self.same_spin_prior.expand(*rho_up.shape, self.n_basis)
            for channel in ("uu", "dd")
        }
        # Null-space direction: a difference of two shell Gaussians
        # eta_beta ~ x^2 exp(-beta x^2).  Each carries unit charge and vanishes
        # with zero slope at the origin, so the difference has zero charge, zero
        # on-top value and zero cusp -- it lies in the null space of every
        # equality constraint by construction, with no projection needed.
        # The two BROADEST shells, not the broadest and the narrowest.
        #
        # Both elements vanish quadratically at contact, so the difference
        # carries no charge, no on-top value and no cusp whatever pair is
        # chosen.  What differs enormously is how much energy moment it buys per
        # unit of positivity risk.  The same-spin Pauli condition pins g(0) = 0,
        # so the hole already touches zero at contact and any excursion there is
        # immediately infeasible.  Measured as |d.mu| / max|d.B|:
        #
        #     (beta=0.15, beta=8.00)   1.84   negative lobe at x = 0.35
        #     (beta=0.15, beta=0.57)  15.83   negative lobe at x = 1.29
        #
        # The narrow shell peaks at x = beta^{-1/2} = 0.35, squarely inside the
        # Pauli-suppressed region; the broad pair puts both lobes out where
        # g -> 1 and there is room to move.  Choosing them gives 8.6x the usable
        # range at identical constraint cost.
        # (built once, as the buffer null_direction)
        direction = self.null_direction.expand(*rho_up.shape, self.n_basis)
        # the pair-factor unit ell^3/(6 pi^2), needed both by the prior's
        # feasibility clip and by the deviation rescaling below; a constant,
        # since ell = 1
        same_unit = {"uu": SAME_SPIN_PAIR_UNIT, "dd": SAME_SPIN_PAIR_UNIT}
        relaxation = {
            "uu": self._same_spin_relaxation(invariants["s_up"]),
            "dd": self._same_spin_relaxation(invariants["s_down"]),
        }
        prior, margins = self._physical_prior(
            rho_up.shape, rho_up.dtype, rho_up.device, constraints, active,
            same_seed, opposite_seed,
            {"uu": spin_one_electron["up"], "dd": spin_one_electron["down"]},
            direction, same_unit,
            {"uu": self.single_orbital(invariants["s_up"]),
             "dd": self.single_orbital(invariants["s_down"])},
            relaxation,
        )
        baseline_density = self._energy_density(*energy_args, prior)

        # Deviations are expressed in *pair-factor* units.  Two rescalings are
        # needed and both matter:
        #
        #   1/peak_k   unit charge does not bound the pointwise hole -- the peak
        #              amplitudes of the default basis span 3400x -- so without
        #              this one unit of network output means wildly different
        #              hole excursions depending on which element is loaded;
        #   n lambda^3 the pair factor is g = 1 + (sum_k C_k B_k)/(n lambda^3),
        #              and n lambda^3 is 1/(6 pi^2) x ell^3 for the same-spin
        #              channel, so a coefficient of order one corresponds to a
        #              pair-factor change of order 60.
        #
        # Together they make `deviation_scale` the maximum fractional change of
        # the pair factor contributed by a single basis element, which is a
        # quantity with physical meaning and a natural size of ~0.1.  Omitting
        # the second factor leaves the deviation about a thousand times too
        # large, and the positivity line search then clips it to s ~ 1e-3 and
        # the model cannot learn.
        peak = self.basis_peak
        bound = lambda head, h, unit: (  # noqa: E731
            self.deviation_scale * unit * torch.tanh(head(h)) / peak
        )
        # Correlation deviations carry an extra factor 1 - g* = r_s/(1 + r_s),
        # the scale of the prior's own correlation depth.  Bounded in pair-factor
        # units alone they kept an O(1) depth as r_s -> 0, so generic parameters
        # gave E_c[n_gamma] ~ gamma instead of a finite high-density limit.
        rs = invariants["rs"]
        correlation_scale = (rs / (1.0 + rs)).unsqueeze(-1)
        raw = {}
        for channel, order in (("uu", "up"), ("dd", "down")):
            value = bound(self.same_spin_head, h_scale[order], same_unit[channel])
            if not self.exchange_only:
                value = value + correlation_scale * bound(
                    self.same_spin_correlation_head, h_corr[order], same_unit[channel]
                )
            raw[channel] = value
        raw["os"] = (
            torch.zeros_like(prior["os"])
            if self.exchange_only
            else correlation_scale
            * bound(self.opposite_spin_head, h_os, rho_lambda_cube.unsqueeze(-1))
        )

        # In a one-electron region the physics is completely determined: the
        # correlation energy is zero, and the exchange energy is the universal
        # multiple ONE_ELECTRON_ENHANCEMENT of Slater, which the prior already
        # supplies exactly.  The network must therefore have nothing to do
        # there.  Multiplying the gate by (1 - theta_1) is what turns
        # one-electron exactness from a *trained* property into a *structural*
        # one: with the deviation switched off the model is the calibrated
        # prior, for every parameter value.
        # Per-channel gating.  The two same-spin channels use their own spin's
        # gate, so that everything entering E_x^sigma is a functional of
        # n_sigma alone; the opposite-spin channel is a genuinely two-spin
        # object and keeps the total-density gate.
        deviation_gate = {
            "uu": spin_learned_gate["up"].unsqueeze(-1),
            "dd": spin_learned_gate["down"].unsqueeze(-1),
            "os": learned_gate.unsqueeze(-1),
        }

        channels, steps = {}, []
        for channel in _CHANNELS:
            if channel not in active:
                channels[channel] = prior[channel]
                continue
            if channel == "os":
                projected = project_onto_constraint_null_space(
                    raw[channel], constraints[channel][0]
                )
            else:
                projected = raw[channel] @ self.same_spin_null_projector
            deviation = deviation_gate[channel] * projected
            if self.enforce_positivity and channel == "os":
                rows, lower = self._inequalities(channel, scale["up"].pow(3), rho_lambda_cube)
                step = self._feasible_step(prior[channel], deviation, rows, lower)
            elif self.enforce_positivity:
                # The same rows and bounds as _inequalities, with the prior's
                # margins already in hand from _physical_prior.
                p = margins[channel]
                rows = self.same_spin_positivity_rows
                if self.exchange_only:
                    # the exchange energy-moment row, C.mu <= 0 with bound 0
                    # (exchange_only may be switched after construction, so
                    # this row is appended here rather than kept in a buffer)
                    rows = torch.cat([rows, -self.basis_energy_moment.unsqueeze(0)], dim=0)
                    moment_margin = -torch.einsum(
                        "...k,k->...", prior[channel], self.basis_energy_moment
                    )
                    p = torch.cat([p, moment_margin.unsqueeze(-1)], dim=-1)
                d = deviation @ rows.transpose(0, 1)
                step = self._step_from_margins(p, d)
            if self.enforce_positivity:
                steps.append(step)
                deviation = step.unsqueeze(-1) * deviation
            channels[channel] = prior[channel] + deviation

        hole_density = self._energy_density(*energy_args, channels)
        hole_terms = self._energy_density_terms(*energy_args, channels)
        # Gated uniform-limit correction.  The analytic hole shapes reproduce
        # Slater exchange exactly but only approximate the uniform-gas
        # correlation energy, so the energy is interpolated towards LSDA with
        # the same gate that switches off the neural deviation:
        #
        #     e_xc = e_hole + (1 - G)(e_LSDA - e_hole).
        #
        # G vanishes if and only if s = 0 and alpha = 1, so the correction is
        # active only for a genuinely uniform density and is identically zero
        # for every inhomogeneous one.  This buys the exact uniform-gas limit
        # without letting an energy-matching amplitude distort the hole: an
        # earlier version solved for a scalar multiplier on a fixed shape, and
        # the multiplier required to hit LSDA drove the pair factor negative.
        # SPIN-RESOLVED BLEND.  The exchange energy is diagonal in spin, so
        #
        #     E_x[n_up, n_dn] = sum_sigma E_x^sigma[n_sigma]
        #
        # exactly -- that decomposition IS the Oliver-Perdew spin-scaling
        # relation.  A single blend
        #
        #     e = G e_hole + (1 - G) e_anchor
        #
        # destroys it, because G is built from the total density and multiplies
        # an energy density already summed over channels.  Blending each channel
        # against its own anchor with its own gate restores it identically:
        #
        #   e = sum_sigma [ G_sigma h_sigma + (1 - G_sigma) e_x^{S,sigma} ]
        #       + [ G h_os + (1 - G) ( e_anchor - e_x^S ) ] .
        #
        # At a uniform density every gate vanishes and the expression collapses
        # to e_anchor exactly, so the LSDA limit is untouched.  In exchange-only
        # mode the second bracket is absent and each remaining term is a
        # functional of one spin, so spin scaling holds to machine precision.
        slater_up = spin_lda_exchange_energy_density(
            rho_up, torch.zeros_like(rho_down)
        )
        slater_down = spin_lda_exchange_energy_density(
            torch.zeros_like(rho_up), rho_down
        )
        # The two same-spin terms, each a functional of its own spin alone.
        # Built once and used both here and by the per-spin Lieb-Oxford cap
        # below, so the cap acts on exactly the objects the energy is made of.
        # The blend gate opens fully in a single-orbital channel.  There the
        # hole term already carries the exact one-electron calibration F_1, but
        # G_sigma = 1 - e^{-4(1+s^2)} < 1, so the plain blend leaked (1 - G_sigma)
        # of uncalibrated Slater exchange: +0.125 mEh in hydrogen, 0.125 Z mEh
        # for any hydrogenic density, and the same leak in every 1s channel.
        # theta_# = exp[-(alpha_sigma/0.1)^2] is < 4e-44 at alpha = 1, so the
        # uniform-gas limit is untouched, and it reads one spin only, so spin
        # scaling is too.
        blend_gate = {
            order: 1.0 - (1.0 - spin_gate[order]) * (
                1.0 - same_spin_one_electron_indicator(invariants, order, alpha_width=0.1)
            )
            for order in ("up", "down")
        }
        same_spin_terms = (
            (blend_gate["up"] * hole_terms["uu"] + (1.0 - blend_gate["up"]) * slater_up, rho_up),
            (blend_gate["down"] * hole_terms["dd"] + (1.0 - blend_gate["down"]) * slater_down,
             rho_down),
        )
        energy_density = same_spin_terms[0][0] + same_spin_terms[1][0]
        if not self.exchange_only:
            correlation_anchor = anchor - (slater_up + slater_down)
            # One-electron self-correlation freedom: E_c = 0 for any density
            # with a single electron.  The blend alone leaks (1 - G) of the LSDA
            # correlation, and at alpha = 0 G is only 1 - e^{-4(1+s^2)}:
            # measured -0.023 mEh of spurious correlation in hydrogen.  The
            # factor 1 - theta, with the sharp indicator below, is exactly 0
            # where alpha = 0 and |zeta| = 1, and differs from 1 by less than
            # 4e-44 at alpha = 1, so the uniform-gas limit is untouched in
            # double precision; a two-electron singlet (zeta = 0) keeps its
            # correlation, since there theta ~ e^{-100}.
            self_correlation_free = 1.0 - one_electron_indicator(
                invariants, alpha_width=0.1, polarization_width=0.1
            )
            energy_density = energy_density + self_correlation_free * (
                gate * hole_terms["os"] + (1.0 - gate) * correlation_anchor
            )
        # Vacuum contributes nothing to E_xc, so say so exactly.  The semilocal
        # invariants take finite placeholder values there, which would otherwise
        # leave a small but nonzero energy density in empty space; on a radial
        # grid whose outermost cells have volumes of order 1e11 a_0^3 that is
        # not negligible, and it is the mechanism behind every vacuum leak this
        # functional has had.  Masking on the *raw* density removes the whole
        # class at the point where the energy density is finalized.
        # `torch.where` rather than a multiplication, since 0 * NaN is NaN.
        vacuum = (rho_up + rho_down) <= 0.0
        energy_density = torch.where(
            vacuum, torch.zeros_like(energy_density), energy_density
        )
        if self.enforce_lieb_oxford and self.exchange_only:
            # PER SPIN, so that the cap does not undo the spin decomposition.
            #
            # The Lieb-Oxford theorem bounds the exchange of ANY density,
            # including the fully polarized one-channel density n_sigma:
            #
            #     E_x[n_sigma, 0] >= -C_LO int n_sigma^{4/3},
            #     C_LO = 1.6358 (Chan-Handy) = LIEB_OXFORD_FACTOR * 0.73856.
            #
            # Since E_x[n_up, n_dn] = sum_sigma E_x[n_sigma, 0], capping each
            # channel against that bound, pointwise as everywhere else, gives
            #
            #     e_up + e_dn >= -C_LO (n_up^{4/3} + n_dn^{4/3}) >= -C_LO n^{4/3},
            #
            # the last step because t^{4/3} is superadditive.  So the per-spin
            # cap implies the total Lieb-Oxford bound for every polarization and
            # keeps each channel a functional of its own spin.  It is the
            # construction PBE used for kappa: 1 + kappa = 1.804 is C_LO = 1.679
            # measured against polarized Slater exchange; with Chan-Handy the
            # same bound is F_x <= 1.758 against polarized Slater.
            #
            # The previous version capped (1/2) LO(2 e_sigma, 2 n_sigma), i.e.
            # e_sigma >= -2^{1/3} C_LO n_sigma^{4/3}, and claimed it was "at
            # least as strong as the total cap" because "the energy and its LDA
            # reference are additive over spin".  The reference is not additive:
            # (n_up + n_dn)^{4/3} != (1/2) sum_sigma (2 n_sigma)^{4/3} except
            # at zeta = 0.  That cap was weaker than the per-channel bound by
            # exactly 2^{1/3} at every polarization, and weaker than the total
            # bound whenever zeta != 0: at zeta = 1 it admitted F_x = 2.79
            # against unpolarized LDA, where the theorem allows 2.215.
            capped = [
                smooth_lieb_oxford_bound(term, density)
                for term, density in same_spin_terms
            ]
            energy_density = capped[0] + capped[1]
            energy_density = torch.where(
                vacuum, torch.zeros_like(energy_density), energy_density
            )
        elif self.enforce_lieb_oxford:
            # The *raw* total density, not the clamped `invariants["rho"]`.
            # Feeding the clamped density here gives every vacuum cell the
            # constant energy density F_lo/e * e_x^LDA(eps) = -2.5e-11, which is
            # invisible on a normal grid and worth -19 Ha on a radial grid whose
            # tail cells have volumes of order 1e11 a_0^3.
            energy_density = smooth_lieb_oxford_bound(energy_density, rho_up + rho_down)
        if self.enforce_sce_bound and not self.exchange_only:
            # Idea 2: the *density-resolved* form of the Lieb-Oxford bound.
            # Since dW_lambda/dlambda <= 0, every W_lambda exceeds W_infty and
            # so does their average, giving e_xc >= w_infty pointwise.  The
            # conjectured optimal Lieb-Oxford constant is precisely the
            # low-density limit that w_infty encodes, so this replaces a
            # constant multiple of the LDA exchange energy density by the
            # physically correct, density-dependent bound.  A smooth max keeps
            # it differentiable.
            from .sce import sce_energy_density

            total = rho_up + rho_down
            floor = sce_energy_density(total, calibration=self.sce_calibration)
            # The smooth max must be applied ONLY where there is density.  In
            # vacuum both `floor` and `energy_density` are exactly zero, and
            # softplus(0) = log 2, so an unmasked smooth max would deposit
            # `log(2) * softness` in every empty cell -- the same vacuum leak
            # that has bitten this code three times before, arriving by a fourth
            # route.  The softness is set by the magnitude of the bound itself,
            # so where the bound is zero there is nothing to smooth anyway.
            occupied = total > vacuum_floor(total.dtype)
            softness = 1.0e-4 * floor.abs()
            safe = torch.where(occupied, softness, torch.ones_like(softness))
            bounded = floor + torch.nn.functional.softplus(
                (energy_density - floor) / safe
            ) * safe
            energy_density = torch.where(occupied, bounded, energy_density)
        xc_energy = torch.sum(energy_density * quadrature_weights)

        coefficients = torch.stack([channels[c] for c in _CHANNELS], dim=-2)
        contract = lambda vector, moment: torch.einsum("...k,k->...", vector, moment)  # noqa: E731
        same_on_top = torch.stack(
            [
                contract(channels["uu"], self.basis_on_top) / lam_up.pow(3),
                contract(channels["dd"], self.basis_on_top) / lam_down.pow(3),
            ],
            dim=-1,
        )
        pair_factor = 1.0 + contract(channels["os"], self.basis_on_top) / rho_lambda_cube
        slope = contract(channels["os"], self.basis_on_top_slope) / (rho * lam_os.pow(4))
        # no opposite-spin hole in exchange-only mode, hence no cusp condition
        cusp_residual = (
            torch.zeros_like(rho) if kappa is None else slope - kappa * pair_factor
        )

        def min_pair_factor() -> torch.Tensor:
            samples = self.basis_at_samples
            with torch.no_grad():
                # same spin: the margin above the bound, gbar - (1 - <n>/n); it
                # is the pair factor itself where s_sigma = 0
                min_same = torch.stack(
                    [
                        averaged_density_ratio(invariants[f"s_{o}"], self.constraint_samples)
                        + torch.einsum("...k,mk->...m", channels[c], samples)
                        * (6.0 * PI**2)
                        / scale[o].pow(3).unsqueeze(-1)
                        for c, o in (("uu", "up"), ("dd", "down"))
                    ],
                    dim=-1,
                ).amin(dim=(-1, -2))
                min_os = (
                    1.0
                    + torch.einsum("...k,mk->...m", channels["os"], samples)
                    / rho_lambda_cube.unsqueeze(-1)
                ).amin(dim=-1)
                return torch.minimum(min_same, min_os)
        return RadialHoleResult(
            xc_energy=xc_energy,
            xc_energy_density=energy_density,
            baseline_xc_energy=torch.sum(baseline_density * quadrature_weights),
            coefficients=coefficients,
            scale_factor=torch.stack([scale["up"], scale["down"], scale_os], dim=-1),
            hole_scale=torch.stack([lam_up, lam_down, lam_os], dim=-1),
            inhomogeneity_gate=gate,
            hole_charge=coefficients.sum(dim=-1),
            same_spin_on_top=same_on_top,
            opposite_spin_pair_factor=pair_factor,
            cusp_residual=cusp_residual,
            feasible_step=(
                torch.stack(steps, dim=-1).amin(dim=-1)
                if steps
                else torch.ones_like(rho)
            ),
            min_pair_factor_fn=min_pair_factor,
        )
