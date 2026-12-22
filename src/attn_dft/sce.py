r"""The strictly-correlated-electron (SCE) limit of the adiabatic connection.

Along the adiabatic connection
:math:`W_\lambda[n]=\langle\Psi_\lambda|\hat V_{ee}|\Psi_\lambda\rangle-U[n]`
the integrand is monotonically decreasing in :math:`\lambda`, so

.. math::

    W_\infty[n]\ \le\ E_{\rm xc}[n]\ \le\ W_0[n]=E_x^{\rm exact}[n].

Both bounds are computable.  The upper one is Fock exchange; the lower one is
the :math:`\lambda\to\infty` limit, in which the electrons become *strictly
correlated*: their positions are deterministic functions of one another, and
:math:`W_\infty` is the solution of a multi-marginal optimal-transport problem
with Coulomb cost (Buttazzo, De Pascale and Gori-Giorgi 2012; Cotar, Friesecke
and Kluppelberg 2013).

This module supplies three things:

* the **point-charge-plus (PC)** local model of :math:`W_\infty`, which is
  cheap, semilocal and sufficient for a lower bound on the energy density;
* the **exact spherical SCE** for two electrons, via co-motion functions,
  which is a genuine reference with no fitted content;
* the **SCE hole**, which is the :math:`\Phi\to0` endpoint of the
  adiabatic-connection interpolation of :mod:`attn_dft.ac_interpolation`.

Why the PC model has the form it does
-------------------------------------
In the strong-coupling limit an electron at :math:`\mathbf r` pushes the others
completely out of a sphere that contains exactly one electron,

.. math::  \tfrac{4\pi}{3}R^3n(\mathbf r)=1 \ \Longrightarrow\ R=r_s .

The electrostatics is that of a point charge at the centre of a uniformly
charged sphere carrying the compensating charge: the point-sphere interaction is
:math:`-3/(2R)` and the sphere self-energy is :math:`+3/(5R)`, giving

.. math::  -\frac{3}{2R}+\frac{3}{5R}=-\frac{9}{10R},

so the energy density is

.. math::

    w_\infty^{\rm PC}(\mathbf r)
    = -\tfrac{9}{10}\left(\tfrac{4\pi}{3}\right)^{1/3}n^{4/3}
    = -1.45079\,n^{4/3}.

Per electron this is exactly :math:`\varepsilon_\infty=-9/(10\,r_s)`, since
:math:`R=r_s` and the two factors :math:`(4\pi/3)^{1/3}` and
:math:`(3/4\pi)^{1/3}` cancel identically.  The exact low-density
(Wigner-crystal) value is :math:`-0.89593/r_s`, so the PC model *overbinds by
0.45 %*.  That matters when the quantity is used as a hard lower
bound, and :func:`sce_energy_density` therefore offers the Wigner calibration.
"""

from __future__ import annotations

import math

import torch

from .constants import PI
from .energy import screened_power, vacuum_floor

#: ``-(9/10)(4 pi/3)^(1/3)``: the point-charge-plus coefficient of ``n^(4/3)``.
PC_COEFFICIENT = 0.9 * (4.0 * PI / 3.0) ** (1.0 / 3.0)

#: ``-9/(10 r_s)`` per electron.  The value is exactly ``0.9``: the factors
#: ``(4 pi/3)^(1/3)`` from the coefficient and ``(3/4 pi)^(1/3)`` from
#: ``n^(1/3) = (3/4 pi)^(1/3)/r_s`` cancel identically.
PC_PER_ELECTRON = PC_COEFFICIENT * (3.0 / (4.0 * PI)) ** (1.0 / 3.0)

#: Low-density limit of the exact uniform-gas XC energy per electron, from the
#: bcc Wigner crystal: ``eps_xc -> -0.89593/r_s``.  The PC model gives
#: exactly ``-0.9/r_s`` (see PC_PER_ELECTRON) -- 0.45 % too deep.
WIGNER_PER_ELECTRON = 0.89593


def sce_energy_density(
    rho: torch.Tensor,
    calibration: str = "wigner",
) -> torch.Tensor:
    r"""Local strong-coupling energy density :math:`w_\infty(\mathbf r)`.

    ``calibration``
        ``"pc"``      the bare point-charge-plus value ``-1.45079 n^{4/3}``;
        ``"wigner"``  rescaled so that ``eps_infty = -0.89593/r_s``, the exact
                      bcc Wigner-crystal limit.  **Use this whenever the result
                      is a bound**: the PC model overbinds by 0.45 %, and a
                      lower bound that is 0.45 % too deep can exclude the true
                      energy.

    Vanishes exactly in vacuum -- see :func:`attn_dft.energy.screened_power`.
    """

    if calibration not in {"pc", "wigner"}:
        raise ValueError("calibration must be 'pc' or 'wigner'")
    coefficient = PC_COEFFICIENT
    if calibration == "wigner":
        coefficient *= WIGNER_PER_ELECTRON / PC_PER_ELECTRON
    # No eps parameter.  It used to take one and ignore it, so callers wrote
    # eps=self.eps believing they controlled the vacuum behaviour of the
    # strong-coupling limit; changing it by twenty-seven orders of magnitude
    # changed nothing.  Wiring it through to screened_power is NOT the fix and
    # was tried: the callers' eps is DEFAULT_EPS = 1e-7, the clamp used for the
    # semilocal invariants, whereas screened_power's floor is the vacuum
    # density 1e-30.  Raising the floor by twenty-three orders of magnitude
    # zeroes w_infty across the density tail and produces NaN inside an SCF.
    # The two epsilons are different physical quantities and the argument was
    # simply wrong; it is removed rather than connected.
    return -coefficient * screened_power(rho, 4.0 / 3.0)


def sce_hole_radius(rho: torch.Tensor, floor: float | None = None) -> torch.Tensor:
    r"""Radius of the fully depleted SCE hole, ``R = r_s = (3/4 pi n)^{1/3}``.

    The density is floored at the vacuum floor only, so ``R`` is the true
    Wigner--Seitz radius across the whole tail; an earlier 1e-7 floor capped it
    at 13.4 bohr.
    """

    if floor is None:
        floor = vacuum_floor(rho.dtype)
    return (3.0 / (4.0 * PI * torch.clamp(rho, min=floor))).pow(1.0 / 3.0)


def sce_pair_factor(rho: torch.Tensor, u: torch.Tensor, sharpness: float = 12.0) -> torch.Tensor:
    r"""Pair correlation factor of the SCE hole, smoothed for differentiability.

    The strong-coupling hole is a step: the other electrons are excluded
    completely from ``u < R`` and unperturbed beyond,

    .. math::  \bar g_\infty(u)=\theta(u-R),\qquad R=r_s .

    Its charge is ``-n (4 pi/3) R^3 = -1`` by construction of ``R``, its on-top
    value is zero, and it lies in ``[0,1]`` -- so it is a *physical* hole and is
    admissible as an endpoint of a convex interpolation.

    A hard step is not differentiable, so we use a logistic of width
    ``R/sharpness``.  That smearing changes the enclosed charge by a known
    amount: with ``x = u/R``,

    .. math::

        \int_0^\infty x^2\left[1-\sigma(s(x-1))\right]dx
        = \frac13 + \frac{\pi^2}{3s^2} + O(s^{-4}),

    a relative excess of ``pi^2/s^2`` -- 6.85 % at ``s = 12``, which is not
    negligible.  We therefore contract the radius by
    ``(1+pi^2/s^2)^{-1/3}`` so that the *smoothed* hole carries unit charge to
    this order.  The residual is ``O(s^{-4})`` and the moment rows of
    :func:`sce_hole_coefficients` remove it entirely.
    """

    radius = sce_hole_radius(rho).unsqueeze(-1)
    radius = radius * (1.0 + PI**2 / sharpness**2) ** (-1.0 / 3.0)
    return torch.sigmoid(sharpness * (u / radius - 1.0))


def sce_hole_coefficients(
    rho: torch.Tensor,
    scaled_samples: torch.Tensor,
    hole_scale: torch.Tensor,
    pseudo_inverse: torch.Tensor,
    moment_weight: float,
    on_top_target: torch.Tensor | None = None,
    sharpness: float = 12.0,
) -> torch.Tensor:
    r"""Fit the SCE hole onto the radial basis.

    The hole is represented as
    ``h = lambda^{-3} sum_k C_k B_k(u/lambda)``, so with
    ``g = 1 + (sum_k C_k B_k)/(n lambda^3)`` the target for the fit is

    .. math::  \sum_k C_kB_k(x_m) = n\lambda^3\left[\bar g_\infty(\lambda x_m)-1\right].

    As elsewhere in this package the design matrix carries the analytic moment
    conditions -- charge ``-1``, the on-top value, and zero cusp slope (the SCE
    hole is flat at the origin) -- at high weight, so the subsequent equality
    projection is a small correction rather than a large one.
    """

    rho_lambda_cube = rho * hole_scale.pow(3)
    u = hole_scale.unsqueeze(-1) * scaled_samples
    shape_target = rho_lambda_cube.unsqueeze(-1) * (
        sce_pair_factor(rho, u, sharpness=sharpness) - 1.0
    )
    on_top = (
        torch.zeros_like(rho_lambda_cube) if on_top_target is None else on_top_target
    )
    moments = torch.stack(
        [
            -moment_weight * torch.ones_like(rho_lambda_cube),   # charge = -1
            moment_weight * rho_lambda_cube * (on_top - 1.0),    # on-top value
            torch.zeros_like(rho_lambda_cube),                   # flat at u = 0
        ],
        dim=-1,
    )
    target = torch.cat([shape_target, moments], dim=-1)
    return torch.einsum("km,...m->...k", pseudo_inverse, target)


# ----------------------------------------------------------------------
# exact SCE for two electrons in a spherical density
# ----------------------------------------------------------------------
def cumulative_electron_number(
    radius: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    r"""``N_e(r) = int_0^r 4 pi s^2 n(s) ds`` by cumulative trapezoid."""

    if radius.ndim != 1 or rho.shape != radius.shape:
        raise ValueError("radius and rho must be matching one-dimensional tensors")
    integrand = 4.0 * PI * radius.pow(2) * rho
    widths = radius[1:] - radius[:-1]
    increments = 0.5 * widths * (integrand[1:] + integrand[:-1])
    return torch.cat([torch.zeros(1, dtype=rho.dtype, device=rho.device), increments.cumsum(0)])


def two_electron_comotion(
    radius: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    r"""Co-motion function of a spherical two-electron density.

    For :math:`N=2` the strictly-correlated state places the two electrons on
    opposite sides of the nucleus, and the map :math:`r\mapsto f(r)` is fixed by
    conservation of electron number,

    .. math::

        N_e(f(r)) = 2 - N_e(r) .

    With two electrons the optimal configuration is antipodal, so the
    interelectronic distance is :math:`r+f(r)`, and the cost :math:`1/(r+f)`
    is a convex function of :math:`r+f`.  By the rearrangement inequality the
    optimal radial map is therefore *anti-monotone* -- the nearer one electron
    is to the nucleus, the farther out the other -- which is the map above
    (Seidl, PRA 60, 4387 (1999); Seidl, Gori-Giorgi and Savin, PRA 75,
    042511 (2007)).  An earlier version used the shift
    :math:`N_e(f)=N_e(r)\pm1`, which preserves the measure but is not
    optimal: it put :math:`W_\infty` of a hydrogenic He density 52 mEh above
    the true minimum.
    """

    ne = cumulative_electron_number(radius, rho)
    total = ne[-1]
    if not torch.isclose(total, torch.full_like(total, 2.0), atol=1.0e-3):
        raise ValueError(
            f"two_electron_comotion requires a two-electron density; got N = {float(total):.6g}"
        )
    target = 2.0 - ne
    # invert N_e by monotone interpolation: N_e is strictly increasing
    index = torch.searchsorted(ne.contiguous(), target.contiguous().clamp(ne[0], ne[-1]))
    index = index.clamp(1, radius.shape[0] - 1)
    lo, hi = index - 1, index
    span = (ne[hi] - ne[lo]).clamp(min=1.0e-30)
    fraction = ((target - ne[lo]) / span).clamp(0.0, 1.0)
    return radius[lo] + fraction * (radius[hi] - radius[lo])


def _enclosing_radius(ne: torch.Tensor, radius: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Radius enclosing ``count`` electrons, by linear inversion of ``N_e(r)``."""

    target = count.clamp(float(ne[0]), float(ne[-1]))
    index = torch.searchsorted(ne.contiguous(), target.contiguous()).clamp(1, radius.shape[0] - 1)
    lo, hi = index - 1, index
    span = (ne[hi] - ne[lo]).clamp(min=1.0e-300)
    weight = ((target - ne[lo]) / span).clamp(0.0, 1.0)
    return radius[lo] + weight * (radius[hi] - radius[lo])


def spherical_hartree_energy(radius: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    r"""``U = (1/2) int n v_H`` for a spherical density, by the shell formula.

    .. math::

        U=\frac12\int_0^\infty 4\pi r^2n(r)\left[\frac{N_e(r)}{r}
          +\int_r^\infty 4\pi s\,n(s)\,ds\right]dr ,

    every integral by the trapezoid rule on the given (possibly non-uniform)
    radial grid, so the result converges at second order.

    An earlier version computed the outer integral with the interval widths
    shifted by one place.  On a uniform grid that is harmless; on the
    logarithmic grids one uses for atoms it is a first-order error, measured
    as 2.4e-3 Eh (1.5 kcal/mol) on 4000 points for two electrons in a 1s
    orbital, where the exact value is 5Z/4.
    """

    ne = cumulative_electron_number(radius, rho)
    shell = 4.0 * PI * radius.pow(2) * rho
    outer_integrand = 4.0 * PI * radius * rho
    dr = radius[1:] - radius[:-1]
    segments = 0.5 * (outer_integrand[1:] + outer_integrand[:-1]) * dr
    # outer[i] = int_{r_i}^{r_max}: a reversed cumulative sum of the segments
    outer = torch.cat([
        torch.flip(torch.cumsum(torch.flip(segments, [0]), 0), [0]),
        torch.zeros(1, dtype=rho.dtype, device=rho.device),
    ])
    potential = ne / radius.clamp(min=1.0e-30) + outer
    integrand = shell * potential
    return 0.5 * torch.sum(0.5 * (integrand[1:] + integrand[:-1]) * dr)


def exact_two_electron_sce(
    radius: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    r"""``W_infty = V_ee^{SCE} - U`` for a spherical two-electron density.

    .. math::

        V_{ee}^{\rm SCE}
        = \frac12\int d\mathbf r\, n(\mathbf r)\,\frac{1}{|\mathbf r-\mathbf f(\mathbf r)|}
        = \frac12\int_0^\infty 4\pi r^2 n(r)\,\frac{dr}{r+f(r)}
        = \int_0^1\frac{dN}{a(N)+a(2-N)} ,

    the antipodal arrangement giving :math:`|\mathbf r-\mathbf f|=r+f`, and
    :math:`a(N)` the radius enclosing :math:`N` electrons.  The last form is
    the one evaluated: it converges at second order on any radial grid.  The
    Hartree energy of the same spherical density is subtracted with the standard
    shell formula

    .. math::

        U=\frac12\int_0^\infty 4\pi r^2n(r)\left[\frac{N_e(r)}{r}
          +\int_r^\infty 4\pi s\,n(s)\,ds\right]dr .

    Returns ``W_infty`` in Hartree.  No fitted content whatsoever, which is what
    makes this useful as free training data (idea 4).
    """

    # Integrated in the electron number rather than in r.  With a(N) the
    # radius enclosing N electrons, f(a(N)) = a(2 - N), and the two halves of
    # the r integral are the same pairs counted twice, so
    #
    #     V_ee^SCE = (1/2) int_0^2 dN / (a(N) + f(a(N))) = int_0^1 dN / (a(N) + a(2 - N)).
    #
    # Integrating in N converges at second order on any radial grid.  (In r,
    # the earlier shift map jumped where N_e(r) = 1; the anti-monotone map is
    # continuous, with f(a(1)) = a(1).)
    ne = cumulative_electron_number(radius, rho)
    if not torch.isclose(ne[-1], torch.full_like(ne[-1], 2.0), atol=1.0e-3):
        raise ValueError(f"exact_two_electron_sce requires two electrons; got N = {float(ne[-1]):.6g}")
    samples = radius.shape[0]
    fraction = (torch.arange(samples, dtype=rho.dtype, device=rho.device) + 0.5) / samples
    inner = _enclosing_radius(ne, radius, fraction)
    outer = _enclosing_radius(ne, radius, 2.0 - fraction)
    vee = torch.mean(torch.reciprocal((inner + outer).clamp(min=1.0e-30)))
    hartree = spherical_hartree_energy(radius, rho)
    return vee - hartree


def sce_lower_bound_residual(
    energy_density: torch.Tensor,
    rho: torch.Tensor,
    calibration: str = "wigner",
) -> torch.Tensor:
    r"""``e_xc - w_infty``, which must be non-negative.

    Because :math:`\partial W_\lambda/\partial\lambda\le0`, every
    :math:`W_\lambda` exceeds :math:`W_\infty`, hence so does their average:

    .. math::  E_{\rm xc}=\int_0^1W_\lambda\,d\lambda\ \ge\ W_\infty .

    That inequality is a theorem for the integrals.  Applied pointwise to
    energy densities, as this residual measures it, it is a modelling choice:
    no monotonicity theorem is known for a local integrand, and
    :math:`w_\infty` here is the point-charge-plus model.  With the Wigner
    calibration its coefficient is the conjectured optimal Lieb--Oxford
    constant, so the pointwise floor is stronger than the proven bound and
    rests on that conjecture.
    """

    return energy_density - sce_energy_density(rho, calibration=calibration)


def correlation_strength(
    exchange_energy_density: torch.Tensor,
    rho: torch.Tensor,
    calibration: str = "wigner",
) -> torch.Tensor:
    r"""Dimensionless strong-correlation coordinate (idea 3).

    .. math::

        \eta(\mathbf r)=\frac{w_0(\mathbf r)-w_\infty(\mathbf r)}{|w_0(\mathbf r)|}

    ``eta`` measures how far apart the two ends of the adiabatic connection are,
    relative to the exchange scale.  It is small where exchange dominates and
    large where the strong-coupling limit is far from exchange -- that is, where
    correlation is strong.  Nothing in the usual descriptor set
    ``(r_s, zeta, s, alpha)`` carries this information, because it requires
    knowing :math:`w_\infty`.

    For the uniform gas, per electron, :math:`w_\infty=-0.89593/r_s` with the
    Wigner calibration and :math:`w_0=-0.45817\,\phi(\zeta)/r_s`, with
    :math:`\phi=\tfrac12[(1+\zeta)^{4/3}+(1-\zeta)^{4/3}]`.  So :math:`\eta` is
    independent of the density -- it is exactly scale invariant -- and depends
    only on the polarization: :math:`\eta=0.9555` unpolarized and
    :math:`0.5521` fully polarized (mapped values 0.4886 and 0.3557).  It
    becomes informative away from uniformity, where the exchange energy
    density departs from its LDA value.

    Returned mapped into ``[0,1)`` as ``eta/(1+eta)`` so that it is bounded like
    every other descriptor.
    """

    infinity = sce_energy_density(rho, calibration=calibration)
    # A ratio of two energy densities, so it is scale free -- provided the
    # denominator is not floored at an absolute value.  An earlier version used
    # max(|w_0|, 1e-7), reached below n ~ 1e-5, which drove eta towards zero
    # across every molecular tail.  In vacuum both vanish and eta is set to 0.
    #
    # Computed WITHOUT dividing by w_0.  For w_0 < 0 the mapped value is exactly
    #
    #     eta / (1 + eta) = 1 - w_0 / w_inf ,      since eta = w_inf/w_0 - 1 .
    #
    # The earlier form divided by -w_0, which tends to zero wherever the
    # Lieb-Oxford lower branch drives the exchange energy density towards 0^-;
    # its backward pass then overflowed and met a zero cotangent, and
    # randomized models returned NaN potentials with finite energies on real
    # molecules.  w_inf = -c n^{4/3} vanishes only in vacuum, which is masked.
    present = (exchange_energy_density < 0.0) & (infinity < 0.0)
    safe_infinity = torch.where(present, infinity, -torch.ones_like(infinity))
    mapped = torch.where(
        present,
        1.0 - exchange_energy_density / safe_infinity,
        torch.zeros_like(exchange_energy_density),
    )
    return mapped.clamp(min=0.0, max=1.0)


# Zero-point coefficient of the point-charge-plus model, derived below.
#   c = (3/4) (4 pi/3)^{1/2} = 1.5349901...
ZERO_POINT_COEFFICIENT = 0.75 * (4.0 * PI / 3.0) ** 0.5


def sce_zero_point_energy_density(
    rho: torch.Tensor,
    coefficient: float = ZERO_POINT_COEFFICIENT,
    floor: float | None = None,
) -> torch.Tensor:
    r"""Return :math:`w_\infty'`, the leading correction to the SCE limit.

    Derivation (point-charge-plus model)
    ------------------------------------
    The result is the gradient-free coefficient :math:`C=\sqrt{3\pi}/2` of the
    point-charge-plus model of Seidl, Perdew and Kurth, Phys. Rev. A 62,
    012502 (2000); the derivation is reproduced here, not new.  Their
    gradient correction to :math:`W_\infty'` is not included.

    Each electron occupies a neutral cell of radius
    :math:`R_s=\left(3/4\pi n\right)^{1/3}` containing a uniform positive
    charge :math:`+1`.  By Gauss's law the field inside a uniformly charged
    sphere at displacement :math:`u` from the centre is :math:`E(u)=u/R_s^3`,
    so the electron sees a purely **harmonic** restoring potential
    :math:`V(u)=u^2/2R_s^3`.  In atomic units :math:`m=1`, hence

    .. math::  \omega = R_s^{-3/2} = \left(\tfrac{4\pi}{3}n\right)^{1/2},

    and a three-dimensional isotropic oscillator has zero-point energy
    :math:`\mathrm{ZPE}_1=\tfrac32\omega` per electron.

    The zero-point energy is **not** :math:`W_\infty'`; half of it is.  With
    :math:`F_\lambda[n]=\min_{\Psi\to n}\langle\Psi|T+\lambda V_{ee}|\Psi\rangle`,
    the Hellmann--Feynman theorem gives
    :math:`W_\lambda=\partial_\lambda F_\lambda-U`.  At large :math:`\lambda`
    the curvature of :math:`\lambda V_{ee}` about the strictly-correlated
    minimum is :math:`\lambda k_1`, so the frequencies are
    :math:`\Omega=\sqrt\lambda\,\omega_1` and

    .. math::

        F_\lambda = \lambda V_{ee}^{\rm SCE}
                   + \sqrt\lambda\,\mathrm{ZPE}_1 + O(1),
        \qquad
        \partial_\lambda F_\lambda
          = V_{ee}^{\rm SCE} + \tfrac12\lambda^{-1/2}\mathrm{ZPE}_1 .

    Hence :math:`W_\infty'=\tfrac12\mathrm{ZPE}_1=\tfrac34\omega` per
    electron, and

    .. math::

        w_\infty'(\mathbf r)
        = \tfrac34\left(\tfrac{4\pi}{3}\right)^{1/2} n(\mathbf r)^{3/2}
        = 1.5349901\,n^{3/2}.

    An earlier version of this module used :math:`\mathrm{ZPE}_1` itself and
    was therefore a factor of two too large.  That is consistent with what was
    observed downstream: the learned weight on the three-point anchor settled at
    :math:`-0.0097`, i.e. the network switched the anchor off, which is what it
    should do when handed a systematically wrong endpoint.

    The exponent is fixed independently by uniform scaling: under
    :math:`n_\gamma(\mathbf r)=\gamma^3n(\gamma\mathbf r)` one needs
    :math:`W_\infty'[n_\gamma]=\gamma^{3/2}W_\infty'[n]`, and
    :math:`\int n^{3/2}` is the unique power with that behaviour.  So the
    :math:`n^{3/2}` form is certain; only the prefactor depends on the model.

    The partition between the kinetic and interaction pieces of
    :math:`W_\lambda` is precisely what the Hellmann--Feynman step above
    settles, and it is the step the earlier version omitted.  The coefficient
    remains exposed as ``coefficient`` so the value can be overridden, and it
    still enters the model only as a *descriptor*, never as an imposed
    constraint, so it can cost accuracy but can never violate an exact
    condition.
    """

    if coefficient < 0.0:
        raise ValueError("the zero-point coefficient must be non-negative")
    return coefficient * screened_power(rho, 1.5, floor=floor)


def interpolation_shape_from_endpoints(
    w0: torch.Tensor,
    w_inf: torch.Tensor,
    w_inf_prime: torch.Tensor,
) -> torch.Tensor:
    r"""Fix the interpolation parameter :math:`a` from three exact endpoints.

    The shape used throughout this code,
    :math:`w_\lambda=w_\infty+(w_0-w_\infty)(1+a\lambda)^{-1/2}`, already has
    the correct strong-coupling *form*: expanding as :math:`\lambda\to\infty`,

    .. math::

        w_\lambda \longrightarrow w_\infty
          + \frac{w_0-w_\infty}{\sqrt{a}}\,\lambda^{-1/2},

    which is exactly the :math:`\lambda^{-1/2}` tail the strong-coupling
    expansion predicts.  Matching its coefficient to :math:`w_\infty'`
    **determines** :math:`a` with no free parameter at all:

    .. math::

        \boxed{\;a = \left(\frac{w_0-w_\infty}{w_\infty'}\right)^{2}\;}

    Both endpoints are then satisfied together with the leading approach to the
    strong-coupling one -- a three-point interpolation of the ISI family, where
    the two-point form fixes only two.  This is the information a semilocal
    functional has no other way of seeing, and it is what governs static
    correlation: a stretched bond has a large :math:`w_0-w_\infty` and is driven
    towards the strongly correlated end of the curve.

    Returns :math:`a\ge0`; the degenerate case :math:`w_\infty'=0` (vacuum)
    returns :math:`0`, for which :math:`\Phi=1` and the functional collapses to
    its :math:`\lambda\to0` endpoint, as it must where there is nothing to
    correlate.
    """

    # w'_inf is exactly zero in vacuum (screened_power), and the test is for
    # that, not for an absolute threshold: an earlier caller passed 1e-7, which
    # w'_inf = 1.535 n^{3/2} falls below at n ~ 5e-5, switching the three-point
    # interpolation off across every molecular tail.
    present = w_inf_prime > 0.0
    span = (w0 - w_inf).clamp(min=0.0)
    safe = torch.where(present, w_inf_prime, torch.ones_like(w_inf_prime))
    ratio = torch.where(present, span / safe, torch.zeros_like(span))
    return ratio.pow(2)
