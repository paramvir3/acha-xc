"""Derive the rational form of attn_dft.bounded_mgga.bathtub_upper_bound.

The exact bound solves, for a = 2 s,

    (X cosh(aX) - sinh(aX)/a) / a^2 = 3 pi / 2,    U = (4/9) (cosh(aX) - 1) / a^2.

This script solves it on s in [0, 4], fits a ratio of cubics in t = s^2/(1+s^2)
by Sanathanan-Koerner iteration and least squares, scales the fit up by its
largest deficit, checks the result against a direct integration of the hole,
and prints the coefficients.  Run from the repository root:

    python scripts/derive_bathtub_bound.py
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares

S_MAX = 4.0
DEGREE = 3


def radius(s: float) -> float:
    a = 2.0 * s
    def charge(x: float) -> float:
        return (x * math.cosh(a * x) - math.sinh(a * x) / a) / a**2 - 1.5 * math.pi
    return brentq(charge, 1e-12, (4.5 * math.pi) ** (1.0 / 3.0) * 1.0001, xtol=1e-16, rtol=1e-15)


def exact_bound(s: float) -> float:
    if s < 5e-7:
        return (2.0 / 9.0) * (4.5 * math.pi) ** (2.0 / 3.0)
    a = 2.0 * s
    return (4.0 / 9.0) * (math.cosh(a * radius(s)) - 1.0) / a**2


def integrated_bound(s: float) -> tuple[float, float]:
    """Hole charge and F from direct quadrature, in units of k_F."""
    density, b, r = 1.0 / (6.0 * math.pi**2), 2.0 * s, radius(s)
    def averaged(u: float) -> float:
        return density * (math.sinh(b * u) / (b * u) if u > 0.0 else 1.0)
    charge = quad(lambda u: 4.0 * math.pi * u * u * averaged(u), 0.0, r, epsabs=1e-14, epsrel=1e-13)[0]
    energy = -0.5 * quad(lambda u: 4.0 * math.pi * u * averaged(u), 0.0, r, epsabs=1e-14, epsrel=1e-13)[0]
    return charge, energy / (-3.0 / (4.0 * math.pi))


def main() -> None:
    s = np.concatenate([np.linspace(0.0, S_MAX, 2001), np.geomspace(1e-4, 1e-1, 100)])
    target = np.array([exact_bound(v) for v in s])
    t = s * s / (1.0 + s * s)
    powers = np.vstack([t**k for k in range(1, DEGREE + 1)]).T
    # Sanathanan-Koerner: p(t) - U q(t) = 0 weighted by 1/(U q_previous)
    previous = np.ones_like(t)
    for _ in range(30):
        weight = 1.0 / (target * previous)
        system = np.hstack([powers, -target[:, None] * powers]) * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(system, (target - target[0]) * weight, rcond=None)
        previous = 1.0 + powers @ coefficients[DEGREE:]

    def model(c: np.ndarray, x: np.ndarray) -> np.ndarray:
        numerator = np.polyval(np.concatenate([[target[0]], c[:DEGREE]])[::-1], x)
        return numerator / np.polyval(np.concatenate([[1.0], c[DEGREE:]])[::-1], x)

    fit = least_squares(lambda c: model(c, t) / target - 1.0, coefficients,
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000).x
    dense = np.concatenate([np.linspace(0.0, S_MAX, 40001), np.geomspace(1e-6, 1e-1, 500)])
    exact = np.array([exact_bound(v) for v in dense])
    relative = model(fit, dense * dense / (1.0 + dense * dense)) / exact - 1.0
    scale = (1.0 + 1e-6) / (1.0 + relative.min())
    relative = (1.0 + relative) * scale - 1.0
    numerator = np.concatenate([[target[0]], fit[:DEGREE]]) * scale
    denominator = np.concatenate([[1.0], fit[DEGREE:]])
    everywhere = np.linspace(0.0, 1.0, 20001)
    values = np.polyval(numerator[::-1], everywhere) / np.polyval(denominator[::-1], everywhere)
    for v in (0.3, 1.0, 2.5):
        charge, enhancement = integrated_bound(v)
        print(f"s = {v}: hole charge {charge:.12f}, F by quadrature {enhancement:.10f}, closed form {exact_bound(v):.10f}")
    print(f"fit / exact - 1 on s <= {S_MAX}: {relative.min():.2e} to {relative.max():.2e}")
    print(f"monotone on t in [0, 1]: {bool(np.all(np.diff(values) > 0))}; "
          f"smallest denominator {np.polyval(denominator[::-1], everywhere).min():.4f}; U(s -> inf) = {values[-1]:.4f}")
    print("BATHTUB_NUMERATOR =", tuple(float(x) for x in numerator))
    print("BATHTUB_DENOMINATOR =", tuple(float(x) for x in denominator))


if __name__ == "__main__":
    main()
