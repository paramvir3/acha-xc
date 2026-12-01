r"""Contact conditions, correlation sign and dense-grid positivity of the hole.

Phase 1, item 2 of the November 2026 review:

* The same-spin pair density starts at ``u^2``: zero slope is an equality,
  and with ``g(0) = g'(0) = 0`` positivity near contact is ``g''(0) >= 0``.
* The opposite-spin hole is pure correlation, so ``e_c^{os} <= 0``.
* The same-spin bound is pair-density positivity against a semilocal
  averaged density, ``gbar >= 1 - sinh(z)/z``, ``z = 2 s x``; it reduces to
  ``gbar >= 0`` at ``s = 0`` and admits the exact hydrogen exchange hole.
* The bound is certified on a dense grid in ``x``, not only at the nodes it is
  imposed on.  The untrained prior is non-negative everywhere; random
  parameters keep the margin above ``-2e-3`` between nodes (the pair factor
  was ``-0.38`` with evenly spaced nodes and no curvature row).
"""

import math
import unittest

import torch

from attn_dft.model import ACHARadialHoleFunctional
from attn_dft.radial_hole import (
    averaged_density_ratio,
    fermi_hole_shape_factor,
    make_radial_hole_basis,
    same_spin_one_electron_indicator,
    semilocal_invariants,
)

PI = math.pi


def _grid(points: int = 1500, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    rho_up = torch.rand(points, generator=g, dtype=torch.float64) ** 3 + 1.0e-4
    rho_down = torch.rand(points, generator=g, dtype=torch.float64) ** 3 + 1.0e-4
    grad_up = 0.5 * torch.randn(points, 3, generator=g, dtype=torch.float64) * rho_up[:, None]
    grad_down = 0.5 * torch.randn(points, 3, generator=g, dtype=torch.float64) * rho_down[:, None]
    uniform = lambda n: 0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * n ** (5.0 / 3.0)  # noqa: E731
    tau_up = (grad_up**2).sum(-1) / (8.0 * rho_up) + 3.0 * uniform(rho_up) * torch.rand(
        points, generator=g, dtype=torch.float64)
    tau_down = (grad_down**2).sum(-1) / (8.0 * rho_down) + 3.0 * uniform(rho_down) * torch.rand(
        points, generator=g, dtype=torch.float64)
    return dict(rho_up=rho_up, rho_down=rho_down, grad_rho_up=grad_up, grad_rho_down=grad_down,
                tau_up=tau_up, tau_down=tau_down,
                quadrature_weights=torch.full((points,), 1.0e-3, dtype=torch.float64),
                grid_positions=torch.zeros(points, 3, dtype=torch.float64))


def _model(exchange_only: bool, seed: int | None) -> ACHARadialHoleFunctional:
    torch.manual_seed(0)
    model = ACHARadialHoleFunctional(hidden_dim=32, num_layers=2, exchange_only=exchange_only,
                                     use_dispersion=False).double()
    if seed is not None:
        torch.manual_seed(seed)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.3 * torch.randn_like(parameter))
    return model


def _dense_same_spin_pair_factor(model, result, x):
    basis = model.transport._basis64.evaluate(x)                     # [X, K]
    values = torch.einsum("nck,xk->ncx", result.coefficients[:, :2], basis)
    ell = result.scale_factor[:, :2].unsqueeze(-1)
    return 1.0 + values * (6.0 * PI**2) / ell.pow(3)                  # [N, 2, X]


class ContactConditionTests(unittest.TestCase):
    def test_same_spin_slope_is_zero_and_curvature_non_negative(self):
        grid = _grid()
        for exchange_only in (True, False):
            for seed in (1, 2, 3):
                model = _model(exchange_only, seed)
                with torch.no_grad():
                    result = model.transport(**grid)
                same = result.coefficients[:, :2]
                slope = same @ model.transport.basis_on_top_slope
                curvature = same @ model.transport.basis_on_top_curvature
                # g''(0) >= -(4/3) s^2 from the averaged-density bound, i.e.
                # sum_k C_k B''_k(0) >= -(4/3) s^2 / (6 pi^2) (ell = 1)
                invariants = semilocal_invariants(*(grid[k] for k in (
                    "rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down")))
                s = torch.stack([invariants["s_up"], invariants["s_down"]], dim=-1)
                curvature = curvature + (4.0 / 3.0) * s * s / (6.0 * PI**2)
                self.assertLess(float(slope.abs().max()), 1.0e-12)
                self.assertGreaterEqual(float(curvature.min()), -1.0e-12)

    def test_curvature_matches_finite_differences(self):
        basis = make_radial_hole_basis()
        h = 1.0e-4
        x = torch.tensor([0.0, h, 2.0 * h, 3.0 * h], dtype=torch.float64)
        values = basis.evaluate(x)
        one_sided = (2.0 * values[0] - 5.0 * values[1] + 4.0 * values[2] - values[3]) / h**2
        torch.testing.assert_close(one_sided, basis.on_top_curvature, rtol=1.0e-5, atol=1.0e-9)

    def test_untrained_same_spin_hole_is_the_fermi_hole(self):
        grid = _grid(200)
        model = _model(True, None)
        with torch.no_grad():
            result = model.transport(**grid)
        x = torch.linspace(0.0, 24.0, 2001, dtype=torch.float64)
        pair = _dense_same_spin_pair_factor(model, result, x)
        # away from one-electron regions, where the calibration acts
        invariants = semilocal_invariants(*(grid[k] for k in (
            "rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down")))
        uniform_like = same_spin_one_electron_indicator(invariants, "up") < 1.0e-14
        self.assertGreater(int(uniform_like.sum()), 20)
        exact = 1.0 - fermi_hole_shape_factor(x).pow(2)
        torch.testing.assert_close(pair[uniform_like, 0], exact.expand(int(uniform_like.sum()), -1),
                                   rtol=0.0, atol=1.0e-12)


class CorrelationSignTests(unittest.TestCase):
    def test_opposite_spin_correlation_is_non_positive(self):
        grid = _grid()
        for seed in (1, 2, 3, 4):
            model = _model(False, seed)
            with torch.no_grad():
                result = model.transport(**grid)
            moment = result.coefficients[:, 2] @ model.transport.basis_energy_moment
            self.assertLessEqual(float(moment.max()), 1.0e-12, f"seed {seed}")


class DenseGridPositivityTests(unittest.TestCase):
    x = torch.linspace(0.0, 24.0, 6001, dtype=torch.float64)

    def test_the_prior_is_non_negative_everywhere(self):
        grid = _grid()
        for exchange_only in (True, False):
            model = _model(exchange_only, None)
            with torch.no_grad():
                result = model.transport(**grid)
            pair = _dense_same_spin_pair_factor(model, result, self.x)
            self.assertGreaterEqual(float(pair.min()), -1.0e-12)

    def test_random_parameters_respect_the_bound_between_nodes(self):
        grid = _grid()
        for exchange_only in (True, False):
            for seed in (1, 2, 3):
                model = _model(exchange_only, seed)
                with torch.no_grad():
                    result = model.transport(**grid)
                pair = _dense_same_spin_pair_factor(model, result, self.x)
                invariants = semilocal_invariants(*(grid[k] for k in (
                    "rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down")))
                ratio = torch.stack([averaged_density_ratio(invariants["s_up"], self.x),
                                     averaged_density_ratio(invariants["s_down"], self.x)], dim=1)
                # the bound is gbar >= 1 - <n>/n; certify the margin
                margin = pair - (1.0 - ratio)
                self.assertGreaterEqual(float(margin.min()), -2.0e-3, (exchange_only, seed))
                self.assertGreaterEqual(float(result.min_pair_factor.min()), -1.0e-9)


class FermiShapeTests(unittest.TestCase):
    def test_shape_factor_is_accurate_near_the_series_switch(self):
        x = torch.tensor([1.0e-6, 1.0e-3, 1.5e-3, 1.0e-2, 0.0499, 0.0501, 0.3, 2.0],
                         dtype=torch.float64)
        # reference by the series to x^10, exact to < 1e-20 for x <= 0.3, and
        # by the closed form at x = 2
        x2 = x * x
        series = (1.0 - x2 / 10.0 + x2**2 / 280.0 - x2**3 / 15120.0
                  + x2**4 / 1330560.0 - x2**5 / 172972800.0)
        closed = 3.0 * (torch.sin(x) - x * torch.cos(x)) / x**3
        reference = torch.where(x < 1.0, series, closed)
        torch.testing.assert_close(fermi_hole_shape_factor(x), reference, rtol=0.0, atol=1.0e-13)



class AveragedDensityBoundTests(unittest.TestCase):
    def test_the_exact_hydrogen_hole_is_admitted(self):
        """``<n>_exact/n <= sinh(z)/z`` for the 1s density, at every radius."""

        u = torch.linspace(1.0e-3, 40.0, 4000, dtype=torch.float64)
        for r in (0.5, 1.0, 1.5, 3.0, 6.0):
            n = math.exp(-2.0 * r) / PI
            low, high = (r - u).abs(), r + u
            primitive = lambda t: -(t / 2.0 + 0.25) * torch.exp(-2.0 * t)  # noqa: E731
            exact = (primitive(high) - primitive(low)) / (2.0 * r * u) / PI / n
            k_f = (6.0 * PI**2 * n) ** (1.0 / 3.0)
            bound = averaged_density_ratio(torch.tensor(1.0 / k_f, dtype=torch.float64), k_f * u)
            self.assertLessEqual(float((exact / bound).max()), 1.0 + 1e-9, r)
            if r >= 1.5:   # the local bound <n> = n excluded it here
                self.assertGreater(float(exact.max()), 1.1)

    def test_the_ratio_is_one_at_zero_gradient_and_finite_in_tails(self):
        x = torch.linspace(0.0, 24.0, 101, dtype=torch.float64)
        torch.testing.assert_close(averaged_density_ratio(torch.zeros(()), x), torch.ones_like(x))
        tail = averaged_density_ratio(torch.tensor([1.0e4], dtype=torch.float64), x)
        self.assertTrue(bool(torch.isfinite(tail).all()))


if __name__ == "__main__":
    unittest.main()
