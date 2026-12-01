r"""The constraint layer's fast paths agree with the direct expressions.

The positivity machinery of the same-spin hole was restructured for speed
(December 2026) without changing what it computes:

* the prior's margins come from two constant row vectors instead of two
  ``[N, R] x [R, K]`` contractions;
* the soft feasible step and the averaged-density ratio ``sinh(z)/z`` form
  their first derivatives in the forward pass, and take second derivatives from
  autograd on the reference expression;
* exchange-only mode no longer builds the opposite-spin seed it discarded;
* ``min_pair_factor`` is evaluated on first access.

Each test compares a fast path with the reference it replaced.
"""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

import attn_dft.radial_hole as radial_hole
from attn_dft.adiabatic import coupling_constant_curve
from attn_dft.ac_interpolation import SemilocalACFunctional
from attn_dft.radial_hole import (
    LocalRadialHoleTransport,
    _averaged_density_ratio_reference,
    averaged_density_ratio,
)
from attn_dft.vxc import grid_functional_derivatives

PI = math.pi
Step = LocalRadialHoleTransport


def _grid(points: int = 400, seed: int = 0) -> dict:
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


def _perturb(module: torch.nn.Module, seed: int, scale: float) -> torch.nn.Module:
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(scale * torch.randn_like(parameter))
    return module


def _reference_paths():
    """Patch both fast paths back to the direct expressions."""

    return (
        mock.patch.object(radial_hole, "averaged_density_ratio",
                          _averaged_density_ratio_reference),
        mock.patch.object(Step, "_step_from_margins",
                          staticmethod(Step._step_from_margins_autograd)),
    )


class SoftFeasibleStepTests(unittest.TestCase):
    def _margins(self, seed: int, active_rows: bool):
        g = torch.Generator().manual_seed(seed)
        p = 0.2 + 2.0 * torch.rand(7, 9, generator=g, dtype=torch.float64)
        d = 3.0 * torch.randn(7, 9, generator=g, dtype=torch.float64)
        if active_rows:
            p[0, 3] = 0.0          # a row active at the prior, q capped at 1e30
            d[2].abs_()            # nothing blocks: s = 1
            d[1].mul_(1.0e-3)
        return p.requires_grad_(), d.requires_grad_()

    def test_value_and_derivatives_match_the_autograd_reference(self):
        for seed in range(4):
            for active in (False, True):
                p, d = self._margins(seed, active)
                fast = Step._step_from_margins(p, d)
                slow = Step._step_from_margins_autograd(p, d)
                self.assertEqual(float((fast - slow).abs().max()), 0.0)
                weights = torch.linspace(0.5, 1.5, fast.numel(), dtype=torch.float64)
                g_fast = torch.autograd.grad((weights * fast).sum(), (p, d), create_graph=True)
                g_slow = torch.autograd.grad((weights * slow).sum(), (p, d), create_graph=True)
                for a, b in zip(g_fast, g_slow):
                    self.assertLess(float((a - b).abs().max()), 1.0e-13)
                # second order: a Hessian-vector product through both inputs
                h_fast = torch.autograd.grad(sum(g.pow(2).sum() for g in g_fast), (p, d))
                h_slow = torch.autograd.grad(sum(g.pow(2).sum() for g in g_slow), (p, d))
                for a, b in zip(h_fast, h_slow):
                    bound = 1.0e-10 * (1.0 + float(b.abs().max()))
                    self.assertLess(float((a - b).abs().max()), bound)

    def test_gradcheck_and_gradgradcheck(self):
        p, d = self._margins(1, active_rows=False)
        self.assertTrue(torch.autograd.gradcheck(Step._step_from_margins, (p, d)))
        self.assertTrue(torch.autograd.gradgradcheck(Step._step_from_margins, (p, d)))

    def test_without_gradients_the_reference_runs(self):
        p, d = self._margins(2, active_rows=True)
        with torch.no_grad():
            self.assertEqual(
                float((Step._step_from_margins(p, d) - Step._step_from_margins_autograd(p, d))
                      .abs().max()), 0.0)


class AveragedDensityRatioTests(unittest.TestCase):
    def setUp(self):
        self.x = 24.0 * torch.linspace(0.0, 1.0, 48, dtype=torch.float64)[1:].pow(2)
        # zero, the series branch, the open branch and the z = 50 cap
        self.s = torch.cat([
            torch.tensor([0.0, 1.0e-6, 1.0e-4, 1.0e-2], dtype=torch.float64),
            torch.linspace(0.05, 3.0, 20, dtype=torch.float64),
            torch.tensor([5.0, 40.0], dtype=torch.float64),
        ]).requires_grad_()

    def test_value_and_derivatives_match_the_direct_expression(self):
        fast = averaged_density_ratio(self.s, self.x)
        slow = _averaged_density_ratio_reference(self.s, self.x)
        self.assertEqual(float(((fast - slow) / slow).abs().max()), 0.0)
        cotangent = torch.randn(fast.shape, generator=torch.Generator().manual_seed(0),
                                dtype=torch.float64)
        (g_fast,) = torch.autograd.grad(fast, self.s, cotangent, create_graph=True)
        (g_slow,) = torch.autograd.grad(slow, self.s, cotangent, create_graph=True)
        # (z cosh z - sinh z) cancels for small z in both forms alike
        scale = g_slow.abs().clamp(min=1.0e-300)
        self.assertLess(float(((g_fast - g_slow) / scale).abs().max()), 1.0e-9)
        (h_fast,) = torch.autograd.grad(g_fast.pow(2).sum(), self.s)
        (h_slow,) = torch.autograd.grad(g_slow.pow(2).sum(), self.s)
        self.assertLess(float((h_fast - h_slow).abs().max()),
                        1.0e-9 * (1.0 + float(h_slow.abs().max())))

    def test_gradcheck_away_from_the_series_switch(self):
        # finite differences straddling z = 1e-3 fail for the direct
        # expression too, so the check uses nodes and s that stay clear of it
        s = (0.05 + torch.rand(6, generator=torch.Generator().manual_seed(1),
                               dtype=torch.float64)).requires_grad_()
        x = self.x[5:20]
        self.assertTrue(torch.autograd.gradcheck(lambda t: averaged_density_ratio(t, x), (s,)))
        self.assertTrue(torch.autograd.gradgradcheck(lambda t: averaged_density_ratio(t, x), (s,)))


class SameSpinMarginTests(unittest.TestCase):
    def test_constant_row_margins_equal_the_generic_inequalities(self):
        inputs = {k: v for k, v in _grid().items() if k != "grid_positions"}
        for exchange_only in (True, False):
            hole = _perturb(
                LocalRadialHoleTransport(exchange_only=exchange_only).double(), 3, 0.3
            )
            captured = {}
            original = hole._physical_prior

            def capture(*args, **kwargs):
                prior, margins = original(*args, **kwargs)
                captured.update(prior=prior, margins=margins, relaxation=args[-1])
                return prior, margins

            with mock.patch.object(hole, "_physical_prior", side_effect=capture):
                hole(**inputs)
            ones = torch.ones_like(inputs["rho_up"])
            for channel in ("uu", "dd"):
                rows, lower = hole._inequalities(
                    channel, ones, ones, captured["relaxation"][channel]
                )
                expected = torch.einsum("mk,...k->...m", rows, captured["prior"][channel]) - lower
                margins = captured["margins"][channel]
                width = margins.shape[-1]
                scale = expected[..., :width].abs().clamp(min=1.0)
                self.assertLess(
                    float(((margins - expected[..., :width]) / scale).abs().max()), 1.0e-12
                )


class ExchangeOnlyTests(unittest.TestCase):
    def test_exchange_only_mode_builds_no_opposite_spin_seed(self):
        inputs = {k: v for k, v in _grid().items() if k != "grid_positions"}
        hole = LocalRadialHoleTransport(exchange_only=True).double()
        with mock.patch.object(
            hole, "_analytic_opposite_spin_seed", side_effect=AssertionError("built")
        ):
            result = hole(**inputs)
        self.assertEqual(float(result.cusp_residual.abs().max()), 0.0)
        self.assertTrue(torch.isfinite(result.xc_energy))

    def test_min_pair_factor_is_evaluated_on_access(self):
        inputs = {k: v for k, v in _grid().items() if k != "grid_positions"}
        hole = _perturb(LocalRadialHoleTransport().double(), 5, 0.3)
        result = hole(**inputs)
        self.assertNotIn("min_pair_factor", vars(result))
        self.assertGreaterEqual(float(result.min_pair_factor.min()), -1.0e-9)
        self.assertIn("min_pair_factor", vars(result))


class EndToEndTests(unittest.TestCase):
    def _model(self) -> SemilocalACFunctional:
        torch.manual_seed(0)
        return _perturb(SemilocalACFunctional(hidden_dim=8, num_layers=2).double(), 7, 0.5)

    def test_energy_and_potential_match_the_reference_paths(self):
        inputs = _grid()
        model = self._model()
        fast = grid_functional_derivatives(model, **inputs)
        patches = _reference_paths()
        with patches[0], patches[1]:
            slow = grid_functional_derivatives(model, **inputs)
        self.assertLess(abs(float(fast.total_xc_energy - slow.total_xc_energy)), 1.0e-12)
        for name in ("v_rho_up", "v_rho_down", "v_grad_rho_up", "v_tau_down"):
            a, b = getattr(fast, name), getattr(slow, name)
            self.assertLess(float((a - b).abs().max()), 1.0e-9 * (1.0 + float(b.abs().max())))

    def test_second_order_parameter_gradient_matches_the_reference_paths(self):
        # the coupling-constant curve penalty differentiates W = dE/dlambda with
        # respect to the parameters: a second derivative through both paths
        inputs = {k: v for k, v in _grid(points=120).items()}
        model = self._model()
        params = [p for p in model.parameters() if p.requires_grad]

        def penalty_gradient():
            # sum W_lambda^2 rather than the monotonicity penalty itself, which
            # is exactly zero (and so tests nothing) whenever the curve happens
            # to decrease
            curve = coupling_constant_curve(model, inputs, (0.2, 0.6, 1.0), create_graph=True)
            self.assertTrue(bool(curve.abs().min() > 0.0))
            return torch.autograd.grad(curve.pow(2).sum(), params, allow_unused=True)

        fast = penalty_gradient()
        patches = _reference_paths()
        with patches[0], patches[1]:
            slow = penalty_gradient()
        for a, b in zip(fast, slow):
            if a is None or b is None:
                self.assertIs(a, b)
                continue
            self.assertLess(float((a - b).abs().max()), 1.0e-9 * (1.0 + float(b.abs().max())))


if __name__ == "__main__":
    unittest.main()
