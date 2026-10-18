r"""The :math:`\lambda`-resolved transformer for the adiabatic-connection curve."""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.hartree import hydrogenic_hartree_potential
from attn_dft.lambda_curve import (
    LambdaCurveMLP,
    LambdaCurveTransformer,
    anchor_descent,
    curve_from_descent,
    gauss_legendre_unit_interval,
)
from attn_dft.stages import hydrogenic_one_electron_density, uniform_gas_cell


def _randomized(seed: int, **kwargs) -> SemilocalACFunctional:
    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode="local",
        use_dispersion=False, use_hartree_endpoint=True, **kwargs
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).double() * 1.5)
    return model


class QuadratureTests(unittest.TestCase):
    def test_rule_is_normalized_on_the_unit_interval(self):
        for n_nodes in (2, 4, 8, 12):
            nodes, weights = gauss_legendre_unit_interval(n_nodes)
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
            self.assertTrue(torch.all(nodes > 0.0))
            self.assertTrue(torch.all(nodes < 1.0))

    def test_rule_integrates_the_analytic_shape(self):
        r"""``int_0^1 (1+a l)^{-1/2} dl = 2(sqrt(1+a)-1)/a``."""

        # The error grows sharply with a, because (1 + a l)^{-1/2} develops a
        # boundary layer near l = 0: measured 2e-16, 3e-9, 5e-5 and 9e-4 at
        # a = 0.5, 3, 20 and 100.  This is exactly why the transformer returns
        # a *difference* of two quadratures rather than a quadrature: at
        # a = 100 an absolute rule would corrupt the uniform-gas limit in the
        # fourth decimal, whereas the difference is exact to the last bit.
        nodes, weights = gauss_legendre_unit_interval(8)
        for a, tolerance in ((0.5, 1.0e-14), (3.0, 1.0e-8), (20.0, 1.0e-4), (100.0, 1.0e-3)):
            exact = 2.0 / a * (math.sqrt(1.0 + a) - 1.0)
            quadrature = float(torch.sum(weights * torch.rsqrt(1.0 + a * nodes)))
            self.assertLess(abs(quadrature - exact), tolerance)


class CurveConstraintTests(unittest.TestCase):
    """Monotonicity and both bounds must hold for any parameters."""

    @staticmethod
    def _draw(seed: int, n_grid: int = 2000):
        torch.manual_seed(seed)
        model = LambdaCurveTransformer(embedding_dim=16, n_nodes=8).double()
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator, dtype=torch.float64) * 2.0
                )
        h = torch.randn(n_grid, 16, dtype=torch.float64)
        eta = torch.rand(n_grid, dtype=torch.float64) * 3.0
        shape = torch.rand(n_grid, dtype=torch.float64) * 5.0
        return model, h, eta, shape

    def test_descent_is_monotone_and_bounded(self):
        r"""``0 <= S_1 <= ... <= S_Q <= 1``.

        The increments come from a softmax over ``Q + 1`` logits, so in exact
        arithmetic the partial sums are strictly below one; the cumulative sum
        is clamped because a saturated softmax can reach ``1 + 2e-16`` by
        rounding, which would place ``W`` just below ``w_inf``.
        """

        for seed in range(4):
            model, h, eta, shape = self._draw(seed)
            with torch.no_grad():
                descent = model.descent(h, eta)
            self.assertTrue(torch.all(descent >= 0.0))
            self.assertTrue(torch.all(descent <= 1.0))
            self.assertTrue(torch.all(descent[:, 1:] >= descent[:, :-1]))

    def test_curve_is_monotone_decreasing_and_lies_between_the_endpoints(self):
        r"""``w_inf <= W_lambda <= w_0`` and ``dW/dlambda <= 0``.

        The monotonicity is the statement the Hellmann--Feynman theorem plus
        the variational principle require of the exact ``W_lambda``.
        """

        for seed in range(4):
            model, h, eta, shape = self._draw(seed)
            w0 = -torch.rand(h.shape[0], dtype=torch.float64) - 0.1
            w_inf = w0 - torch.rand(h.shape[0], dtype=torch.float64)
            with torch.no_grad():
                curve = curve_from_descent(w0, w_inf, model.descent(h, eta))
            self.assertTrue(torch.all(curve <= w0.unsqueeze(-1) + 1.0e-15))
            self.assertTrue(torch.all(curve >= w_inf.unsqueeze(-1) - 1.0e-15))
            self.assertTrue(torch.all(curve[:, 1:] <= curve[:, :-1] + 1.0e-15))

    def test_correction_is_finite(self):
        r"""The raw difference lies in ``(-1, 1)``; the returned value is scaled.

        Both quadratures lie in ``[0, 1]``, so their difference is bounded by
        one.  The module multiplies it by a learnable output gain -- zero at
        initialization, so an untrained model reduces exactly to LSDA -- and
        the returned correction is therefore *not* bounded by one once that
        gain has grown.  That is harmless: the host feeds it through
        ``Phi = sigmoid(...)``, which keeps ``w_inf <= e_xc <= w_0`` whatever
        the correction is.
        """

        for seed in range(4):
            model, h, eta, shape = self._draw(seed)
            with torch.no_grad():
                correction, descent = model(h, eta, shape)
                raw = torch.sum(
                    model.weights * (descent - anchor_descent(shape, model.nodes)), dim=-1
                )
            self.assertLess(float(raw.abs().max()), 1.0)
            self.assertTrue(torch.all(torch.isfinite(correction)))

    def test_quadrature_bias_cancels_exactly(self):
        r"""Reproducing the analytic descent must give ``d = 0`` exactly.

        This is the property that protects the uniform-gas limit.  The rule has
        an error of order ``1e-9`` on ``(1+a l)^{-1/2}``, but the network curve
        and the anchor curve are quadratured on the *same* nodes with the same
        weights, so that error is common to both and subtracts away.
        """

        class Echo(LambdaCurveTransformer):
            def descent(self, h, eta):  # noqa: D102
                return anchor_descent(self._shape, self.nodes)

        model, h, eta, shape = self._draw(0)
        echo = Echo(embedding_dim=16, n_nodes=8).double()
        with torch.no_grad():
            echo.output_gain.fill_(1.0)
        echo._shape = shape
        with torch.no_grad():
            correction, _ = echo(h, eta, shape)
        self.assertEqual(float(correction.abs().max()), 0.0)


class LambdaResolvedFunctionalTests(unittest.TestCase):
    """Every exact condition must survive the new head."""

    def test_uniform_gas_limit_stays_exact(self):
        """Exactly LSDA -- not a quadrature of it."""

        with torch.no_grad():
            for rs in (1.0, 2.0, 5.0):
                density = 3.0 / (4.0 * math.pi * rs**3)
                cell = uniform_gas_cell(density / 2.0, density / 2.0, n_side=5)
                reference = float(
                    torch.sum(
                        spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                        * cell["quadrature_weights"]
                    )
                )
                for seed in range(3):
                    energy = float(_randomized(seed, lambda_nodes=8)(**cell).xc_energy)
                    self.assertAlmostEqual(energy, reference, places=13)

    def test_one_electron_limit_stays_structural(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        radius = torch.linalg.norm(case["grid_positions"], dim=-1)
        potential = hydrogenic_hartree_potential(radius, 1.0)
        errors = []
        with torch.no_grad():
            for seed in range(3):
                energy = float(
                    _randomized(seed, lambda_nodes=8)(**case, v_hartree=potential).xc_energy
                )
                errors.append(abs(energy + 0.3125))
        self.assertLess(max(errors), 1.0e-5)
        # residual seed dependence is the density tail, where alpha returns to
        # 1 at the eps floor and the one-electron gate briefly reopens
        self.assertLess(max(errors) - min(errors), 1.0e-6)

    def test_bounds_and_negativity_hold_on_an_inhomogeneous_case(self):
        torch.manual_seed(5)
        n_grid = 400
        case = {
            "rho_up": torch.rand(n_grid, dtype=torch.float64) * 0.4 + 0.05,
            "rho_down": torch.rand(n_grid, dtype=torch.float64) * 0.4 + 0.05,
            "grad_rho_up": torch.randn(n_grid, 3, dtype=torch.float64) * 0.15,
            "grad_rho_down": torch.randn(n_grid, 3, dtype=torch.float64) * 0.15,
            "tau_up": torch.rand(n_grid, dtype=torch.float64) * 0.3 + 0.05,
            "tau_down": torch.rand(n_grid, dtype=torch.float64) * 0.3 + 0.05,
            "quadrature_weights": torch.rand(n_grid, dtype=torch.float64) * 0.1 + 0.02,
        }
        with torch.no_grad():
            for seed in range(4):
                result = _randomized(seed, lambda_nodes=8)(**case)
                self.assertGreaterEqual(float(result.lower_bound_residual.min()), 0.0)
                self.assertGreaterEqual(float(result.upper_bound_residual.min()), 0.0)
                self.assertLessEqual(float(result.xc_energy_density.max()), 0.0)

    def test_size_consistency_holds(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        model = _randomized(1, lambda_nodes=8)
        doubled = {key: torch.cat([value, value], dim=0) for key, value in case.items()}
        with torch.no_grad():
            single = float(model(**case).xc_energy)
            pair = float(model(**doubled).xc_energy)
        self.assertLess(abs(pair - 2.0 * single), 1.0e-12)

    def test_the_head_is_optional(self):
        """``lambda_nodes = 0`` keeps the scalar head and the old behaviour."""

        self.assertIsNone(_randomized(0).lambda_curve)
        self.assertIsNotNone(_randomized(0, lambda_nodes=8).lambda_curve)


class MLPControlTests(unittest.TestCase):
    """The attention-free control must satisfy every constraint the transformer does."""

    @staticmethod
    def _draw(seed: int, n_grid: int = 2000):
        torch.manual_seed(seed)
        model = LambdaCurveMLP(embedding_dim=16, n_nodes=8).double()
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator, dtype=torch.float64) * 2.0
                )
        h = torch.randn(n_grid, 16, dtype=torch.float64)
        eta = torch.rand(n_grid, dtype=torch.float64) * 3.0
        shape = torch.rand(n_grid, dtype=torch.float64) * 5.0
        return model, h, eta, shape

    def test_descent_is_monotone_and_bounded(self):
        for seed in range(4):
            model, h, eta, _ = self._draw(seed)
            with torch.no_grad():
                descent = model.descent(h, eta)
            self.assertTrue(torch.all(descent >= 0.0))
            self.assertTrue(torch.all(descent <= 1.0))
            self.assertTrue(torch.all(descent[:, 1:] >= descent[:, :-1]))

    def test_untrained_control_returns_exactly_zero(self):
        torch.manual_seed(0)
        model = LambdaCurveMLP(embedding_dim=16, n_nodes=8).double()
        _, h, eta, shape = self._draw(0)
        with torch.no_grad():
            correction, _ = model(h, eta, shape)
        self.assertEqual(float(correction.abs().max()), 0.0)

    def test_uniform_gas_limit_stays_exact(self):
        with torch.no_grad():
            for rs in (1.0, 2.0, 5.0):
                density = 3.0 / (4.0 * math.pi * rs**3)
                cell = uniform_gas_cell(density / 2.0, density / 2.0, n_side=5)
                reference = float(torch.sum(
                    spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                    * cell["quadrature_weights"]))
                for seed in range(3):
                    model = _randomized(seed, lambda_nodes=8, lambda_head="mlp")
                    self.assertIsInstance(model.lambda_curve, LambdaCurveMLP)
                    self.assertAlmostEqual(float(model(**cell).xc_energy), reference, places=13)

    def test_bounds_hold_on_an_inhomogeneous_case(self):
        torch.manual_seed(5)
        n_grid = 400
        case = {
            "rho_up": torch.rand(n_grid, dtype=torch.float64) * 0.4 + 0.05,
            "rho_down": torch.rand(n_grid, dtype=torch.float64) * 0.4 + 0.05,
            "grad_rho_up": torch.randn(n_grid, 3, dtype=torch.float64) * 0.15,
            "grad_rho_down": torch.randn(n_grid, 3, dtype=torch.float64) * 0.15,
            "tau_up": torch.rand(n_grid, dtype=torch.float64) * 0.3 + 0.05,
            "tau_down": torch.rand(n_grid, dtype=torch.float64) * 0.3 + 0.05,
            "quadrature_weights": torch.rand(n_grid, dtype=torch.float64) * 0.1 + 0.02,
        }
        with torch.no_grad():
            for seed in range(4):
                result = _randomized(seed, lambda_nodes=8, lambda_head="mlp")(**case)
                self.assertGreaterEqual(float(result.lower_bound_residual.min()), 0.0)
                self.assertGreaterEqual(float(result.upper_bound_residual.min()), 0.0)

    def test_the_choice_survives_a_checkpoint(self):
        from attn_dft.checkpoints import build_model, checkpoint_payload, load_model

        model = build_model({"architecture": "semilocal-ac", "hidden_dim": 16, "num_layers": 1,
                             "nonlocal_mode": "local", "lambda_nodes": 4, "lambda_head": "mlp",
                             "use_dispersion": False}).double()
        payload = checkpoint_payload(model, {"architecture": "semilocal-ac", "hidden_dim": 16,
                                             "num_layers": 1, "nonlocal_mode": "local",
                                             "lambda_nodes": 4, "lambda_head": "mlp",
                                             "use_dispersion": False})
        reloaded, config = load_model(payload)
        self.assertEqual(config["lambda_head"], "mlp")
        self.assertIsInstance(reloaded.lambda_curve, LambdaCurveMLP)


if __name__ == "__main__":
    unittest.main()
