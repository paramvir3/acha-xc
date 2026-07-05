import unittest

import torch

from attn_dft import ACHAXCHoleFunctionalCore, grid_functional_derivatives


def _positions(n_grid: int) -> torch.Tensor:
    return torch.stack(
        [
            torch.linspace(-0.8, 0.9, n_grid),
            torch.sin(torch.linspace(0.0, 0.7, n_grid)),
            torch.cos(torch.linspace(0.1, 0.9, n_grid)),
        ],
        dim=-1,
    )


class VxcDerivativeTests(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(101)
        n_grid = 4
        return {
            "rho_up": torch.rand(n_grid, dtype=torch.float64) + 0.8,
            "rho_down": torch.rand(n_grid, dtype=torch.float64) + 0.6,
            "grad_rho_up": torch.randn(n_grid, 3, dtype=torch.float64) * 0.03,
            "grad_rho_down": torch.randn(n_grid, 3, dtype=torch.float64) * 0.02,
            "tau_up": torch.rand(n_grid, dtype=torch.float64) + 0.5,
            "tau_down": torch.rand(n_grid, dtype=torch.float64) + 0.4,
            "grid_positions": _positions(n_grid).to(torch.float64),
            "quadrature_weights": (torch.ones(n_grid, dtype=torch.float64) / n_grid),
        }

    def test_v2_grid_derivatives_are_finite_and_have_shapes(self):
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=180,
            use_dispersion=False,
        ).to(torch.float64)
        inputs = self._inputs()
        derivs = grid_functional_derivatives(model, **inputs)
        self.assertEqual(derivs.v_rho_up.shape, inputs["rho_up"].shape)
        self.assertEqual(derivs.v_grad_rho_up.shape, inputs["grad_rho_up"].shape)
        self.assertEqual(derivs.v_tau_down.shape, inputs["tau_down"].shape)
        for value in (
            derivs.total_xc_energy,
            derivs.v_rho_up,
            derivs.v_rho_down,
            derivs.v_grad_rho_up,
            derivs.v_grad_rho_down,
            derivs.v_tau_up,
            derivs.v_tau_down,
        ):
            self.assertTrue(torch.isfinite(value).all())

    def test_v_rho_matches_central_finite_difference(self):
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=220,
            use_dispersion=False,
        ).to(torch.float64)
        inputs = self._inputs()
        derivs = grid_functional_derivatives(model, **inputs)
        index = 2
        step = 1.0e-5
        plus = dict(inputs)
        minus = dict(inputs)
        plus["rho_up"] = inputs["rho_up"].clone()
        minus["rho_up"] = inputs["rho_up"].clone()
        plus["rho_up"][index] += step
        minus["rho_up"][index] -= step
        e_plus = model(**plus).total_xc_energy
        e_minus = model(**minus).total_xc_energy
        finite_difference = (e_plus - e_minus) / (2.0 * step)
        autograd_derivative = inputs["quadrature_weights"][index] * derivs.v_rho_up[index]
        self.assertLess(float((finite_difference - autograd_derivative).abs()), 3.0e-4)

    def test_zero_weight_derivatives_are_rejected(self):
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=80,
            use_dispersion=False,
        ).to(torch.float64)
        inputs = self._inputs()
        inputs["quadrature_weights"] = inputs["quadrature_weights"].clone()
        inputs["quadrature_weights"][0] = 0.0
        with self.assertRaises(ValueError):
            grid_functional_derivatives(model, **inputs)


if __name__ == "__main__":
    unittest.main()
