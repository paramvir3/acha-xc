import unittest

import torch

from attn_dft import (
    ACHALowRankFunctionalCore,
    PhysicalCoulombOperator,
    coupling_constant_cusp_prior,
    gauss_legendre_coupling_constants,
)
from attn_dft.features import preprocess_constrained_enhancement_features


def _positions(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.stack(
        [
            torch.linspace(-1.0, 1.0, n, dtype=dtype),
            torch.zeros(n, dtype=dtype),
            torch.zeros(n, dtype=dtype),
        ],
        dim=-1,
    )


class LowRankV3Tests(unittest.TestCase):
    def _integer_inputs(self):
        dtype = torch.float64
        n = 5
        weights = torch.ones(n, dtype=dtype) / n
        rho_up = torch.linspace(0.8, 1.6, n, dtype=dtype)
        rho_up = rho_up * (2.0 / torch.sum(weights * rho_up))
        rho_down = torch.linspace(0.6, 1.1, n, dtype=dtype)
        rho_down = rho_down * (1.0 / torch.sum(weights * rho_down))
        gradient = torch.zeros(n, 3, dtype=dtype)
        tau_up = torch.ones(n, dtype=dtype)
        tau_down = torch.ones(n, dtype=dtype)
        return rho_up, rho_down, gradient, tau_up, tau_down, _positions(n), weights

    def test_physical_coulomb_has_exact_uniform_coordinate_scaling(self):
        dtype = torch.float64
        positions = _positions(5, dtype)
        weights = torch.ones(5, dtype=dtype) / 5
        mass = torch.linspace(0.1, 0.5, 5, dtype=dtype)
        gamma = 1.7
        original = PhysicalCoulombOperator(positions, weights).hartree(mass)
        scaled = PhysicalCoulombOperator(positions / gamma, weights / gamma**3).hartree(mass)
        self.assertLess(float((scaled - gamma * original).abs()), 1.0e-12)

    def test_low_rank_transport_checks_integer_marginals(self):
        rho_up, rho_down, gradient, tau_up, tau_down, positions, weights = self._integer_inputs()
        features_up, features_down = preprocess_constrained_enhancement_features(
            rho_up, rho_down, gradient, gradient, tau_up, tau_down
        )
        transport = ACHALowRankFunctionalCore(
            hidden_dim=8, rank=4, num_layers=1, n_coupling_nodes=2, sinkhorn_iterations=120
        ).double().transport
        result = transport(features_up, features_down, rho_up, rho_down, positions, weights)
        self.assertLess(float(result.max_marginal_error), 2.0e-6)
        self.assertTrue(torch.isfinite(result.xc_energy))

    def test_fractional_spin_ensemble_is_rejected(self):
        rho_up, rho_down, gradient, tau_up, tau_down, positions, weights = self._integer_inputs()
        rho_up = rho_up * 0.25
        rho_down = rho_down * 0.5
        model = ACHALowRankFunctionalCore(
            hidden_dim=8, rank=4, num_layers=1, n_coupling_nodes=2, sinkhorn_iterations=120
        ).double()
        with self.assertRaises(ValueError):
            model(rho_up, rho_down, gradient, gradient, tau_up, tau_down, positions, weights)

    def test_one_electron_uses_exact_same_grid_hartree_subtraction(self):
        dtype = torch.float64
        n = 5
        weights = torch.ones(n, dtype=dtype) / n
        rho_up = torch.linspace(0.5, 1.5, n, dtype=dtype)
        rho_up = rho_up / torch.sum(weights * rho_up)
        rho_down = torch.zeros_like(rho_up)
        gradient = torch.zeros(n, 3, dtype=dtype)
        tau = torch.ones(n, dtype=dtype)
        positions = _positions(n, dtype)
        model = ACHALowRankFunctionalCore(
            hidden_dim=8, rank=4, num_layers=1, n_coupling_nodes=2, sinkhorn_iterations=120
        ).double()
        output = model(rho_up, rho_down, gradient, gradient, tau, torch.zeros_like(tau), positions, weights)
        expected = -PhysicalCoulombOperator(positions, weights).hartree(weights * rho_up)
        self.assertLess(float((output.total_xc_energy - expected).abs()), 1.0e-12)
        self.assertLess(float(output.pair_interaction_energy.abs()), 1.0e-12)

    def test_coupling_average_cusp_uses_lambda_weighted_slope(self):
        dtype = torch.float64
        step = 1.0e-6
        distances = torch.tensor([[0.0, step], [step, 0.0]], dtype=dtype)
        rho = torch.ones(2, dtype=dtype)
        nodes, weights = gauss_legendre_coupling_constants(3, dtype=dtype)
        average, on_top, slope = coupling_constant_cusp_prior(
            rho, rho, distances, nodes, weights
        )
        finite_difference = (average[0, 1] - average[0, 0]) / step
        self.assertLess(float((finite_difference - slope[0, 0]).abs()), 2.0e-6)
        self.assertGreater(float((slope[0, 0] - on_top[0, 0]).abs()), 1.0e-3)


if __name__ == "__main__":
    unittest.main()
