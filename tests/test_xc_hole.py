import unittest

import torch

from attn_dft.xc_hole import NormalizedResidualHoleAttention


class XCHoleResidualTests(unittest.TestCase):
    def _inputs(self, n=6, in_dim=7):
        torch.manual_seed(31)
        features = torch.randn(n, in_dim)
        positions = torch.randn(n, 3)
        weights = torch.rand(n) + 0.2
        rho = torch.rand(n) + 0.3
        return features, positions, weights, rho

    def test_weighted_distributions_are_normalized(self):
        features, positions, weights, rho = self._inputs()
        module = NormalizedResidualHoleAttention(in_dim=7, hidden_dim=8, num_layers=1)
        out = module(features, positions, weights, rho)
        plus_charge = torch.sum(weights.unsqueeze(0) * out.positive_distribution, dim=-1)
        minus_charge = torch.sum(weights.unsqueeze(0) * out.negative_distribution, dim=-1)
        self.assertTrue(torch.allclose(plus_charge, torch.ones_like(plus_charge), atol=1.0e-6))
        self.assertTrue(torch.allclose(minus_charge, torch.ones_like(minus_charge), atol=1.0e-6))

    def test_residual_hole_has_zero_weighted_charge(self):
        features, positions, weights, rho = self._inputs()
        module = NormalizedResidualHoleAttention(in_dim=7, hidden_dim=8, num_layers=1)
        with torch.no_grad():
            module.amplitude[-1].bias.fill_(0.4)
        out = module(features, positions, weights, rho)
        residual_charge = torch.sum(weights.unsqueeze(0) * out.delta_hole, dim=-1)
        self.assertTrue(torch.allclose(residual_charge, torch.zeros_like(residual_charge), atol=1.0e-6))

    def test_residual_hole_energy_matches_pair_formula(self):
        features, positions, weights, rho = self._inputs()
        module = NormalizedResidualHoleAttention(in_dim=7, hidden_dim=8, num_layers=1)
        with torch.no_grad():
            module.amplitude[-1].bias.fill_(0.25)
        out = module(features, positions, weights, rho)
        inner = torch.sum(weights.unsqueeze(0) * out.delta_hole * out.coulomb_kernel, dim=-1)
        manual = 0.5 * torch.sum(weights * rho * inner)
        self.assertTrue(torch.allclose(out.energy, manual, atol=1.0e-7, rtol=1.0e-7))

    def test_zero_initialized_amplitude_starts_from_no_residual(self):
        features, positions, weights, rho = self._inputs()
        module = NormalizedResidualHoleAttention(in_dim=7, hidden_dim=8, num_layers=1)
        out = module(features, positions, weights, rho)
        self.assertTrue(torch.allclose(out.amplitude, torch.zeros_like(out.amplitude)))
        self.assertTrue(torch.allclose(out.delta_hole, torch.zeros_like(out.delta_hole)))
        self.assertTrue(torch.allclose(out.energy, torch.zeros_like(out.energy)))

    def test_invalid_quadrature_rows_raise(self):
        features, positions, weights, rho = self._inputs()
        module = NormalizedResidualHoleAttention(in_dim=7, hidden_dim=8, num_layers=1)
        with self.assertRaises(ValueError):
            module(features, positions, torch.zeros_like(weights), rho)
        bad_weights = weights.clone()
        bad_weights[0] = -0.1
        with self.assertRaises(ValueError):
            module(features, positions, bad_weights, rho)

    def test_invalid_hole_hyperparameters_raise(self):
        with self.assertRaises(ValueError):
            NormalizedResidualHoleAttention(in_dim=7, cutoff=-1.0)
        with self.assertRaises(ValueError):
            NormalizedResidualHoleAttention(in_dim=7, distance_gamma=-0.1)
        with self.assertRaises(ValueError):
            NormalizedResidualHoleAttention(in_dim=7, coulomb_softening=0.0)
        with self.assertRaises(ValueError):
            NormalizedResidualHoleAttention(in_dim=7, amplitude_scale=-0.1)


if __name__ == "__main__":
    unittest.main()
