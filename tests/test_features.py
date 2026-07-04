import unittest

import torch

from attn_dft.constants import DEFAULT_EPS
from attn_dft.features import (
    preprocess_constrained_enhancement_features,
    preprocess_2025_features,
    preprocess_2026_correlation_features,
    preprocess_2026_exchange_features,
)


class FeaturePreprocessingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.n = 7
        self.rho_up = torch.rand(self.n) + 0.2
        self.rho_down = torch.rand(self.n) + 0.2
        self.grad_up = torch.randn(self.n, 3) * 0.1
        self.grad_down = torch.randn(self.n, 3) * 0.1
        self.tau_up = torch.rand(self.n) + 0.1
        self.tau_down = torch.rand(self.n) + 0.1

    def test_2025_stable_features_are_spin_swap_invariant(self):
        x = preprocess_2025_features(
            self.rho_up,
            self.rho_down,
            self.grad_up,
            self.grad_down,
            self.tau_up,
            self.tau_down,
        )
        x_swapped = preprocess_2025_features(
            self.rho_down,
            self.rho_up,
            self.grad_down,
            self.grad_up,
            self.tau_down,
            self.tau_up,
        )
        self.assertTrue(torch.allclose(x, x_swapped, atol=1.0e-6, rtol=1.0e-6))

    def test_published_minus_raises_for_unpolarized_density(self):
        rho = torch.ones(self.n)
        grad = torch.zeros(self.n, 3)
        tau = torch.ones(self.n)
        with self.assertRaises(ValueError):
            preprocess_2025_features(
                rho,
                rho,
                grad,
                grad,
                tau,
                tau,
                kinetic_denominator="published_minus",
            )

    def test_2026_exchange_features_swap_spin_axis(self):
        x = preprocess_2026_exchange_features(
            self.rho_up,
            self.rho_down,
            self.grad_up,
            self.grad_down,
            self.tau_up,
            self.tau_down,
        )
        x_swapped = preprocess_2026_exchange_features(
            self.rho_down,
            self.rho_up,
            self.grad_down,
            self.grad_up,
            self.tau_down,
            self.tau_up,
        )
        self.assertTrue(torch.allclose(x[..., 0, :], x_swapped[..., 1, :], atol=1.0e-6))
        self.assertTrue(torch.allclose(x[..., 1, :], x_swapped[..., 0, :], atol=1.0e-6))

    def test_2026_correlation_features_are_spin_swap_invariant(self):
        x = preprocess_2026_correlation_features(
            self.rho_up,
            self.rho_down,
            self.grad_up,
            self.grad_down,
            self.tau_up,
            self.tau_down,
        )
        x_swapped = preprocess_2026_correlation_features(
            self.rho_down,
            self.rho_up,
            self.grad_down,
            self.grad_up,
            self.tau_down,
            self.tau_up,
        )
        self.assertTrue(torch.allclose(x, x_swapped, atol=1.0e-6, rtol=1.0e-6))

    def test_2026_correlation_features_match_appendix_a(self):
        eps = DEFAULT_EPS
        x = preprocess_2026_correlation_features(
            self.rho_up,
            self.rho_down,
            self.grad_up,
            self.grad_down,
            self.tau_up,
            self.tau_down,
            eps=eps,
        )
        rho = self.rho_up + self.rho_down
        zeta = (self.rho_down - self.rho_up) / rho
        gamma_uu = (self.grad_up * self.grad_up).sum(dim=-1)
        gamma_dd = (self.grad_down * self.grad_down).sum(dim=-1)
        gamma_ud = (self.grad_up * self.grad_down).sum(dim=-1)
        s = torch.sqrt(torch.clamp(gamma_uu + gamma_dd + 2.0 * gamma_ud, min=0.0))
        s = s / (rho.pow(1.0 / 3.0) + eps).pow(4)
        ss = 0.5 * ((1.0 + zeta).pow(4.0 / 3.0) + (1.0 - zeta).pow(4.0 / 3.0))
        ds = (1.0 + zeta).pow(5.0 / 3.0) + (1.0 - zeta).pow(5.0 / 3.0)
        tau = self.tau_up + self.tau_down
        t = (tau + eps) / ((rho.pow(1.0 / 3.0) + eps).pow(5) * (ds + eps))
        manual = torch.stack(
            [
                torch.log(rho.pow(1.0 / 3.0)),
                torch.log(s + eps),
                torch.log(ss),
                torch.log(t + eps),
            ],
            dim=-1,
        )
        self.assertTrue(torch.allclose(x, manual, atol=1.0e-6, rtol=1.0e-6))

    def test_constrained_features_return_spin_permutation_pair(self):
        x_ab, x_ba = preprocess_constrained_enhancement_features(
            self.rho_up,
            self.rho_down,
            self.grad_up,
            self.grad_down,
            self.tau_up,
            self.tau_down,
        )
        x_swapped_ab, _ = preprocess_constrained_enhancement_features(
            self.rho_down,
            self.rho_up,
            self.grad_down,
            self.grad_up,
            self.tau_down,
            self.tau_up,
        )
        self.assertTrue(torch.allclose(x_ba, x_swapped_ab, atol=1.0e-6, rtol=1.0e-6))


if __name__ == "__main__":
    unittest.main()
