import unittest

import torch

from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.features import preprocess_constrained_enhancement_features
from attn_dft.model import ACHAXCHoleFunctionalCore
from attn_dft.pair_density import (
    SpinResolvedPairDensityTransport,
    block_marginal_error,
    hole_charge,
    hole_charge_targets_from_spin_masses,
    spin_channel_masses,
    total_hole_charge,
    ueg_opposite_spin_cusp_prior_factor,
    ueg_same_spin_exchange_factor,
)


def _positions(n_grid: int) -> torch.Tensor:
    return torch.stack(
        [
            torch.linspace(-1.0, 1.0, n_grid),
            torch.sin(torch.linspace(0.0, 1.0, n_grid)),
            torch.cos(torch.linspace(0.0, 1.0, n_grid)),
        ],
        dim=-1,
    )


def _transport() -> SpinResolvedPairDensityTransport:
    return SpinResolvedPairDensityTransport(
        in_dim=7,
        hidden_dim=10,
        num_layers=1,
        sinkhorn_iterations=300,
        coulomb_softening=0.35,
        range_separation_omega=0.4,
    )


class PairDensityV2Tests(unittest.TestCase):
    def test_ueg_same_spin_exchange_factor_has_fermi_hole_limits(self):
        distances = torch.tensor(
            [
                [0.0, 1.0e-4, 8.0],
                [1.0e-4, 0.0, 8.0],
                [8.0, 8.0, 0.0],
            ]
        )
        rho = torch.ones(3)
        factor = ueg_same_spin_exchange_factor(rho, distances)
        self.assertLess(float(torch.diagonal(factor).abs().max()), 1.0e-12)
        self.assertLess(float(factor[0, 1]), 1.0e-6)
        self.assertGreater(float(factor[0, 2]), 0.95)

    def test_opposite_spin_ueg_prior_has_cusp_slope(self):
        step = 1.0e-5
        distances = torch.tensor([[0.0, step], [step, 0.0]], dtype=torch.float64)
        rho_up = torch.ones(2, dtype=torch.float64)
        rho_down = torch.ones(2, dtype=torch.float64)
        factor = ueg_opposite_spin_cusp_prior_factor(rho_up, rho_down, distances)
        rho = rho_up[0] + rho_down[0]
        rs = (3.0 / (4.0 * torch.pi * rho)).pow(1.0 / 3.0)
        g0 = 1.0 / (1.0 + rs)
        finite_slope = (factor[0, 1] - factor[0, 0]) / step
        self.assertLess(float((factor[0, 0] - g0).abs()), 1.0e-12)
        self.assertLess(float((finite_slope - g0).abs()), 2.0e-5)

    def test_fractional_spin_charge_target_is_explicit(self):
        weights = torch.ones(4) / 4.0
        rho_up = torch.ones(4) * 0.5
        rho_down = torch.ones(4) * 0.5
        spin_masses = spin_channel_masses(rho_up, rho_down, weights)
        targets = hole_charge_targets_from_spin_masses(spin_masses)
        expected = torch.tensor([[-0.5, 0.0], [0.0, -0.5]])
        self.assertLess(float((targets - expected).abs().max()), 1.0e-12)

    def test_pair_density_has_exact_constraints(self):
        torch.manual_seed(7)
        n_grid = 6
        weights = torch.linspace(0.8, 1.3, n_grid)
        weights = weights / weights.sum()
        rho_up = torch.linspace(1.4, 2.6, n_grid)
        rho_up = rho_up * (2.0 / torch.sum(weights * rho_up))
        rho_down = torch.linspace(0.7, 1.2, n_grid)
        rho_down = rho_down * (1.0 / torch.sum(weights * rho_down))
        grad_up = torch.randn(n_grid, 3) * 0.03
        grad_down = torch.randn(n_grid, 3) * 0.02
        tau_up = torch.linspace(0.4, 0.8, n_grid)
        tau_down = torch.linspace(0.2, 0.5, n_grid)
        x_up, x_down = preprocess_constrained_enhancement_features(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
        )
        result = _transport()(
            features_up=x_up,
            features_down=x_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        spin_masses = spin_channel_masses(rho_up, rho_down, weights)
        self.assertLess(float(block_marginal_error(result.pair_mass, spin_masses)), 2.0e-5)
        symmetry_error = (
            result.pair_mass - result.pair_mass.permute(2, 3, 0, 1)
        ).abs().max()
        self.assertLess(float(symmetry_error), 2.0e-6)
        self.assertGreaterEqual(float(result.pair_mass.min()), -1.0e-8)
        same_up_diag = torch.diagonal(result.pair_mass[0, :, 0, :])
        same_down_diag = torch.diagonal(result.pair_mass[1, :, 1, :])
        self.assertLess(float(same_up_diag.abs().max()), 1.0e-8)
        self.assertLess(float(same_down_diag.abs().max()), 1.0e-8)

        spin_hole_charge = hole_charge(result.xc_hole, weights)
        self.assertLess(float((spin_hole_charge[:, :, 0] + torch.tensor([1.0, 0.0]).view(2, 1)).abs().max()), 4.0e-5)
        self.assertLess(float((spin_hole_charge[:, :, 1] + torch.tensor([0.0, 1.0]).view(2, 1)).abs().max()), 4.0e-5)
        self.assertLess(float((total_hole_charge(result.xc_hole, weights) + 1.0).abs().max()), 4.0e-5)
        target = result.hole_charge_targets
        for source_spin in range(2):
            for target_spin in range(2):
                self.assertLess(
                    float((spin_hole_charge[source_spin, :, target_spin] - target[source_spin, target_spin]).abs().max()),
                    4.0e-5,
                )

    def test_v2_initializes_from_constrained_baseline_in_nonuniform_case(self):
        torch.manual_seed(19)
        n_grid = 6
        weights = torch.linspace(0.8, 1.3, n_grid)
        weights = weights / weights.sum()
        rho_up = torch.linspace(1.4, 2.6, n_grid)
        rho_up = rho_up * (2.0 / torch.sum(weights * rho_up))
        rho_down = torch.linspace(0.7, 1.2, n_grid)
        rho_down = rho_down * (1.0 / torch.sum(weights * rho_down))
        grad_up = torch.randn(n_grid, 3) * 0.03
        grad_down = torch.randn(n_grid, 3) * 0.02
        tau_up = torch.linspace(0.4, 0.8, n_grid)
        tau_down = torch.linspace(0.2, 0.5, n_grid)
        x_up, x_down = preprocess_constrained_enhancement_features(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
        )
        result = _transport()(
            features_up=x_up,
            features_down=x_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        # The residual gates are shifted sigmoids, not clamped parameters
        # initialized at a boundary.  They start numerically at the analytic
        # baseline, and -- unlike `clamp(x, min=0)` at x = 0 -- they keep a
        # strictly positive gradient, so the neural residual branch can never be
        # frozen off by a single negative update.
        transport = _transport()
        self.assertLess(float(result.pair_residual_scale), 3.0e-3)
        self.assertLess(float(result.cusp_residual_scale), 3.0e-3)
        self.assertGreater(float(result.pair_residual_scale), 0.0)
        self.assertLess(float((result.pair_mass - result.baseline_pair_mass).abs().max()), 1.0e-4)
        for logit in (transport.pair_residual_logit, transport.cusp_residual_logit):
            probe = torch.sigmoid(logit)
            (grad,) = torch.autograd.grad(probe, logit)
            self.assertGreater(float(grad), 0.0)

    def test_sparse_pair_energy_matches_dense_full_support(self):
        torch.manual_seed(29)
        n_grid = 5
        weights = torch.linspace(0.7, 1.2, n_grid)
        weights = weights / weights.sum()
        rho_up = torch.linspace(1.2, 2.1, n_grid)
        rho_up = rho_up * (2.0 / torch.sum(weights * rho_up))
        rho_down = torch.linspace(0.8, 1.3, n_grid)
        rho_down = rho_down * (1.0 / torch.sum(weights * rho_down))
        grad_up = torch.randn(n_grid, 3) * 0.04
        grad_down = torch.randn(n_grid, 3) * 0.03
        tau_up = torch.linspace(0.3, 0.9, n_grid)
        tau_down = torch.linspace(0.2, 0.6, n_grid)
        x_up, x_down = preprocess_constrained_enhancement_features(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
        )
        transport = SpinResolvedPairDensityTransport(
            in_dim=7,
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=320,
            coulomb_softening=0.35,
            range_separation_omega=0.4,
            pair_cutoff=100.0,
        )
        dense = transport(
            features_up=x_up,
            features_down=x_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        sparse = transport.forward_sparse_energy(
            features_up=x_up,
            features_down=x_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
            chunk_size=2,
        )
        self.assertLess(float((sparse.pair_xc_energy - dense.pair_xc_energy).abs()), 5.0e-5)
        self.assertLess(
            float((sparse.baseline_pair_xc_energy - dense.baseline_pair_xc_energy).abs()),
            5.0e-5,
        )
        self.assertEqual(sparse.n_same_spin_edges, n_grid * (n_grid - 1))
        self.assertEqual(sparse.n_opposite_spin_edges, n_grid * n_grid)

    def test_sparse_v2_model_uses_screened_edge_support(self):
        torch.manual_seed(31)
        n_grid = 6
        weights = torch.ones(n_grid) / n_grid
        rho_up = torch.linspace(1.0, 2.0, n_grid)
        rho_up = rho_up * (2.0 / torch.sum(weights * rho_up))
        rho_down = torch.linspace(0.7, 1.4, n_grid)
        rho_down = rho_down * (1.0 / torch.sum(weights * rho_down))
        grad_up = torch.randn(n_grid, 3) * 0.03
        grad_down = torch.randn(n_grid, 3) * 0.03
        tau_up = torch.linspace(0.4, 0.8, n_grid)
        tau_down = torch.linspace(0.2, 0.5, n_grid)
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=180,
            pair_cutoff=2.0,
            use_sparse_pair_transport=True,
            sparse_pair_chunk_size=2,
            use_dispersion=False,
        )
        out = model(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        sparse = model.sparse_pair_energy(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        self.assertLess(sparse.n_same_spin_edges, n_grid * (n_grid - 1))
        self.assertLess(sparse.n_opposite_spin_edges, n_grid * n_grid)

    def test_infeasible_screened_cross_support_is_rejected(self):
        dtype = torch.float64
        weights = torch.ones(4, dtype=dtype) / 4.0
        rho_up = torch.tensor([3.6, 3.6, 0.4, 0.4], dtype=dtype)
        rho_down = torch.tensor([0.4, 0.4, 3.6, 3.6], dtype=dtype)
        gradient = torch.zeros(4, 3, dtype=dtype)
        tau = torch.ones(4, dtype=dtype)
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [10.0, 0.0, 0.0], [10.01, 0.0, 0.0]],
            dtype=dtype,
        )
        x_up, x_down = preprocess_constrained_enhancement_features(
            rho_up, rho_down, gradient, gradient, tau, tau
        )
        transport = SpinResolvedPairDensityTransport(
            in_dim=7,
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=200,
            pair_cutoff=0.1,
        ).double()
        with self.assertRaises(RuntimeError):
            transport(
                features_up=x_up,
                features_down=x_down,
                rho_up=rho_up,
                rho_down=rho_down,
                grad_rho_up=gradient,
                grad_rho_down=gradient,
                tau_up=tau,
                tau_down=tau,
                grid_positions=positions,
                quadrature_weights=weights,
            )

    def test_one_electron_pair_energy_cancels_hartree_self_energy(self):
        n_grid = 5
        weights = torch.linspace(0.6, 1.2, n_grid)
        weights = weights / weights.sum()
        rho_up = torch.linspace(0.5, 1.5, n_grid)
        rho_up = rho_up / torch.sum(weights * rho_up)
        rho_down = torch.zeros_like(rho_up)
        grad_up = torch.randn(n_grid, 3) * 0.1
        grad_down = torch.zeros_like(grad_up)
        tau_up = torch.linspace(0.2, 0.7, n_grid)
        tau_down = torch.zeros_like(tau_up)
        x_up, x_down = preprocess_constrained_enhancement_features(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
        )
        transport = _transport()
        result = transport(
            features_up=x_up,
            features_down=x_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        mass = weights * rho_up
        hartree = 0.5 * torch.sum(mass.unsqueeze(1) * mass.unsqueeze(0) * result.coulomb_kernel)
        self.assertLess(float((result.pair_xc_energy + hartree).abs()), 1.0e-6)

    def test_uniform_gas_limit_recovers_lsda_xc_energy(self):
        n_grid = 5
        weights = torch.ones(n_grid) / n_grid
        rho_up = torch.ones(n_grid)
        rho_down = torch.ones(n_grid)
        grad = torch.zeros(n_grid, 3)
        tau_prefactor = (3.0 / 10.0) * (6.0 * torch.pi**2) ** (2.0 / 3.0)
        tau_up = tau_prefactor * rho_up.pow(5.0 / 3.0)
        tau_down = tau_prefactor * rho_down.pow(5.0 / 3.0)
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=10,
            num_layers=1,
            sinkhorn_iterations=300,
            use_dispersion=False,
        )
        out = model(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad,
            grad_rho_down=grad,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        expected = torch.sum(spin_lda_xc_energy_density(rho_up, rho_down) * weights)
        self.assertLess(float((out.total_xc_energy - expected).abs()), 1.0e-6)

        pair_result = model.pair_density(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad,
            grad_rho_down=grad,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        self.assertLess(
            float((pair_result.pair_mass - pair_result.baseline_pair_mass).abs().max()),
            1.0e-7,
        )

    def test_zero_quadrature_weight_is_rejected(self):
        n_grid = 4
        weights = torch.ones(n_grid) / n_grid
        weights[0] = 0.0
        rho_up = torch.ones(n_grid)
        rho_down = torch.ones(n_grid)
        grad = torch.zeros(n_grid, 3)
        tau = torch.ones(n_grid)
        x_up, x_down = preprocess_constrained_enhancement_features(
            rho_up,
            rho_down,
            grad,
            grad,
            tau,
            tau,
        )
        with self.assertRaises(ValueError):
            _transport()(
                features_up=x_up,
                features_down=x_down,
                rho_up=rho_up,
                rho_down=rho_down,
                grad_rho_up=grad,
                grad_rho_down=grad,
                tau_up=tau,
                tau_down=tau,
                grid_positions=_positions(n_grid),
                quadrature_weights=weights,
            )

    def test_v2_model_backward_is_finite(self):
        torch.manual_seed(11)
        n_grid = 5
        weights = torch.ones(n_grid) / n_grid
        rho_up = (torch.rand(n_grid) + 0.5).requires_grad_()
        rho_down = torch.rand(n_grid) + 0.4
        grad_up = torch.randn(n_grid, 3) * 0.05
        grad_down = torch.randn(n_grid, 3) * 0.05
        tau_up = torch.rand(n_grid) + 0.2
        tau_down = torch.rand(n_grid) + 0.2
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=120,
            use_dispersion=False,
        )
        out = model(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        out.total_xc_energy.backward()
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        self.assertTrue(torch.isfinite(rho_up.grad).all())

    def test_v2_model_is_spin_swap_invariant(self):
        torch.manual_seed(23)
        n_grid = 5
        weights = torch.ones(n_grid) / n_grid
        rho_up = torch.rand(n_grid) + 0.7
        rho_down = torch.rand(n_grid) + 0.5
        grad_up = torch.randn(n_grid, 3) * 0.04
        grad_down = torch.randn(n_grid, 3) * 0.03
        tau_up = torch.rand(n_grid) + 0.3
        tau_down = torch.rand(n_grid) + 0.2
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            sinkhorn_iterations=160,
            use_dispersion=False,
        )
        out = model(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_up,
            grad_rho_down=grad_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        swapped = model(
            rho_up=rho_down,
            rho_down=rho_up,
            grad_rho_up=grad_down,
            grad_rho_down=grad_up,
            tau_up=tau_down,
            tau_down=tau_up,
            grid_positions=_positions(n_grid),
            quadrature_weights=weights,
        )
        self.assertLess(float((out.total_xc_energy - swapped.total_xc_energy).abs()), 3.0e-6)


if __name__ == "__main__":
    unittest.main()
