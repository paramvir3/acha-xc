import unittest

import torch

from attn_dft.model import (
    ACHAFunctionalCore,
    ConstrainedAttentionFunctionalCore,
    Paper2025ADFunctionalCore,
    Paper2026B3LYPAttFFunctionalCore,
)


class ModelSmokeTests(unittest.TestCase):
    def _density_inputs(self, n=10):
        torch.manual_seed(12)
        rho_up = (torch.rand(n) + 0.2).requires_grad_()
        rho_down = (torch.rand(n) + 0.2).requires_grad_()
        grad_up = torch.randn(n, 3) * 0.05
        grad_down = torch.randn(n, 3) * 0.05
        tau_up = torch.rand(n) + 0.1
        tau_down = torch.rand(n) + 0.1
        grid = torch.randn(n, 3)
        weights = torch.rand(n) + 0.1
        weights = weights / weights.sum()
        return rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights

    def test_2025_core_forward_backward_is_finite(self):
        args = self._density_inputs()
        model = Paper2025ADFunctionalCore(hidden_dim=12, num_layers=1, attention_cutoff=None)
        out = model(*args, hf_exchange_energy=-1.0)
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        out.total_xc_energy.backward()
        self.assertTrue(torch.isfinite(args[0].grad).all())
        self.assertTrue(torch.isfinite(args[1].grad).all())

    def test_2026_core_local_forward_backward_is_finite(self):
        args = self._density_inputs(n=8)
        rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights = args
        atom_positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        atomic_numbers = torch.tensor([1, 1], dtype=torch.long)
        n = rho_up.shape[0]
        base = {
            "slater_x_up": -0.5 * torch.ones(n),
            "slater_x_down": -0.45 * torch.ones(n),
            "b88_x_up": -0.05 * torch.ones(n),
            "b88_x_down": -0.04 * torch.ones(n),
            "vwn_c": -0.02 * torch.ones(n),
            "lyp_c": -0.03 * torch.ones(n),
        }
        model = Paper2026B3LYPAttFFunctionalCore(
            hidden_dim=10,
            num_layers=1,
            nonlocal_mode="local",
            use_dispersion=True,
        )
        out = model(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
            grid,
            weights,
            atom_positions,
            atomic_numbers,
            hf_exchange_energy=-0.7,
            **base,
        )
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        out.total_xc_energy.backward()
        self.assertTrue(torch.isfinite(rho_up.grad).all())
        self.assertTrue(torch.isfinite(rho_down.grad).all())

    def test_2026_core_attf_forward_is_finite(self):
        args = self._density_inputs(n=7)
        rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights = args
        atom_positions = torch.tensor([[0.0, 0.0, 0.0], [1.2, -0.3, 0.2]])
        atomic_numbers = torch.tensor([6, 1], dtype=torch.long)
        n = rho_up.shape[0]
        base = {
            "slater_x_up": -0.5 * torch.ones(n),
            "slater_x_down": -0.45 * torch.ones(n),
            "b88_x_up": -0.05 * torch.ones(n),
            "b88_x_down": -0.04 * torch.ones(n),
            "vwn_c": -0.02 * torch.ones(n),
            "lyp_c": -0.03 * torch.ones(n),
        }
        model = Paper2026B3LYPAttFFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            nonlocal_mode="attf",
            attention_cutoff=4.0,
            use_dispersion=True,
        )
        out = model(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
            grid,
            weights,
            atom_positions,
            atomic_numbers,
            hf_exchange_energy=-0.7,
            **base,
        )
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        self.assertIsNotNone(out.dispersion_energy)

    def test_constrained_attention_core_forward_backward_is_finite(self):
        args = self._density_inputs(n=8)
        rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights = args
        atom_positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.1, -0.2]])
        atomic_numbers = torch.tensor([6, 1], dtype=torch.long)
        model = ConstrainedAttentionFunctionalCore(
            hidden_dim=10,
            num_layers=1,
            nonlocal_mode="local",
            use_dispersion=True,
        )
        out = model(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
            grid,
            weights,
            atom_positions=atom_positions,
            atomic_numbers=atomic_numbers,
        )
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        self.assertIsNotNone(out.epsilon_xc)
        out.total_xc_energy.backward()
        self.assertTrue(torch.isfinite(rho_up.grad).all())
        self.assertTrue(torch.isfinite(rho_down.grad).all())

    def test_constrained_attention_core_is_spin_swap_invariant(self):
        args = self._density_inputs(n=6)
        rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights = args
        model = ConstrainedAttentionFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            nonlocal_mode="local",
            use_dispersion=False,
        )
        out = model(rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights)
        out_swapped = model(
            rho_down,
            rho_up,
            grad_down,
            grad_up,
            tau_down,
            tau_up,
            grid,
            weights,
        )
        self.assertTrue(
            torch.allclose(
                out.total_xc_energy,
                out_swapped.total_xc_energy,
                atol=1.0e-6,
                rtol=1.0e-6,
            )
        )

    def test_acha_core_forward_backward_is_finite(self):
        args = self._density_inputs(n=7)
        rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights = args
        atom_positions = torch.tensor([[0.0, 0.0, 0.0], [1.3, 0.1, 0.0]])
        atomic_numbers = torch.tensor([8, 1], dtype=torch.long)
        model = ACHAFunctionalCore(
            hidden_dim=10,
            num_layers=1,
            nonlocal_mode="local",
            use_dispersion=True,
            hole_hidden_dim=8,
        )
        with torch.no_grad():
            model.hole.amplitude[-1].bias.fill_(0.2)
        out = model(
            rho_up,
            rho_down,
            grad_up,
            grad_down,
            tau_up,
            tau_down,
            grid,
            weights,
            atom_positions=atom_positions,
            atomic_numbers=atomic_numbers,
        )
        self.assertTrue(torch.isfinite(out.total_xc_energy))
        self.assertIsNotNone(out.hole_residual_energy)
        self.assertFalse(torch.allclose(out.hole_residual_energy, torch.zeros_like(out.hole_residual_energy)))
        expected_total = out.semilocal_xc_energy + out.hole_residual_energy
        if out.dispersion_energy is not None:
            expected_total = expected_total + out.dispersion_energy
        self.assertTrue(torch.allclose(out.total_xc_energy, expected_total, atol=1.0e-7, rtol=1.0e-7))
        out.total_xc_energy.backward()
        self.assertTrue(torch.isfinite(rho_up.grad).all())
        self.assertTrue(torch.isfinite(rho_down.grad).all())

    def test_acha_core_is_spin_swap_invariant_with_hole_residual(self):
        args = self._density_inputs(n=6)
        rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights = args
        model = ACHAFunctionalCore(
            hidden_dim=8,
            num_layers=1,
            nonlocal_mode="local",
            use_dispersion=False,
            hole_hidden_dim=8,
        )
        with torch.no_grad():
            model.hole.amplitude[-1].bias.fill_(0.3)
        out = model(rho_up, rho_down, grad_up, grad_down, tau_up, tau_down, grid, weights)
        out_swapped = model(
            rho_down,
            rho_up,
            grad_down,
            grad_up,
            tau_down,
            tau_up,
            grid,
            weights,
        )
        self.assertTrue(
            torch.allclose(
                out.total_xc_energy,
                out_swapped.total_xc_energy,
                atol=1.0e-6,
                rtol=1.0e-6,
            )
        )


if __name__ == "__main__":
    unittest.main()
