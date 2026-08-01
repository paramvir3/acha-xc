import unittest

import torch

from attn_dft import ACHARadialHoleFunctional
from attn_dft.stages import (
    SelfConsistentTargets,
    hydrogenic_one_electron_density,
    make_analytic_condition_cases,
    self_consistent_supervision_loss,
    train_exact_condition_epoch,
    verify_exact_conditions,
)


def _model() -> ACHARadialHoleFunctional:
    return ACHARadialHoleFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
    ).double()


class StagedTrainingTests(unittest.TestCase):
    def test_hydrogenic_case_is_a_normalized_consistent_density(self):
        for atomic_number in (1.0, 3.0):
            case = hydrogenic_one_electron_density(atomic_number, n_radial=48)
            electrons = float((case["rho_up"] * case["quadrature_weights"]).sum())
            self.assertAlmostEqual(electrons, 1.0, places=10)
            # tau must equal the von Weizsaecker value for a single orbital, and
            # the gradient must be the analytic gradient of the same density.
            grad_norm = torch.linalg.norm(case["grad_rho_up"], dim=-1)
            self.assertLess(
                float((grad_norm - 2.0 * atomic_number * case["rho_up"]).abs().max()), 1.0e-12
            )
            # tau = tau_W exactly for a single orbital.  Compare only where the
            # density has not underflowed to zero in the far tail.
            occupied = case["rho_up"] > 0.0
            tau_w = grad_norm[occupied].pow(2) / (8.0 * case["rho_up"][occupied])
            self.assertLess(float((case["tau_up"][occupied] - tau_w).abs().max()), 1.0e-12)
            self.assertTrue(torch.all(torch.isfinite(case["tau_up"])))

    def test_analytic_pretraining_update_is_finite(self):
        model = _model()
        cases = make_analytic_condition_cases(atomic_numbers=(1.0,), fractional_spins=(0.5,), n_radial=24)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        loss = train_exact_condition_epoch(model, optimizer, cases)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_uniform_gas_case_is_verified_not_fitted(self):
        cases = make_analytic_condition_cases(n_radial=24)
        roles = {case.kind: case.role for case in cases}
        self.assertEqual(roles["uniform_gas"], "verify")
        self.assertEqual(roles["one_electron"], "fit")
        self.assertEqual(roles["fractional_spin"], "fit")
        residuals = verify_exact_conditions(_model(), cases)
        # The uniform-gas limit is exact by construction; the one-electron
        # condition is genuinely unsatisfied and therefore worth training on.
        self.assertLess(residuals["uniform_gas[0]"], 1.0e-10)
        self.assertGreater(residuals["one_electron[0]"], 1.0e-3)

    def test_analytic_pretraining_reduces_the_one_electron_error(self):
        torch.manual_seed(0)
        model = _model()
        cases = make_analytic_condition_cases(
            atomic_numbers=(1.0, 2.0), fractional_spins=(), uniform_cells=(), n_radial=24
        )
        before = verify_exact_conditions(model, cases)["one_electron[0]"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-3)
        for _ in range(400):
            train_exact_condition_epoch(model, optimizer, cases)
        after = verify_exact_conditions(model, cases)["one_electron[0]"]
        self.assertLess(after, 0.5 * before)

    def test_self_consistent_loss_handles_energy_only_and_full_observables(self):
        energy_target = SelfConsistentTargets(energy=torch.tensor(-1.0))
        energy_loss = self_consistent_supervision_loss(
            {"energy": torch.tensor(-0.8)}, energy_target
        )
        self.assertAlmostEqual(float(energy_loss), 0.04, places=6)
        full_target = SelfConsistentTargets(
            energy=torch.tensor(-1.0),
            density=torch.tensor([1.0, 2.0]),
            forces=torch.tensor([[0.0, 0.2, 0.0]]),
        )
        full_loss = self_consistent_supervision_loss(
            {
                "energy": torch.tensor(-0.8),
                "density": torch.tensor([1.2, 1.8]),
                "forces": torch.tensor([[0.1, 0.1, 0.0]]),
            },
            full_target,
        )
        self.assertGreater(float(full_loss), float(energy_loss))


if __name__ == "__main__":
    unittest.main()
