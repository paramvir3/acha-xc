import unittest

import torch

from attn_dft import ACHALowRankFunctionalCore
from attn_dft.stages import (
    SelfConsistentTargets,
    make_analytic_condition_cases,
    self_consistent_supervision_loss,
    train_exact_condition_epoch,
)


class StagedTrainingTests(unittest.TestCase):
    def test_analytic_pretraining_update_is_finite(self):
        model = ACHALowRankFunctionalCore(
            hidden_dim=8, rank=4, num_layers=1, n_coupling_nodes=1, sinkhorn_iterations=120
        ).double()
        cases = make_analytic_condition_cases(n_grid=5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        loss = train_exact_condition_epoch(model, optimizer, cases)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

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
