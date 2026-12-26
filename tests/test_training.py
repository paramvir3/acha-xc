import unittest

import torch

from attn_dft import ACHARadialHoleFunctional
from attn_dft.training import (
    evaluate_reactions,
    reaction_batch_predictions,
    reaction_loss_from_predictions,
    split_reactions,
    train_reaction_epoch,
    validate_reaction_dataset,
)


class TrainingUtilitiesTests(unittest.TestCase):
    def _molecule(self, seed: int):
        generator = torch.Generator().manual_seed(seed)
        n = 5
        weights = torch.rand(n, generator=generator) + 0.1
        weights = weights / weights.sum()
        return {
            "base_energy": torch.tensor(-0.1 * seed),
            "rho_up": torch.rand(n, generator=generator) + 0.2,
            "rho_down": torch.rand(n, generator=generator) + 0.2,
            "grad_rho_up": torch.randn(n, 3, generator=generator) * 0.05,
            "grad_rho_down": torch.randn(n, 3, generator=generator) * 0.05,
            "tau_up": torch.rand(n, generator=generator) + 0.1,
            "tau_down": torch.rand(n, generator=generator) + 0.1,
            "grid_positions": torch.randn(n, 3, generator=generator),
            "quadrature_weights": weights,
            "atom_positions": torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]]),
            "atomic_numbers": torch.tensor([1, 1], dtype=torch.long),
        }

    def _dataset(self):
        return {
            "molecules": {
                "a": self._molecule(1),
                "b": self._molecule(2),
                "c": self._molecule(3),
            },
            "reactions": [
                {"stoich": {"a": -1.0, "b": 1.0}, "reference_energy": torch.tensor(0.1)},
                {"stoich": {"b": -1.0, "c": 1.0}, "reference_energy": torch.tensor(-0.2)},
                {"stoich": {"a": -1.0, "c": 1.0}, "reference_energy": torch.tensor(0.3)},
            ],
        }

    def test_dataset_validation_and_split(self):
        dataset = self._dataset()
        validate_reaction_dataset(dataset)
        train, validation = split_reactions(dataset["reactions"], validation_fraction=0.34, seed=7)
        self.assertEqual(len(train) + len(validation), len(dataset["reactions"]))
        broken = self._dataset()
        del broken["molecules"]["a"]["rho_up"]
        with self.assertRaises(ValueError):
            validate_reaction_dataset(broken)

    def test_grids_with_negative_weights_are_accepted(self):
        """Lebedev rules of PySCF's pruned grids have some; dropping them biases integrals."""

        dataset = self._dataset()
        dataset["molecules"]["a"]["quadrature_weights"][0] = -0.05
        validate_reaction_dataset(dataset)
        for bad in (0.0, float("nan"), float("inf")):
            dataset["molecules"]["a"]["quadrature_weights"][0] = bad
            with self.assertRaisesRegex(ValueError, "quadrature weights"):
                validate_reaction_dataset(dataset)

    def test_reaction_prediction_and_training_step_are_finite(self):
        torch.manual_seed(41)
        dataset = self._dataset()
        model = ACHARadialHoleFunctional(
            hidden_dim=16,
            num_layers=1,
            nonlocal_mode="local",
            use_dispersion=False,
        )
        predictions, references = reaction_batch_predictions(
            model,
            dataset,
            dataset["reactions"],
        )
        self.assertEqual(predictions.shape, references.shape)
        self.assertTrue(torch.isfinite(predictions).all())
        before = evaluate_reactions(model, dataset, dataset["reactions"], loss_type="mse")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        train_metrics = train_reaction_epoch(
            model=model,
            dataset=dataset,
            reactions=dataset["reactions"],
            optimizer=optimizer,
            batch_size=2,
            loss_type="mse",
        )
        after = evaluate_reactions(model, dataset, dataset["reactions"], loss_type="mse")
        self.assertTrue(torch.isfinite(torch.tensor(train_metrics.loss)))
        self.assertTrue(torch.isfinite(torch.tensor(after.loss)))
        self.assertEqual(before.n_reactions, after.n_reactions)

    def test_weighted_loss_alias_matches_legacy_name(self):
        predictions = torch.tensor([0.2, -0.1, 0.03])
        references = torch.tensor([0.1, -0.2, 0.0])
        weighted = reaction_loss_from_predictions(predictions, references, loss_type="weighted")
        legacy = reaction_loss_from_predictions(predictions, references, loss_type="skala")
        self.assertTrue(torch.allclose(weighted, legacy))


if __name__ == "__main__":
    unittest.main()
