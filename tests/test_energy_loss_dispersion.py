import unittest

import torch

from attn_dft.dispersion import LearnedDampedDispersion
from attn_dft.energy import spin_lda_exchange_energy_density, spin_lda_xc_energy_density
from attn_dft.losses import reaction_energy_loss, skala_weighted_reaction_energy_loss


class EnergyLossDispersionTests(unittest.TestCase):
    def test_reaction_energy_loss(self):
        species = torch.tensor([-1.0, -2.0, -3.5])
        stoich = torch.tensor([[-1.0, -1.0, 1.0], [0.0, -2.0, 1.0]])
        ref = torch.tensor([-0.4, 0.6])
        loss = reaction_energy_loss(species, stoich, ref, reduction="none")
        manual = (stoich @ species - ref).pow(2)
        self.assertTrue(torch.allclose(loss, manual))

    def test_skala_weighted_reaction_energy_loss(self):
        species = torch.tensor([-1.0, -2.0, -3.5])
        stoich = torch.tensor([[-1.0, -1.0, 1.0], [0.0, -2.0, 1.0]])
        ref = torch.tensor([-0.4, 0.6])
        loss = skala_weighted_reaction_energy_loss(species, stoich, ref, reduction="none")
        manual = (stoich @ species - ref).pow(2) / (1.0e-4 + ref.abs())
        self.assertTrue(torch.allclose(loss, manual))

    def test_dispersion_has_r_minus_6_tail_and_finite_short_range(self):
        disp = LearnedDampedDispersion(init_c6=10.0, init_r0=0.1, s6=1.0)
        z = torch.tensor([6, 6], dtype=torch.long)
        far = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        farther = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        e_far = disp(z, far)
        e_farther = disp(z, farther)
        self.assertAlmostEqual(float(e_far / e_farther), 64.0, delta=2.0)
        near = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertTrue(torch.isfinite(disp(z, near)))


if __name__ == "__main__":
    unittest.main()
