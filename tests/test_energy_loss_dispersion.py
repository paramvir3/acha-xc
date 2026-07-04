import unittest

import torch

from attn_dft.dispersion import LearnedDampedDispersion
from attn_dft.energy import (
    B3LYPCoefficients,
    constrained_enhancement_energy_density,
    enhanced_b3lyp_energy_density,
    integrate_xc_energy,
    lda_exchange_per_particle,
    paper2025_postprocess,
    spin_lda_exchange_energy_density,
)
from attn_dft.losses import reaction_energy_loss, skala_weighted_reaction_energy_loss


class EnergyLossDispersionTests(unittest.TestCase):
    def test_lda_exchange_is_negative_and_scales_as_rho_one_third(self):
        rho = torch.tensor([1.0, 8.0])
        ex = lda_exchange_per_particle(rho)
        self.assertLess(float(ex[0]), 0.0)
        self.assertTrue(torch.allclose(ex[1] / ex[0], torch.tensor(2.0), atol=1.0e-6))

    def test_constrained_enhancement_recovers_spin_lda_at_factor_one(self):
        rho_up = torch.tensor([0.5, 1.2])
        rho_down = torch.tensor([0.7, 0.8])
        factor = torch.ones_like(rho_up)
        energy_density = constrained_enhancement_energy_density(rho_up, rho_down, factor)
        manual = spin_lda_exchange_energy_density(rho_up, rho_down)
        self.assertTrue(torch.allclose(energy_density, manual, atol=1.0e-7, rtol=1.0e-7))
        self.assertTrue((energy_density < 0.0).all())

    def test_2025_postprocess_and_integration(self):
        rho = torch.tensor([1.0, 2.0])
        zeta = torch.tensor([0.0, 0.5])
        h1 = torch.tensor([1.0, 1.2])
        h2 = torch.tensor([0.5, 0.25])
        eps = paper2025_postprocess(h1, h2, rho, zeta, beta=0.03)
        weights = torch.tensor([0.4, 0.6])
        result = integrate_xc_energy(eps, rho, weights, hf_exchange_energy=-2.0, alpha=0.25)
        manual = torch.sum(rho * eps * weights) - 0.5
        self.assertTrue(torch.allclose(result.total_xc_energy, manual))

    def test_b3lyp_enhancement_energy_density(self):
        coeff = B3LYPCoefficients(hf_alpha=0.2, slater=0.8, b88=0.72, vwn=0.19, lyp=0.81)
        one = torch.ones(3)
        out = enhanced_b3lyp_energy_density(
            exchange_factor_up=one,
            exchange_factor_down=one,
            correlation_factor=one,
            slater_x_up=one * -1.0,
            slater_x_down=one * -2.0,
            b88_x_up=one * -0.1,
            b88_x_down=one * -0.2,
            vwn_c=one * -0.3,
            lyp_c=one * -0.4,
            coefficients=coeff,
        )
        manual = 0.8 * -1.0 + 0.72 * -0.1 + 0.8 * -2.0 + 0.72 * -0.2
        manual += 0.19 * -0.3 + 0.81 * -0.4
        self.assertTrue(torch.allclose(out, torch.full((3,), manual)))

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
