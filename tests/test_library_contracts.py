r"""Contracts of smaller pieces that had none, or had a wrong one.

* the learned dispersion term is off by default and, when on, reported as
  its own component instead of being folded silently into "semilocal" XC;
* the local electron count and the hole-normalized self-interaction energy,
  public functions that had no test at all;
* the quintic cutoff is C^2, which its docstring understated;
* the correlation-strength descriptor of a uniform gas takes the values its
  docstring states, for any density.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.energy import spin_lda_exchange_energy_density
from attn_dft.hartree import (
    hydrogenic_hartree_potential,
    local_electron_count,
    normalized_self_interaction_energy_density,
    self_interaction_energy_density,
)
from attn_dft.kernels import quintic_cutoff
from attn_dft.sce import correlation_strength
from attn_dft.stages import hydrogenic_one_electron_density

DTYPE = torch.float64


class DispersionTests(unittest.TestCase):
    def test_it_is_off_by_default(self):
        self.assertIsNone(SemilocalACFunctional(hidden_dim=8, num_layers=1).dispersion)

    def test_when_on_it_is_reported_separately(self):
        torch.manual_seed(0)
        model = SemilocalACFunctional(hidden_dim=8, num_layers=1, nonlocal_mode="local",
                                      use_dispersion=True).double()
        case = hydrogenic_one_electron_density(1.0, n_radial=24)
        pair = {key: torch.cat([value, value]) for key, value in case.items()}
        pair["grid_positions"] = torch.cat([case["grid_positions"],
                                            case["grid_positions"] + torch.tensor([0.0, 0.0, 3.0], dtype=DTYPE)])
        arguments = dict(pair, atom_positions=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], dtype=DTYPE),
                         atomic_numbers=torch.tensor([1, 1]))
        with torch.no_grad():
            result = model(**arguments)
            wrapped = model.energy(**arguments)
        semilocal = float((result.xc_energy_density * pair["quadrature_weights"]).sum())
        self.assertIsNotNone(result.dispersion_energy)
        self.assertLess(float(result.dispersion_energy), 0.0)
        self.assertAlmostEqual(float(wrapped.dispersion_energy), float(result.dispersion_energy), places=14)
        self.assertAlmostEqual(float(wrapped.semilocal_xc_energy), semilocal, places=12)
        self.assertAlmostEqual(float(wrapped.total_xc_energy),
                               semilocal + float(result.dispersion_energy), places=12)


class LocalElectronCountTests(unittest.TestCase):
    """N_loc(r) = int n(r') exp(-u^2/2L^2) f(u^2) dr', with f compact at 4L."""

    def test_it_is_the_windowed_integral_it_claims_to_be(self):
        """At the nucleus, against an independent radial quadrature."""

        window = 3.0
        case = hydrogenic_one_electron_density(1.0, n_radial=96)
        positions = torch.cat([case["grid_positions"], torch.zeros(1, 3, dtype=DTYPE)])
        rho = torch.cat([case["rho_up"], torch.tensor([1.0 / math.pi], dtype=DTYPE)])
        weights = torch.cat([case["quadrature_weights"], torch.zeros(1, dtype=DTYPE)])
        at_nucleus = float(local_electron_count(rho, positions, weights, window=window, floor=0.0)[-1])
        r = torch.linspace(0.0, 4.0 * window, 200001, dtype=DTYPE)
        integrand = (4.0 * math.pi * r**2 * torch.exp(-2.0 * r) / math.pi
                     * torch.exp(-r**2 / (2.0 * window**2))
                     * (1.0 - r**2 / (4.0 * window) ** 2).clamp(min=0.0) ** 3)
        reference = float(torch.trapz(integrand, r))
        self.assertLess(abs(at_nucleus - reference), 1.0e-4)

    def test_it_is_linear_in_the_density(self):
        """Two overlapping atoms count exactly the sum of their counts."""

        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        positions = case["grid_positions"]
        a = case["rho_up"]
        b = (1.0 / math.pi) * torch.exp(-2.0 * torch.linalg.norm(
            positions - torch.tensor([0.0, 0.0, 1.4], dtype=DTYPE), dim=-1))
        weights = case["quadrature_weights"]
        count = lambda rho: local_electron_count(rho, positions, weights, floor=0.0)  # noqa: E731
        self.assertLess(float((count(a + b) - count(a) - count(b)).abs().max()), 1.0e-13)

    def test_it_is_local_and_translation_invariant(self):
        single = hydrogenic_one_electron_density(1.0, n_radial=48)
        alone = local_electron_count(single["rho_up"], single["grid_positions"],
                                     single["quadrature_weights"], floor=0.0)
        shift = torch.tensor([0.0, 0.0, 500.0], dtype=DTYPE)      # beyond grid extent + 4L
        positions = torch.cat([single["grid_positions"], single["grid_positions"] + shift])
        rho = torch.cat([single["rho_up"]] * 2)
        weights = torch.cat([single["quadrature_weights"]] * 2)
        together = local_electron_count(rho, positions, weights, floor=0.0)
        n = alone.shape[0]
        self.assertLess(float((together[:n] - alone).abs().max()), 1.0e-14)
        moved = local_electron_count(rho, positions + torch.tensor([0.31, -2.7, 5.5], dtype=DTYPE),
                                     weights, floor=0.0)
        self.assertLess(float((moved - together).abs().max()), 1.0e-13)


class NormalizedSelfInteractionTests(unittest.TestCase):
    def test_a_unit_count_recovers_the_exact_one_electron_endpoint(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        radius = torch.linalg.norm(case["grid_positions"], dim=-1)
        potential = hydrogenic_hartree_potential(radius, 1.0)
        zero, one = torch.zeros_like(potential), torch.ones_like(potential)
        normalized = normalized_self_interaction_energy_density(
            case["rho_up"], case["rho_down"], potential, zero, one, one)
        plain = self_interaction_energy_density(case["rho_up"], case["rho_down"], potential, zero)
        self.assertEqual(float((normalized - plain).abs().max()), 0.0)
        energy = float((normalized * case["quadrature_weights"]).sum())
        self.assertLess(abs(energy + 0.3125), 1.0e-4)      # -E_H[n_1s] = -5/16

    def test_a_count_of_k_divides_the_endpoint_by_k(self):
        rho = torch.rand(50, dtype=DTYPE)
        potential = torch.rand(50, dtype=DTYPE)
        three = torch.full_like(rho, 3.0)
        a = normalized_self_interaction_energy_density(rho, rho, potential, potential, three, three)
        b = self_interaction_energy_density(rho, rho, potential, potential) / 3.0
        self.assertLess(float((a - b).abs().max()), 1.0e-15)


class SmallContractTests(unittest.TestCase):
    def test_the_quintic_cutoff_is_twice_differentiable_at_the_cutoff(self):
        cutoff = 4.0
        distance = torch.tensor([cutoff], dtype=DTYPE, requires_grad=True)
        value = quintic_cutoff(distance, cutoff)
        (first,) = torch.autograd.grad(value.sum(), distance, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), distance)
        self.assertEqual((float(value), float(first), float(second)), (0.0, 0.0, 0.0))

    def test_eta_of_a_uniform_gas_is_density_independent_and_as_documented(self):
        rs = torch.logspace(-1, 2, 50, dtype=DTYPE)
        n = 3.0 / (4.0 * math.pi * rs**3)
        for zeta, expected in ((0.0, 0.4886), (1.0, 0.3557)):
            up, down = 0.5 * n * (1.0 + zeta), 0.5 * n * (1.0 - zeta)
            eta = correlation_strength(spin_lda_exchange_energy_density(up, down), n)
            self.assertLess(float((eta - eta[0]).abs().max()), 1.0e-14)
            self.assertAlmostEqual(float(eta[0]), expected, places=4)


if __name__ == "__main__":
    unittest.main()
