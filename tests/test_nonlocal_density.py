r"""Density-anchored nonlocal attention.

The point of this block is that its anchors are a functional of the density, so
:math:`E_{\rm xc}` never acquires an explicit dependence on nuclear positions.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.hartree import hydrogenic_hartree_potential
from attn_dft.nonlocal_density import DensityAnchoredNonlocalBlock, density_anchors
from attn_dft.stages import hydrogenic_one_electron_density, uniform_gas_cell


def _randomized(mode: str, seed: int = 0) -> SemilocalACFunctional:
    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode=mode,
        use_dispersion=False, use_hartree_endpoint=True,
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).double() * 1.5)
    return model


class DensityAnchorTests(unittest.TestCase):
    def test_anchors_carry_the_whole_charge(self):
        """The anchor charges must sum to the electron count."""

        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        _, charges = density_anchors(
            case["rho_up"], case["grid_positions"], case["quadrature_weights"]
        )
        self.assertAlmostEqual(float(charges.sum()), 1.0, places=3)
        self.assertTrue(torch.all(charges > 0.0))

    def test_anchors_concentrate_where_the_density_is(self):
        """The heaviest anchor sits within one cell of the nucleus.

        Nothing tells the block where the nucleus is; the charge-weighted
        centroid finds it because that is where the charge is.  This is how the
        atom-centered inductive bias is recovered *without* assuming it.
        """

        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        anchors, charges = density_anchors(
            case["rho_up"], case["grid_positions"], case["quadrature_weights"], cell_size=1.0
        )
        heaviest = anchors[int(charges.argmax())]
        self.assertLess(float(torch.linalg.norm(heaviest)), 1.0)

    def test_separated_fragments_get_disjoint_anchors(self):
        """Two replicas 60 a0 apart give exactly twice the anchors."""

        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        single, _ = density_anchors(
            case["rho_up"], case["grid_positions"], case["quadrature_weights"]
        )
        shift = torch.tensor([0.0, 0.0, 60.0], dtype=torch.float64)
        pair, charges = density_anchors(
            torch.cat([case["rho_up"]] * 2),
            torch.cat([case["grid_positions"], case["grid_positions"] + shift]),
            torch.cat([case["quadrature_weights"]] * 2),
        )
        self.assertEqual(pair.shape[0], 2 * single.shape[0])
        self.assertAlmostEqual(float(charges.sum()), 2.0, places=3)

    def test_an_empty_system_produces_no_anchors_and_no_message(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        empty = torch.zeros_like(case["rho_up"])
        anchors, charges = density_anchors(
            empty, case["grid_positions"], case["quadrature_weights"]
        )
        self.assertEqual(anchors.shape, (0, 3))
        self.assertEqual(charges.shape, (0,))

        torch.manual_seed(0)
        block = DensityAnchoredNonlocalBlock(embedding_dim=16, latent_dim=8, n_kernels=3).double()
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.copy_(torch.randn(parameter.shape, dtype=torch.float64) * 0.5)
            message = block(
                h=torch.randn(empty.shape[0], 16, dtype=torch.float64),
                rho=empty,
                grid_positions=case["grid_positions"],
                quadrature_weights=case["quadrature_weights"],
            )
        self.assertEqual(float(message.abs().max()), 0.0)

    def test_block_output_is_finite_and_zero_at_initialization(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        torch.manual_seed(0)
        block = DensityAnchoredNonlocalBlock(embedding_dim=16, latent_dim=8, n_kernels=3).double()
        h = torch.randn(case["rho_up"].shape[0], 16, dtype=torch.float64)
        arguments = dict(
            h=h,
            rho=case["rho_up"],
            grid_positions=case["grid_positions"],
            quadrature_weights=case["quadrature_weights"],
        )
        with torch.no_grad():
            self.assertEqual(float(block(**arguments).abs().max()), 0.0)
            for parameter in block.parameters():
                parameter.copy_(torch.randn(parameter.shape, dtype=torch.float64) * 0.5)
            message = block(**arguments)
        self.assertTrue(torch.all(torch.isfinite(message)))


class DensityModeExactConditionTests(unittest.TestCase):
    """Every exact condition must survive the new block."""

    def test_one_electron_limit_is_still_structural(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        radius = torch.linalg.norm(case["grid_positions"], dim=-1)
        potential = hydrogenic_hartree_potential(radius, 1.0)
        errors = []
        with torch.no_grad():
            for seed in range(3):
                energy = float(_randomized("density", seed)(**case, v_hartree=potential).xc_energy)
                errors.append(abs(energy + 0.3125))
        self.assertLess(max(errors), 1.0e-5)
        # The residual seed dependence is the density tail, where tau and
        # tau_unif both reach the eps floor so alpha returns 1, the
        # one-electron indicator closes and the network is briefly live again.
        # It is 4e-7 Eh against a 0.3125 Eh energy.
        self.assertLess(max(errors) - min(errors), 1.0e-6)

    def test_uniform_gas_limit_is_still_exact(self):
        for rs in (1.0, 2.0, 5.0):
            density = 3.0 / (4.0 * math.pi * rs**3)
            cell = uniform_gas_cell(density / 2.0, density / 2.0, n_side=5)
            reference = float(
                torch.sum(
                    spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                    * cell["quadrature_weights"]
                )
            )
            arguments = dict(cell)
            arguments["grid_positions"] = torch.randn(
                cell["rho_up"].shape[0], 3, dtype=torch.float64
            )
            with torch.no_grad():
                energy = float(_randomized("density", 0)(**arguments).xc_energy)
            self.assertAlmostEqual(energy, reference, places=12)

    def test_size_consistency_is_still_exact(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        model = _randomized("density", 1)
        shift = torch.tensor([0.0, 0.0, 80.0], dtype=torch.float64)
        doubled = {key: torch.cat([value, value], dim=0) for key, value in case.items()}
        doubled["grid_positions"] = torch.cat(
            [case["grid_positions"], case["grid_positions"] + shift]
        )
        with torch.no_grad():
            single = float(model(**case).xc_energy)
            pair = float(model(**doubled).xc_energy)
        self.assertLess(abs(pair - 2.0 * single), 1.0e-12)

    def test_the_block_needs_no_nuclear_information(self):
        """`atom_positions` is never passed, so E_xc is a functional of n alone."""

        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        model = _randomized("density", 2)
        with torch.no_grad():
            without = float(model(**case).xc_energy)
            with_atoms = float(
                model(**case, atom_positions=torch.zeros(1, 3, dtype=torch.float64)).xc_energy
            )
        self.assertEqual(without, with_atoms)


if __name__ == "__main__":
    unittest.main()
