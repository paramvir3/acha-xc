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


def _moderate(mode: str, seed: int = 0, sigma: float = 0.1) -> SemilocalACFunctional:
    """Default initialisation plus a small perturbation.

    ``_randomized`` draws every weight at scale 1.5, which is right for exact
    identities -- they must hold for any parameters -- but saturates every
    ``tanh`` downstream of the nonlocal message, so the energy stops responding
    to it at all: its derivative with respect to the grid positions is then
    exactly zero, and a translation artefact of 3e-4 Eh measures as 0.  Tests of
    *smooth* properties use unsaturated weights instead.
    """

    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=32, num_layers=2, nonlocal_mode=mode, use_dispersion=False
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn(parameter.shape, generator=generator).double())
    return model.eval()


class DensityAnchorTests(unittest.TestCase):
    def test_anchors_carry_the_whole_charge(self):
        """The anchor charges sum to the electron count, less the vacuum tail.

        Vertices below the charge threshold are dropped and those just above it
        are switched in smoothly, so a small, documented fraction is not
        carried: 0.04 % for a hydrogen atom at the default threshold.
        """

        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        _, charges = density_anchors(
            case["rho_up"], case["grid_positions"], case["quadrature_weights"]
        )
        self.assertGreater(float(charges.sum()), 0.999)
        self.assertLessEqual(float(charges.sum()), 1.0 + 1.0e-12)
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
        _, single_charges = density_anchors(
            case["rho_up"], case["grid_positions"], case["quadrature_weights"]
        )
        self.assertEqual(pair.shape[0], 2 * single.shape[0])
        # disjoint: the pair carries exactly twice what one replica carries
        self.assertAlmostEqual(float(charges.sum()), 2.0 * float(single_charges.sum()), places=12)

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


def _molecule_like(center, n=1600, seed=0, extent=12.0):
    """A diffuse blob spanning well over 512 occupied lattice vertices."""

    generator = torch.Generator().manual_seed(seed)
    centre = torch.tensor(center, dtype=torch.float64)
    positions = torch.rand(n, 3, generator=generator, dtype=torch.float64) * extent - extent / 2 + centre
    displacement = positions - centre
    rho = 0.4 * torch.exp(-0.15 * displacement.pow(2).sum(-1))
    gradient = -0.3 * displacement * rho.unsqueeze(-1)
    uniform = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0)
    tau = 1.2 * uniform * rho.pow(5.0 / 3.0) + gradient.pow(2).sum(-1) / (8.0 * rho)
    return {
        "rho_up": rho / 2, "rho_down": rho / 2,
        "grad_rho_up": gradient / 2, "grad_rho_down": gradient / 2,
        "tau_up": tau / 2, "tau_down": tau / 2,
        "grid_positions": positions,
        "quadrature_weights": torch.full((n,), extent**3 / n, dtype=torch.float64),
    }


def _join(*systems):
    return {key: torch.cat([system[key] for system in systems]) for key in systems[0]}


class AnchorExactnessTests(unittest.TestCase):
    """Properties the anchor construction must hold exactly, for any system size."""

    def test_size_consistency_holds_beyond_the_old_512_anchor_cap(self):
        """The cap ranked anchors globally; above it fragments interacted.

        Measured before the fix: E[A+B] - E[A] - E[B] = -6.5e-5 Eh with each
        fragment alone already over the cap.
        """

        model = _randomized("density", 4)
        a = _molecule_like((0.0, 0.0, 0.0), seed=1)
        b = _molecule_like((500.0, 0.0, 0.0), seed=2)
        anchors, _ = density_anchors(
            a["rho_up"] + a["rho_down"], a["grid_positions"], a["quadrature_weights"]
        )
        self.assertGreater(anchors.shape[0], 512)
        with torch.no_grad():
            separate = float(model(**a).xc_energy) + float(model(**b).xc_energy)
            together = float(model(**_join(a, b)).xc_energy)
        self.assertLess(abs(together - separate), 1.0e-11 * abs(separate))

    def test_the_energy_is_continuous_where_a_point_crosses_a_lattice_face(self):
        """Hard cells made E jump when a grid point changed cell.

        The energy is not translation invariant (see the module docstring), so
        it has a genuine slope under rigid displacement and the test cannot ask
        for zero change.  It asks instead that the change across a face be no
        larger than the slope predicts: a step there, of any size, fails.
        """

        model = _moderate("density", 5)
        system = _molecule_like((0.0, 0.0, 0.0), n=600, seed=3, extent=6.0)
        charge = (system["rho_up"] + system["rho_down"]) * system["quadrature_weights"]
        probe = int(torch.argmax(charge))
        x = float(system["grid_positions"][probe, 0])

        def energy(shift):
            moved = dict(system)
            moved["grid_positions"] = system["grid_positions"] + torch.tensor(
                [shift, 0.0, 0.0], dtype=torch.float64
            )
            with torch.no_grad():
                return float(model(**moved).xc_energy)

        step = 1.0e-10
        for face in (0.5, 1.0):          # B-spline switch and old cell face
            crossing = face - (x % 1.0)
            across = abs(energy(crossing + step) - energy(crossing - step))
            # slope measured close by, away from the face
            slope = abs(energy(crossing + 1.0e-3 + 1.0e-6) - energy(crossing + 1.0e-3 - 1.0e-6)) / 2.0e-6
            self.assertLess(across, 10.0 * slope * 2.0 * step + 1.0e-13, f"face {face}")

    def test_translation_by_a_lattice_vector_is_exact(self):
        model = _randomized("density", 6)
        system = _molecule_like((0.3, -0.2, 0.1), n=600, seed=4, extent=6.0)
        moved = dict(system)
        moved["grid_positions"] = system["grid_positions"] + torch.tensor(
            [3.0, -2.0, 7.0], dtype=torch.float64
        )
        with torch.no_grad():
            self.assertAlmostEqual(
                float(model(**system).xc_energy), float(model(**moved).xc_energy), places=12
            )

    def test_spatial_culling_is_exact(self):
        """Contracting each block against only the anchors in reach changes nothing."""

        torch.manual_seed(0)
        system = _join(
            _molecule_like((0.0, 0.0, 0.0), n=800, seed=5),
            _molecule_like((20.0, 0.0, 0.0), n=800, seed=6),
        )
        rho = system["rho_up"] + system["rho_down"]
        h = torch.randn(rho.shape[0], 16, dtype=torch.float64)
        block = DensityAnchoredNonlocalBlock(embedding_dim=16, latent_dim=8, n_kernels=3).double()
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.copy_(torch.randn(parameter.shape, dtype=torch.float64) * 0.5)
        arguments = dict(h=h, rho=rho, grid_positions=system["grid_positions"],
                         quadrature_weights=system["quadrature_weights"])
        with torch.no_grad():
            block.chunk_elements = 10**12          # one block: no culling at all
            whole = block(**arguments)
            block.chunk_elements = 20_000          # many small blocks, culled
            culled = block(**arguments)
            block.cache_elements = 0               # and recomputed in the return pass
            recomputed = block(**arguments)
        scale = float(whole.abs().max())
        self.assertLess(float((whole - culled).abs().max()), 1.0e-12 * scale)
        self.assertLess(float((whole - recomputed).abs().max()), 1.0e-12 * scale)

    def test_anchors_are_differentiable_in_the_grid_positions(self):
        """Grid-response forces need a finite, non-zero dE/dr_i through the block.

        A smoke test: hard cells also passed it, through the kernel distances.
        What hard cells broke is continuity of E itself, tested above.
        """

        model = _moderate("density", 7)
        system = _molecule_like((0.0, 0.0, 0.0), n=400, seed=8, extent=6.0)
        positions = system["grid_positions"].clone().requires_grad_(True)
        system["grid_positions"] = positions
        model(**system).xc_energy.backward()
        self.assertTrue(torch.isfinite(positions.grad).all())
        self.assertGreater(float(positions.grad.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
