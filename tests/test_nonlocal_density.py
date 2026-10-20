r"""Density attention: every claimed property, tested exactly.

The block replaced a Nystrom factorization through anchors on a lattice fixed
in space, which made the energy depend on where the molecule sat relative to
that lattice: a rigid translation of N2 changed E_xc by 5.8e-5 Eh.  Here the
two-point integral is evaluated itself, as local attention weighted by the
electron count of each cell, and the tests below hold it to the properties
that follow from that construction -- with arbitrary translation vectors, not
lattice vectors, and with weights small enough that nothing saturates.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.hartree import hydrogenic_hartree_potential
from attn_dft.nonlocal_density import DensityAttentionBlock, envelope
from attn_dft.stages import hydrogenic_one_electron_density, uniform_gas_cell

DTYPE = torch.float64


def _randomized(mode: str, seed: int = 0) -> SemilocalACFunctional:
    """Every weight at scale 1.5: right for identities that hold for any parameters."""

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


def _moderate(seed: int = 0, sigma: float = 0.1) -> SemilocalACFunctional:
    """Default initialization plus a small perturbation: nothing saturates.

    Scale-1.5 weights saturate every tanh downstream of the message, so the
    energy stops responding to it and an artefact of 3e-4 Eh measures as zero.
    Tests that need the energy to *respond* use these weights instead.
    """

    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=32, num_layers=2, nonlocal_mode="density", use_dispersion=False
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn(parameter.shape, generator=generator).double())
    return model.eval()


def _molecule(center=(0.0, 0.0, 0.0), n=900, seed=0, extent=8.0):
    """A two-centre density on a random point set; inputs for the functional."""

    generator = torch.Generator().manual_seed(seed)
    centre = torch.tensor(center, dtype=DTYPE)
    positions = torch.rand(n, 3, generator=generator, dtype=DTYPE) * extent - extent / 2 + centre
    a = centre + torch.tensor([0.0, 0.0, -0.7], dtype=DTYPE)
    b = centre + torch.tensor([0.0, 0.0, 0.7], dtype=DTYPE)
    rho, grad = torch.zeros(n, dtype=DTYPE), torch.zeros(n, 3, dtype=DTYPE)
    for nucleus, height in ((a, 1.6), (b, 1.1)):
        d = positions - nucleus
        e = height * torch.exp(-1.3 * d.pow(2).sum(-1))
        rho, grad = rho + e, grad - 2.6 * d * e.unsqueeze(-1)
    rho = rho + 1.0e-6
    uniform = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0)
    tau = 1.2 * uniform * rho.pow(5.0 / 3.0) + grad.pow(2).sum(-1) / (8.0 * rho)
    return {
        "rho_up": 0.55 * rho, "rho_down": 0.45 * rho,
        "grad_rho_up": 0.55 * grad, "grad_rho_down": 0.45 * grad,
        "tau_up": 0.55 * tau, "tau_down": 0.45 * tau,
        "grid_positions": positions,
        "quadrature_weights": torch.full((n,), extent**3 / n, dtype=DTYPE),
    }


def _energy(model, system):
    with torch.no_grad():
        return float(model(**system).xc_energy)


def _nonlocal_part(model, system):
    """E with the block minus E without it: what the tests must actually move."""

    with torch.no_grad():
        full = float(model(**system).xc_energy)
        block, model.nonlocal_block = model.nonlocal_block, None
        try:
            local = float(model(**system).xc_energy)
        finally:
            model.nonlocal_block = block
    return full - local


def _rotation(seed=0):
    generator = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=DTYPE))
    return q


class EuclideanInvarianceTests(unittest.TestCase):
    def test_the_block_contributes_so_the_invariance_tests_mean_something(self):
        model, system = _moderate(1), _molecule()
        self.assertGreater(abs(_nonlocal_part(model, system)), 1.0e-5)

    def test_translation_by_arbitrary_vectors_is_exact(self):
        """The defect this block was written to remove: 5.8e-5 Eh on N2 before."""

        model, system = _moderate(1), _molecule()
        reference = _energy(model, system)
        for shift in ((0.37, -1.29, 2.71), (0.5, 0.5, 0.5), (113.3, -57.1, 9.9)):
            moved = dict(system)
            moved["grid_positions"] = system["grid_positions"] + torch.tensor(shift, dtype=DTYPE)
            self.assertLess(abs(_energy(model, moved) - reference), 1.0e-12 * abs(reference), shift)

    def test_rotation_is_exact(self):
        model, system = _moderate(2), _molecule(seed=1)
        reference = _energy(model, system)
        for seed in range(3):
            rotation = _rotation(seed)
            turned = dict(system)
            turned["grid_positions"] = system["grid_positions"] @ rotation.T
            turned["grad_rho_up"] = system["grad_rho_up"] @ rotation.T
            turned["grad_rho_down"] = system["grad_rho_down"] @ rotation.T
            self.assertLess(abs(_energy(model, turned) - reference), 1.0e-12 * abs(reference))

    def test_the_order_of_the_grid_points_is_irrelevant(self):
        model, system = _moderate(3), _molecule(seed=2)
        permutation = torch.randperm(system["rho_up"].shape[0], generator=torch.Generator().manual_seed(4))
        shuffled = {key: value[permutation] for key, value in system.items()}
        self.assertLess(abs(_energy(model, shuffled) - _energy(model, system)),
                        1.0e-12 * abs(_energy(model, system)))


class LocalityTests(unittest.TestCase):
    def test_size_consistency_is_exact_for_large_fragments(self):
        for model in (_randomized("density", 4), _moderate(4)):
            a = _molecule((0.0, 0.0, 0.0), n=1500, seed=5)
            b = _molecule((40.0, -3.0, 1.0), n=1500, seed=6)
            joined = {key: torch.cat([a[key], b[key]]) for key in a}
            separate = _energy(model, a) + _energy(model, b)
            self.assertLess(abs(_energy(model, joined) - separate), 1.0e-12 * abs(separate))

    def test_blocking_and_culling_are_exact(self):
        torch.manual_seed(0)
        system = _molecule(n=1200, seed=7, extent=16.0)
        rho = system["rho_up"] + system["rho_down"]
        h = torch.randn(rho.shape[0], 16, dtype=DTYPE)
        block = DensityAttentionBlock(embedding_dim=16).double()
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.add_(0.3 * torch.randn(parameter.shape, dtype=DTYPE))
        arguments = dict(h=h, rho=rho, grid_positions=system["grid_positions"],
                         quadrature_weights=system["quadrature_weights"])
        with torch.no_grad():
            block.chunk_elements = 10**12           # one block, no culling
            whole = block(**arguments)
            block.chunk_elements = 50_000           # many small, culled blocks
            culled = block(**arguments)
        self.assertLess(float((whole - culled).abs().max()), 1.0e-12 * float(whole.abs().max()))

    def test_the_envelope_is_twice_differentiable_at_the_cutoff(self):
        cutoff = 4.0
        u2 = torch.tensor([cutoff**2], dtype=DTYPE, requires_grad=True)
        value = envelope(u2, cutoff)
        (first,) = torch.autograd.grad(value.sum(), u2, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), u2)
        self.assertEqual(float(value), 0.0)
        self.assertEqual(float(first), 0.0)
        self.assertEqual(float(second), 0.0)


class ContinuumLimitTests(unittest.TestCase):
    def test_the_output_converges_as_the_grid_is_refined(self):
        """The cell measure w_j n_j makes the sums quadratures of an integral."""

        torch.manual_seed(0)
        block = DensityAttentionBlock(embedding_dim=4).double()
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.add_(0.3 * torch.randn(parameter.shape, dtype=DTYPE))
        probes = torch.tensor([[0.3, 0.1, -0.2], [1.1, -0.4, 0.6], [-0.8, 0.9, 0.2]], dtype=DTYPE)

        def at_probes(n_radial):
            case = hydrogenic_one_electron_density(1.0, n_radial=n_radial)
            positions = torch.cat([case["grid_positions"], probes])
            rho = torch.cat([case["rho_up"], (1.0 / math.pi) * torch.exp(-2.0 * probes.norm(dim=-1))])
            weights = torch.cat([case["quadrature_weights"], torch.zeros(3, dtype=DTYPE)])
            r = positions.norm(dim=-1, keepdim=True)
            h = torch.cat([torch.exp(-r), positions / (1.0 + r)], dim=-1)   # smooth fields
            with torch.no_grad():
                return block(h=h, rho=rho, grid_positions=positions,
                             quadrature_weights=weights, damping=torch.ones_like(rho))[-3:]

        coarse, medium, fine = at_probes(24), at_probes(48), at_probes(96)
        first = float((medium - coarse).abs().max())
        second = float((fine - medium).abs().max())
        self.assertGreater(first, 0.0)
        self.assertLess(second, 0.5 * first)


class SmoothnessTests(unittest.TestCase):
    def test_the_position_derivative_matches_finite_differences(self):
        model, system = _moderate(5), _molecule(n=500, seed=8, extent=6.0)
        positions = system["grid_positions"].clone().requires_grad_(True)
        system_grad = dict(system, grid_positions=positions)
        model(**system_grad).xc_energy.backward()
        step = 1.0e-5
        for index in (0, 123, 377):
            for axis in range(3):
                plus, minus = system["grid_positions"].clone(), system["grid_positions"].clone()
                plus[index, axis] += step
                minus[index, axis] -= step
                numeric = (_energy(model, dict(system, grid_positions=plus))
                           - _energy(model, dict(system, grid_positions=minus))) / (2.0 * step)
                analytic = float(positions.grad[index, axis])
                self.assertLess(abs(numeric - analytic), 1.0e-6 * max(1.0, abs(analytic)),
                                (index, axis))


class ExactConditionTests(unittest.TestCase):
    """Every exact condition of the host functional must survive the block."""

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
        self.assertLess(max(errors) - min(errors), 1.0e-13)

    def test_uniform_gas_limit_is_still_exact(self):
        for rs in (1.0, 2.0, 5.0):
            density = 3.0 / (4.0 * math.pi * rs**3)
            cell = uniform_gas_cell(density / 2.0, density / 2.0, n_side=5)
            reference = float(torch.sum(
                spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                * cell["quadrature_weights"]))
            arguments = dict(cell)
            arguments["grid_positions"] = torch.randn(cell["rho_up"].shape[0], 3, dtype=DTYPE)
            self.assertAlmostEqual(_energy(_randomized("density", 0), arguments), reference, places=12)

    def test_the_block_needs_no_nuclear_information(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        model = _randomized("density", 2)
        with torch.no_grad():
            without = float(model(**case).xc_energy)
            with_atoms = float(model(**case, atom_positions=torch.zeros(1, 3, dtype=DTYPE)).xc_energy)
        self.assertEqual(without, with_atoms)

    def test_vacuum_gives_no_message_and_initialization_gives_none(self):
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        block = DensityAttentionBlock(embedding_dim=16).double()
        h = torch.randn(case["rho_up"].shape[0], 16, dtype=DTYPE)
        arguments = dict(h=h, rho=case["rho_up"], grid_positions=case["grid_positions"],
                         quadrature_weights=case["quadrature_weights"])
        with torch.no_grad():
            self.assertEqual(float(block(**arguments).abs().max()), 0.0)   # zero-init output
            for parameter in block.parameters():
                parameter.add_(0.5 * torch.randn(parameter.shape, dtype=DTYPE))
            empty = dict(arguments, rho=torch.zeros_like(case["rho_up"]))
            self.assertEqual(float(block(**empty).abs().max()), 0.0)
            self.assertTrue(torch.isfinite(block(**arguments)).all())


def _has_pyscf() -> bool:
    try:
        import pyscf  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_has_pyscf(), "PySCF is required")
class RealGridTests(unittest.TestCase):
    def test_a_translated_molecule_on_its_own_pyscf_grid_has_the_same_energy(self):
        """Becke grids move with the atoms, so the whole calculation must too."""

        from pyscf import dft, gto

        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

        model = _moderate(6)
        energies = []
        for shift in (0.0, 0.437):
            mol = gto.M(atom=f"N {shift} 0 0; N {shift} 0 1.0977", basis="sto-3g", verbose=0)
            mf = dft.RKS(mol)
            mf.xc = "lda"
            mf.grids.level = 1
            mf.kernel()
            grid = pyscf_mgga_grid_inputs(mol, mf.grids, mf.make_rdm1())
            inputs = {key: grid[key] for key in ("rho_up", "rho_down", "grad_rho_up",
                                                  "grad_rho_down", "tau_up", "tau_down",
                                                  "grid_positions", "quadrature_weights")}
            energies.append(_energy(model, inputs))
        self.assertLess(abs(energies[1] - energies[0]), 1.0e-9 * abs(energies[0]))


if __name__ == "__main__":
    unittest.main()
