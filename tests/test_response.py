"""What functionals gain by finding their own densities, from tables and from calculations."""

from __future__ import annotations

import importlib.util
import unittest

import torch
from torch import nn

from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL
from attn_dft.descriptor_mesh import DescriptorMesh
from attn_dft.reaction_tables import RESPONSE_SHAPE, atom_record, closed_shell_record
from attn_dft.response import (
    closed_shell_response,
    learned_potential,
    pack,
    trial_functionals,
    unpack,
)

HAS_PYSCF = importlib.util.find_spec("pyscf") is not None
SMALL = "def2-svp"


def functional(seed: int, size: float) -> BoundedMetaGGA:
    """A functional that the tables were not chosen for, ``size`` times as far from r2SCAN."""

    torch.manual_seed(seed)
    model = BoundedMetaGGA().double()
    with torch.no_grad():
        for network in (model.exchange_network, model.correlation_network):
            *hidden, last = (m for m in network if isinstance(m, nn.Linear))
            for layer in hidden:
                layer.weight.mul_(3.0)
            last.weight.normal_(0.0, size * last.in_features**-0.5)
    return model


class Packing(unittest.TestCase):
    def test_half_precision_of_each_row(self) -> None:
        table = torch.randn(3, 50, 2, 5, dtype=torch.float64) * torch.tensor([1.0e-9, 1.0, 1.0e6])[:, None, None, None]
        record = pack(table)
        self.assertEqual(record["table"].dtype, torch.float16)
        error = (unpack(record) - table.flatten(1)).abs().amax(dim=1) / table.flatten(1).abs().amax(dim=1)
        self.assertLess(float(error.max()), 3.0e-4)

    def test_no_rows(self) -> None:
        self.assertEqual(unpack(pack(torch.zeros(0, 7, 2, 5))).shape, (0, 70))
        self.assertEqual(unpack(pack(torch.zeros(0, 0))).shape, (0, 0))


class TrialFunctionals(unittest.TestCase):
    def test_always_the_same_and_no_side_effects(self) -> None:
        torch.manual_seed(5)
        expected = torch.rand(1)
        torch.manual_seed(5)
        first, second = trial_functionals(2), trial_functionals(2)
        self.assertEqual(float(torch.rand(1)), float(expected))
        for a, b in zip(first, second):
            for p, q in zip(a.parameters(), b.parameters()):
                self.assertTrue(torch.equal(p, q))


class LearnedPotential(unittest.TestCase):
    def test_is_the_derivative_of_the_learned_energy(self) -> None:
        generator = torch.Generator().manual_seed(0)
        draw = torch.rand(6, 10, generator=generator, dtype=torch.float64)
        inputs = {"rho_up": 0.1 + draw[:, 0], "rho_down": 0.1 + draw[:, 1],
                  "grad_rho_up": draw[:, 2:5], "grad_rho_down": draw[:, 5:8],
                  "tau_up": 2.0 + draw[:, 8], "tau_down": 2.0 + draw[:, 9]}
        model = functional(3, 0.5)
        potential = learned_potential(model, inputs)

        def energy(fields: dict[str, torch.Tensor]) -> torch.Tensor:
            out = model(**fields, quadrature_weights=torch.ones(6, dtype=torch.float64))
            return (out.xc_energy_density - out.anchor_exchange_energy_density
                    - out.anchor_correlation_energy_density)

        for name, spin, field in (("rho_up", 0, 0), ("rho_down", 1, 0), ("tau_up", 0, 4), ("tau_down", 1, 4)):
            with torch.no_grad():
                up, down = (energy({**inputs, name: inputs[name] + h}) for h in (1.0e-5, -1.0e-5))
            torch.testing.assert_close(potential[:, spin, field], (up - down) / 2.0e-5, rtol=1.0e-6, atol=1.0e-8)
        shift = torch.tensor([0.0, 1.0e-5, 0.0], dtype=torch.float64)
        with torch.no_grad():
            up, down = (energy({**inputs, "grad_rho_down": inputs["grad_rho_down"] + h * shift}) for h in (1, -1))
        torch.testing.assert_close(potential[:, 1, 2], (up - down) / 2.0e-5, rtol=1.0e-6, atol=1.0e-8)


@unittest.skipUnless(HAS_PYSCF, "needs PySCF")
class GainOfSelfConsistency(unittest.TestCase):
    """To second order: small corrections, small basis sets."""

    def check(self, energy: list[float], pull: torch.Tensor) -> None:
        """``energy`` on r2SCAN's density and on the functional's own; found within 0.1 to 5 %."""

        actual = HARTREE_TO_KCAL_PER_MOL * (energy[1] - energy[0])
        self.assertLess(actual, -0.05)
        self.assertAlmostEqual(-HARTREE_TO_KCAL_PER_MOL * float(pull @ pull) / actual, 1.0, delta=0.1)

    def test_molecule(self) -> None:
        symbols, geometry = ("O", "H", "H"), [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]]
        fine, coarse = DescriptorMesh(), DescriptorMesh(shape=RESPONSE_SHAPE)
        start = closed_shell_record(symbols, geometry, fine, basis=SMALL, start_basis=SMALL)
        table = closed_shell_response(symbols, geometry, start["orbitals"], basis=SMALL)
        self.assertEqual(table["table"].dtype, torch.float16)
        for seed in (1, 2):
            model = functional(seed, 0.3)
            own = closed_shell_record(symbols, geometry, fine, basis=SMALL, start_basis=SMALL, model=model)
            with torch.no_grad():
                g = fine.learned_enhancement(model)
                energy = [r["base_energy"] + float(g[r["nodes"].long()] @ r["node_weights"].double())
                          for r in (start, own)]
                pull = unpack(table).double() @ coarse.learned_enhancement(model)[table["nodes"].long()]
            self.check(energy, pull)

    def test_atoms(self) -> None:
        for symbol in ("Be", "O"):
            start = atom_record(symbol, basis=SMALL, response=True)
            for seed in (1, 2):
                model = functional(seed, 0.3)
                own = atom_record(symbol, basis=SMALL, model=model)
                energy = []
                for record in (start, own):
                    points = record["inputs"]
                    with torch.no_grad():
                        out = model(**points)
                        learned = (out.xc_energy_density - out.anchor_exchange_energy_density
                                   - out.anchor_correlation_energy_density)
                    energy.append(record["base_energy"] + float(learned @ points["quadrature_weights"]))
                pull = unpack(start["response"]).double() @ learned_potential(model, start["inputs"]).flatten()
                self.check(energy, pull)

    def test_one_electron_gains_nothing(self) -> None:
        """The learned part vanishes for one orbital, so there is nothing to tabulate."""

        self.assertEqual(len(atom_record("H", basis=SMALL, response=True)["response"]["table"]), 0)


if __name__ == "__main__":
    unittest.main()
