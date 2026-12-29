"""The averaged density matrix: values, exact conditions, potential, tables and response."""

from __future__ import annotations

import importlib.util
import math
import unittest

import torch
from torch import nn

from attn_dft.averaged_density_matrix import (
    UNIFORM_RATIO,
    AveragedBasis,
    averaged_numint,
    occupied_orbitals,
    width_exponent,
)
from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.checkpoints import build_model, checkpoint_payload, load_model, model_config
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL, PI
from attn_dft.descriptor_mesh import DescriptorMesh
from attn_dft.reaction_fit import learned_density, parameter_derivatives
from attn_dft.reaction_tables import AVERAGED_RESPONSE_SHAPE, atom_record, closed_shell_record, learned_energy
from attn_dft.response import closed_shell_response, learned_potential, unpack
from attn_dft.stability import closed_shell_probes, polarized_probes, ripples, with_average

HAS_PYSCF = importlib.util.find_spec("pyscf") is not None
SMALL = "def2-svp"
WATER = ("O", "H", "H"), [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]]
TEST_SHAPE = (24, 28, 28, 18)


def functional(seed: int, size: float) -> BoundedMetaGGA:
    torch.manual_seed(seed)
    model = BoundedMetaGGA(averaged_density_matrix=True).double()
    with torch.no_grad():
        for network in (model.exchange_network, model.correlation_network):
            *hidden, last = (m for m in network if isinstance(m, nn.Linear))
            for layer in hidden:
                layer.weight.mul_(3.0)
            last.weight.normal_(0.0, size * last.in_features**-0.5)
    return model


def learned(model: nn.Module, points: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return learned_density(model(**points))[0]


class ExactConditions(unittest.TestCase):
    def setUp(self) -> None:
        self.points = with_average(polarized_probes(400))
        self.model = functional(1, 1.0)

    def test_untrained_is_r2scan(self) -> None:
        change = learned(BoundedMetaGGA(averaged_density_matrix=True).double(), self.points)
        self.assertLess(float(change.abs().max()), 1.0e-15)

    def test_reads_the_average(self) -> None:
        moved = {**self.points, "gamma_up": 0.9 * self.points["gamma_up"]}
        self.assertGreater(float((learned(self.model, moved) - learned(self.model, self.points)).abs().max()), 0.0)
        with self.assertRaises(ValueError):
            self.model(**{k: v for k, v in self.points.items() if not k.startswith("gamma")})

    def test_the_semilocal_functional_ignores_it(self) -> None:
        plain = BoundedMetaGGA().double()
        with torch.no_grad():
            plain.exchange_network[-1].weight.fill_(0.3)
        bare = {k: v for k, v in self.points.items() if not k.startswith("gamma")}
        self.assertTrue(torch.equal(learned(plain, self.points), learned(plain, bare)))

    def test_uniform_gas_for_any_value(self) -> None:
        rho = torch.logspace(-3, 1, 9, dtype=torch.float64)
        tau = 0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * rho.pow(5.0 / 3.0)
        flat = torch.zeros(9, 3, dtype=torch.float64)
        change = learned(self.model, dict(
            rho_up=rho, rho_down=rho, grad_rho_up=flat, grad_rho_down=flat, tau_up=tau, tau_down=tau,
            quadrature_weights=torch.ones(9), gamma_up=0.6 * rho, gamma_down=0.9 * rho))
        self.assertLess(float((change / rho.pow(4.0 / 3.0)).abs().max()), 1.0e-14)

    def test_spin_scaling_and_uniform_scaling_of_exchange(self) -> None:
        points, scale = self.points, 2.7
        with torch.no_grad():
            whole = self.model(**points).exchange_energy_density
            half = [self.model(**{f"{f}_{t}": points[f"{f}_{s}"] for f in ("rho", "grad_rho", "tau", "gamma")
                                  for t in ("up", "down")}, quadrature_weights=points["quadrature_weights"])
                    .exchange_energy_density for s in ("up", "down")]
            power = {"rho": 3, "grad_rho": 4, "tau": 5, "gamma": 3}
            scaled = self.model(**{f"{f}_{s}": scale**p * points[f"{f}_{s}"] for f, p in power.items()
                                   for s in ("up", "down")},
                                quadrature_weights=points["quadrature_weights"]).exchange_energy_density
        torch.testing.assert_close(whole, 0.5 * (half[0] + half[1]), rtol=1.0e-12, atol=0.0)
        torch.testing.assert_close(scaled, scale**4 * whole, rtol=1.0e-10, atol=0.0)

    def test_bounds(self) -> None:
        with torch.no_grad():
            result = functional(2, 30.0)(**self.points)
        self.assertLessEqual(float(result.correlation_energy_density.max()), 0.0)
        self.assertGreater(float(result.exchange_enhancement.min()), 0.0)
        self.assertLessEqual(float(result.exchange_enhancement.max()), 1.7581)

    def test_checkpoint(self) -> None:
        config = model_config({"averaged_density_matrix": True})
        model = build_model(config).double()
        again, _ = load_model(checkpoint_payload(model, config))
        self.assertTrue(again.averaged_density_matrix)
        self.assertFalse(build_model({}).averaged_density_matrix)

    def test_parameter_derivatives(self) -> None:
        points = {k: v[:5] for k, v in self.points.items()}
        parameters = list(self.model.parameters())
        ((_, _, (found,)),) = parameter_derivatives(self.model, points, learned_density)
        (values,) = learned_density(self.model(**points))
        for k in range(5):
            slope = torch.autograd.grad(values[k], parameters, retain_graph=True, allow_unused=True)
            expected = torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                  for p, g in zip(parameters, slope)])
            torch.testing.assert_close(found[k], expected, rtol=1.0e-9, atol=1.0e-12)

    def test_potential(self) -> None:
        """The same with and without gradients switched on, and the slope of the energy."""

        points = {k: v[:50] for k, v in self.points.items() if k != "quadrature_weights"}
        potential = learned_potential(self.model, points)
        with torch.no_grad():
            self.assertTrue(torch.equal(learned_potential(self.model, points), potential))
        ones = {"quadrature_weights": torch.ones(50, dtype=torch.float64)}
        for k, spin in enumerate(("up", "down")):
            step = 1.0e-5 * points[f"rho_{spin}"]
            up, down = (learned(self.model, {**points, **ones, f"gamma_{spin}": points[f"gamma_{spin}"] + s * step})
                        for s in (1.0, -1.0))
            torch.testing.assert_close(potential[:, k, 5], (up - down) / (2.0 * step), rtol=1.0e-5, atol=1.0e-7)

    def test_probes(self) -> None:
        closed = with_average(closed_shell_probes(200))
        self.assertTrue(torch.equal(closed["gamma_up"], closed["gamma_down"]))
        self.assertTrue(torch.isfinite(ripples(self.model, closed).values).all())


class Mesh(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = DescriptorMesh(TEST_SHAPE)
        draw = torch.rand(300, 4, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
        rho = torch.exp(-5.0 + 6.0 * draw[:, 0])
        kf = (3.0 * PI**2 * rho).pow(1.0 / 3.0)
        gradient = 2.0 * kf * rho * 2.0 * draw[:, 1]
        tau = gradient.pow(2) / (8.0 * rho) + 3.0 * draw[:, 2] * 0.3 * kf.pow(2) * rho
        self.fields = [rho, gradient, tau, rho * (UNIFORM_RATIO + 0.2 * (draw[:, 3] - 0.5))]
        self.weights = torch.ones(300, dtype=torch.float64)

    def test_energy_of_the_grid(self) -> None:
        model = functional(4, 0.5)
        rho, gradient, tau, gamma = self.fields
        direction = torch.zeros(300, 3, dtype=torch.float64)
        direction[:, 0] = 0.5 * gradient
        exact = float(learned(model, dict(
            rho_up=0.5 * rho, rho_down=0.5 * rho, grad_rho_up=direction, grad_rho_down=direction,
            tau_up=0.5 * tau, tau_down=0.5 * tau, gamma_up=0.5 * gamma, gamma_down=0.5 * gamma,
            quadrature_weights=self.weights)).sum())
        with torch.no_grad():
            found = float(self.mesh.deposit(self.weights, *self.fields) @ self.mesh.learned_enhancement(model))
        self.assertLess(abs(found - exact), 1.0e-3 * abs(exact))

    def test_first_order_changes(self) -> None:
        g = torch.randn(self.mesh.size, 2, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        slopes = self.mesh.potentials(g, *self.fields)
        self.assertEqual(slopes.shape, (4, 300, 2))
        changes = [1.0e-6 * f[:, None] for f in self.fields]
        for k in range(4):
            only = [c if j == k else torch.zeros_like(c) for j, c in enumerate(changes)]
            up, down = (g.T @ self.mesh.deposit(self.weights, *(
                f + sign * c[:, 0] for f, c in zip(self.fields, only))) for sign in (1.0, -1.0))
            deposited = (g.T @ self.mesh.deposit_change(self.weights, *self.fields, only)).squeeze(-1)
            torch.testing.assert_close(deposited, 0.5 * (up - down), rtol=1.0e-4, atol=1.0e-10)
            torch.testing.assert_close(deposited, (slopes[k] * only[k]).sum(dim=0), rtol=1.0e-9, atol=1.0e-14)

    def test_settings_and_refusals(self) -> None:
        self.assertEqual(DescriptorMesh(**self.mesh.settings()).shape, TEST_SHAPE)
        with self.assertRaises(ValueError):
            self.mesh.deposit(self.weights, *self.fields[:3])
        with self.assertRaises(ValueError):
            DescriptorMesh().deposit(self.weights, *self.fields)


@unittest.skipUnless(HAS_PYSCF, "needs PySCF")
class InABasis(unittest.TestCase):
    def test_averaged_functions(self) -> None:
        """Against a numerical average, up to g functions."""

        import numpy as np
        from pyscf import dft, gto

        mol = gto.M(atom="C 0 0 0; H 0 0.3 1.9", unit="Bohr", basis="def2-qzvp", spin=1, verbose=0)
        points = np.array([[0.3, -0.2, 0.5], [1.0, 0.4, -0.7], [0.0, 0.1, 2.1]])
        p = np.array([0.7, 1.9, 4.0])
        node, weight = np.polynomial.hermite.hermgauss(24)
        found, slope = AveragedBasis(mol)(torch.tensor(points), torch.tensor(p))
        smooth = [k for k, row in enumerate(mol._bas)
                  if mol._env[row[5] : row[5] + row[2]].max() < 2.0]
        offsets = mol.ao_loc_nr()
        columns = np.concatenate([np.arange(offsets[k], offsets[k + 1]) for k in smooth])
        self.assertGreater(len(columns), 50)
        for k in range(3):
            x = node / math.sqrt(p[k])
            cube = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
            w = np.einsum("i,j,k->ijk", weight, weight, weight).reshape(-1) / PI**1.5
            expected = w @ dft.numint.eval_ao(mol, points[k] + cube)
            np.testing.assert_allclose(found[k].numpy()[columns], expected[columns], atol=1.0e-5)
        none = AveragedBasis(mol)(torch.zeros(0, 3, dtype=torch.float64), torch.zeros(0, dtype=torch.float64))
        self.assertEqual(none[0].shape, (0, mol.nao))
        h = 1.0e-5
        up, down = (AveragedBasis(mol)(torch.tensor(points), torch.tensor(p * math.exp(s * h)))[0] for s in (1, -1))
        torch.testing.assert_close(slope, (up - down) / (2.0 * h), rtol=1.0e-6, atol=1.0e-9)

    def test_matrix_is_the_derivative_of_the_energy(self) -> None:
        import numpy as np
        from pyscf import dft, gto, lib

        numint = averaged_numint(functional(5, 1.0))
        generator = np.random.default_rng(0)
        for atom, spin in (("O 0 0 0; H 0 1.43 -1.1; H 0 -1.43 -1.1", 0), ("N 0 0 0; H 0 0.2 1.9", 2)):
            mol = gto.M(atom=atom, unit="Bohr", basis=SMALL, spin=spin, verbose=0)
            mf = (dft.UKS if spin else dft.RKS)(mol, xc="r2scan").run()
            evaluate = numint.nr_uks if spin else numint.nr_rks
            dm = mf.make_rdm1()
            electrons, energy, matrix = evaluate(mol, mf.grids, "", dm)
            self.assertAlmostEqual(float(np.sum(electrons)), mol.nelectron, places=3)
            # rotate the orbitals: density matrices stay positive
            size = 1.0e-3
            turn = generator.normal(size=(mol.nao, mol.nao))
            c, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
            moved = []
            for sign in (1.0, -1.0):
                new = c @ (np.eye(mol.nao) + sign * size * turn)
                density = np.einsum("...pi,...i,...qi->...pq", new, occ, new)
                moved.append((evaluate(mol, mf.grids, "", lib.tag_array(density, mo_coeff=new, mo_occ=occ))[1], density))
            change = float(np.sum(matrix * (moved[0][1] - moved[1][1])))
            self.assertAlmostEqual((moved[0][0] - moved[1][0]) / change, 1.0, delta=2.0e-4)
            # a bare array gives the same as PySCF's tagged one
            self.assertAlmostEqual(evaluate(mol, mf.grids, "", np.array(dm))[1], energy, places=9)
            if not spin:
                pair = numint.nr_uks(mol, mf.grids, "", np.stack((0.5 * np.array(dm),) * 2))
                self.assertAlmostEqual(pair[1], energy, places=9)
                np.testing.assert_allclose(pair[2][0], matrix, atol=1.0e-8)
        with self.assertRaises(ValueError):
            occupied_orbitals(np.diag([1.0, -0.5]))

    def test_width(self) -> None:
        self.assertAlmostEqual(width_exponent(0.02), 0.5 * (6.0 * PI**2 * 0.02) ** (2.0 / 3.0))

    def check(self, energy: list[float], pull: torch.Tensor) -> None:
        actual = HARTREE_TO_KCAL_PER_MOL * (energy[1] - energy[0])
        self.assertLess(actual, -0.05)
        self.assertAlmostEqual(-HARTREE_TO_KCAL_PER_MOL * float(pull @ pull) / actual, 1.0, delta=0.12)

    def test_response_of_a_molecule(self) -> None:
        symbols, geometry = WATER
        fine = DescriptorMesh(TEST_SHAPE)
        start = closed_shell_record(symbols, geometry, fine, basis=SMALL, start_basis=SMALL)
        table = closed_shell_response(symbols, geometry, start["orbitals"], basis=SMALL, averaged=True)
        dataset_mesh = DescriptorMesh(AVERAGED_RESPONSE_SHAPE)
        for seed in (1, 2):
            model = functional(seed, 0.3)
            own = closed_shell_record(symbols, geometry, fine, basis=SMALL, start_basis=SMALL, model=model)
            self.assertTrue(own["converged"])
            with torch.no_grad():
                g = fine.learned_enhancement(model)
                energy = [r["base_energy"] + float(g[r["nodes"].long()] @ r["node_weights"].double())
                          for r in (start, own)]
                pull = unpack(table).double() @ dataset_mesh.learned_enhancement(model)[table["nodes"].long()]
            self.check(energy, pull)

    def test_energy_without_the_mesh(self) -> None:
        """Agrees with a mesh that resolves the functional, for both kinds of functional."""

        from pyscf import gto

        symbols, geometry = WATER
        mol = gto.M(atom=list(zip(symbols, geometry)), unit="Bohr", basis=SMALL, verbose=0)
        torch.manual_seed(3)
        plain = BoundedMetaGGA().double()
        with torch.no_grad():
            plain.exchange_network[-1].weight.normal_(0.0, 0.1)
        for model, shape in ((plain, (40, 48, 48)), (functional(3, 0.3), (32, 40, 40, 24))):
            mesh = DescriptorMesh(shape)
            own = closed_shell_record(symbols, geometry, mesh, basis=SMALL, start_basis=SMALL, model=model)
            with torch.no_grad():
                tabulated = float(mesh.learned_enhancement(model)[own["nodes"].long()] @ own["node_weights"].double())
            self.assertGreater(abs(tabulated), 1.0e-3)
            self.assertLess(abs(own["learned_energy"] - tabulated), 1.0e-4)
            self.assertAlmostEqual(learned_energy(mol, own["orbitals"].double().numpy(), model),
                                   own["learned_energy"], places=6)

    def test_response_of_atoms(self) -> None:
        for symbol in ("Be", "O"):
            start = atom_record(symbol, basis=SMALL, response=True, averaged=True)
            for seed in (3, 4):
                model = functional(seed, 0.3)
                own = atom_record(symbol, basis=SMALL, model=model)
                energy = [r["base_energy"] + float(learned(model, r["inputs"]) @ r["inputs"]["quadrature_weights"])
                          for r in (start, own)]
                pull = unpack(start["response"]).double() @ learned_potential(model, start["inputs"]).flatten()
                self.check(energy, pull)


if __name__ == "__main__":
    unittest.main()
