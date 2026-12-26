"""Stage 2 data: molecules as r2SCAN energy plus table, atoms on their symmetry axis."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL
from attn_dft.descriptor_mesh import DescriptorMesh
from attn_dft.reaction_tables import (
    ATOM_SPIN,
    FUNCTIONAL,
    GRID_FIELDS,
    _axis_frame,
    _axis_to_z,
    _converge,
    _mean_field,
    assemble_dataset,
    atom_record,
    axial_atom_inputs,
    closed_shell_record,
    dispersion_energy,
    load_dataset,
)
from attn_dft.stages import ATOMIC_REFERENCES, NEUTRAL_ATOMS, hf_atom_cases

try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except ImportError:  # pragma: no cover
    HAVE_PYSCF = False

WATER = (("O", "H", "H"), ((0.0, 0.0, 0.2217), (0.0, 1.4309, -0.8867), (0.0, -1.4309, -0.8867)))


def random_model(seed: int, size: float = 0.3) -> BoundedMetaGGA:
    torch.manual_seed(seed)
    model = BoundedMetaGGA().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(size * torch.randn_like(parameter))
    return model


def learned_energy(model: BoundedMetaGGA, inputs: dict[str, torch.Tensor]) -> float:
    with torch.no_grad():
        out = model(**{key: inputs[key] for key in GRID_FIELDS})
    change = (out.xc_energy_density - out.anchor_exchange_energy_density
              - out.anchor_correlation_energy_density)
    return float(torch.sum(change * inputs["quadrature_weights"]))


class GroundStates(unittest.TestCase):
    def test_spins_agree_with_the_atomic_references(self) -> None:
        for symbol in NEUTRAL_ATOMS:
            self.assertEqual(ATOM_SPIN[symbol], ATOMIC_REFERENCES[symbol][0], msg=symbol)


@unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
class ClosedShellRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mesh = DescriptorMesh()
        cls.record = closed_shell_record(*WATER, cls.mesh, basis="def2-tzvp", start_basis="def2-svp")
        from pyscf import dft, gto

        cls.mol = gto.M(atom=list(zip(*WATER)), unit="Bohr", basis="def2-tzvp", verbose=0)
        cls.tight = dft.RKS(cls.mol, xc=FUNCTIONAL).density_fit(auxbasis="def2-universal-jfit")
        cls.tight.grids.level = 3
        cls.tight.conv_tol = 1.0e-10
        cls.tight.kernel()

    def test_energy_matches_a_tight_calculation(self) -> None:
        self.assertTrue(self.record["converged"])
        error = (self.record["base_energy"] - self.tight.e_tot) * HARTREE_TO_KCAL_PER_MOL
        self.assertLess(abs(error), 0.01)
        self.assertLess(abs(self.record["electron_error"]), 1.0e-4)

    def test_table_gives_the_learned_energy(self) -> None:
        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

        inputs = pyscf_mgga_grid_inputs(self.mol, self.tight.grids, self.tight.make_rdm1())
        nodes, weights = self.record["nodes"].long(), self.record["node_weights"].double()
        for seed in range(2):
            model = random_model(seed)
            with torch.no_grad():
                table = float(weights @ self.mesh.learned_enhancement(model)[nodes])
            self.assertLess(abs(table / learned_energy(model, inputs) - 1.0), 1.0e-3)

    def test_orbitals_rebuild_the_density(self) -> None:
        orbitals = self.record["orbitals"].double().numpy()
        overlap = orbitals.T @ self.mol.intor("int1e_ovlp") @ orbitals
        self.assertLess(abs(overlap - torch.eye(5).numpy()).max(), 1.0e-5)

    def test_a_nearly_closed_gap_does_not_end_in_an_excited_state(self) -> None:
        """F2 at 3 angstrom, 63 kcal/mol above two atoms.

        DIIS fails there.  A second-order solver started from what DIIS leaves behind
        stops 292 kcal/mol higher, and calls that converged.
        """

        stretched = (("F", "F"), ((0.0, 0.0, 0.0), (0.0, 0.0, 5.669)))
        record = closed_shell_record(*stretched, self.mesh, basis="def2-svp", start_basis=None)
        atom = atom_record("F", basis="def2-svp")
        above = (record["base_energy"] - 2.0 * atom["base_energy"]) * HARTREE_TO_KCAL_PER_MOL
        self.assertTrue(record["converged"])
        self.assertGreater(above, 0.0)
        self.assertLess(above, 100.0)

    def test_integrals_over_the_memory_limit(self) -> None:
        """Recomputed instead of stored: the same energy."""

        record = closed_shell_record(*WATER, self.mesh, basis="def2-svp", start_basis=None)
        direct = closed_shell_record(*WATER, self.mesh, basis="def2-svp", start_basis=None,
                                     max_memory=0.1)
        self.assertAlmostEqual(record["base_energy"], direct["base_energy"], places=7)


@unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
class OwnDensities(unittest.TestCase):
    """Tables on the self-consistent densities of a model."""

    def test_same_energies_as_the_uks_interface(self) -> None:
        """Without density fitting, so that both calculations are the same."""

        from pyscf import gto

        from attn_dft import make_acha_uks

        model = random_model(4, 0.1)
        for symbols, geometry, spin in ((*WATER, 0), (("N",), ((0.0, 0.0, 0.0),), 3)):
            mol = gto.M(atom=list(zip(symbols, geometry)), unit="Bohr", basis="6-31g", spin=spin, verbose=0)
            own = _converge(_mean_field(mol, 1, 1.0e-10, None, model))
            other = make_acha_uks(mol, model, grid_level=1, conv_tol=1.0e-10)
            other.kernel()
            self.assertTrue(own.converged and other.converged)
            self.assertAlmostEqual(own.e_tot, other.e_tot, places=8)

    def test_a_solution_lost_without_the_level_shift_is_kept(self) -> None:
        from pyscf import gto

        mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g", verbose=0)
        model = BoundedMetaGGA().double()
        expected = _converge(_mean_field(mol, 1, 1.0e-9, None, model))
        mf = _mean_field(mol, 1, 1.0e-9, None, model)
        kernel, shifts = mf.kernel, []

        def only_with_a_shift(dm0=None):
            shifts.append(mf.level_shift)
            if mf.level_shift:
                return kernel(dm0=dm0)
            mf.converged = False  # and useless orbitals
            mf.mo_coeff, mf.mo_occ = expected.mo_coeff[:, ::-1], expected.mo_occ
            return None

        mf.kernel = only_with_a_shift
        own = _converge(mf)
        self.assertEqual(shifts, [0.0, 0.3, 0.0])
        self.assertTrue(own.converged)
        self.assertAlmostEqual(own.e_tot, expected.e_tot, delta=1.0e-7)
        self.assertLess(abs(own.mo_energy - expected.mo_energy).max(), 1.0e-3)

    def test_r2scan_from_pytorch_and_from_libxc(self) -> None:
        settings = dict(basis="def2-svp", start_basis=None, scf_grid_level=1)
        mesh = DescriptorMesh()
        libxc = closed_shell_record(*WATER, mesh, **settings)
        own = closed_shell_record(*WATER, mesh, **settings, model=BoundedMetaGGA().double(),
                                  orbitals=libxc["orbitals"])
        self.assertTrue(own["converged"])
        self.assertAlmostEqual(own["base_energy"], libxc["base_energy"], places=7)

    def test_grid_of_the_cycles(self) -> None:
        """A coarse grid costs a rough potential energy; the default for models must not."""

        model, mesh = random_model(4), DescriptorMesh()
        energies = []
        for level in (1, None, 4):
            table = closed_shell_record(*WATER, mesh, basis="def2-svp", start_basis=None,
                                        scf_grid_level=level, model=model)
            with torch.no_grad():
                learned = mesh.learned_enhancement(model)[table["nodes"].long()]
            energies.append(table["base_energy"] + float(learned @ table["node_weights"].double()))
        coarse, default, fine = (energy * HARTREE_TO_KCAL_PER_MOL for energy in energies)
        self.assertGreater(coarse - fine, 5.0e-3)
        self.assertLess(abs(default - fine), 5.0e-4)

    def test_relaxation_is_symmetric_to_second_order(self) -> None:
        """What the model gains by its own density, r2SCAN loses."""

        model, mesh = random_model(4, 0.1), DescriptorMesh()
        for make in (lambda **own: closed_shell_record(*WATER, mesh, basis="def2-svp", start_basis=None, **own),
                     lambda **own: atom_record("N", basis="def2-svp", energy_grid_level=3, **own)):
            tables = [make(), make(model=model)]
            energies = []
            for table in tables:
                with torch.no_grad():
                    if "nodes" in table:
                        learned = float(mesh.learned_enhancement(model)[table["nodes"].long()]
                                        @ table["node_weights"].double())
                    else:
                        learned = learned_energy(model, table["inputs"])
                energies.append(table["base_energy"] + learned)
            gain = (energies[0] - energies[1]) * HARTREE_TO_KCAL_PER_MOL
            loss = (tables[1]["base_energy"] - tables[0]["base_energy"]) * HARTREE_TO_KCAL_PER_MOL
            self.assertGreater(gain, 0.01)
            self.assertLess(abs(gain - loss), 0.2 * gain)


@unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
class AxialAtoms(unittest.TestCase):
    def test_matches_the_three_dimensional_grid(self) -> None:
        """Boron, carbon and oxygen have an axis; nitrogen is spherical; neon is closed."""

        from pyscf import dft, gto

        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

        model = random_model(5)
        for symbol in ("B", "C", "N", "O", "Ne"):
            mol = gto.M(atom=symbol, basis="def2-svp", spin=ATOM_SPIN[symbol], verbose=0)
            mf = dft.UKS(mol, xc=FUNCTIONAL)
            mf.grids.level = 5
            mf.kernel()
            axial = axial_atom_inputs(mol, mf.make_rdm1())
            self.assertLess(axial["rho_up"].numel(), 1100)
            electrons = [float(axial["quadrature_weights"] @ axial[k]) for k in ("rho_up", "rho_down")]
            self.assertAlmostEqual(electrons[0], mol.nelec[0], delta=1.0e-4)
            self.assertAlmostEqual(electrons[1], mol.nelec[1], delta=1.0e-4)
            grid = pyscf_mgga_grid_inputs(mol, mf.grids, mf.make_rdm1())
            self.assertAlmostEqual(learned_energy(model, axial) / learned_energy(model, grid), 1.0,
                                   delta=5.0e-4, msg=symbol)

    def test_density_without_an_axis_is_refused(self) -> None:
        import numpy as np
        from pyscf import gto

        mol = gto.M(atom="O", basis="def2-svp", spin=2, verbose=0)
        density = np.zeros((2, mol.nao, mol.nao))
        p = [k for k, label in enumerate(mol.ao_labels()) if "2p" in label]
        for k, occupation in zip(p, (1.0, 0.6, 0.1)):  # three different p occupations
            density[0, k, k] = occupation
        with self.assertRaisesRegex(ValueError, "axis of symmetry"):
            axial_atom_inputs(mol, density)

    def test_a_ripple_around_the_axis_averages_out(self) -> None:
        """A cubic grid leaves cos(4 phi) in the density: one half-plane is not enough."""

        import numpy as np
        from pyscf import dft, gto

        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

        mol = gto.M(atom="C", basis="def2-svp", spin=2, verbose=0)
        mf = dft.UKS(mol, xc=FUNCTIONAL)
        mf.grids.level = 5
        mf.kernel()
        density = _axis_to_z(mol, mf.make_rdm1())
        axis, across, other = _axis_frame(mol, density)
        self.assertAlmostEqual(abs(float(axis[2])), 1.0, places=9)
        self.assertAlmostEqual(float(mf.energy_tot(density)), mf.e_tot, delta=2.0e-5)
        turn = mol.ao_rotation_matrix(np.array(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))))
        self.assertLess(np.abs(turn @ density @ turn.T - density).max(), 1.0e-12)

        labels = mol.ao_labels()
        d = [next(k for k, label in enumerate(labels) if name in label) for name in ("3dx2-y2", "3dxy")]
        rippled = density.copy()
        rippled[0, d[0], d[0]] += 5.0e-4
        rippled[0, d[1], d[1]] -= 5.0e-4
        model = random_model(5)
        smooth, ripple = (learned_energy(model, axial_atom_inputs(mol, dm)) for dm in (density, rippled))
        grid = [learned_energy(model, pyscf_mgga_grid_inputs(mol, mf.grids, dm)) for dm in (density, rippled)]
        # one half-plane alone would change by 5e-5
        self.assertAlmostEqual(ripple - smooth, grid[1] - grid[0], delta=1.0e-6)

    def test_atom_record(self) -> None:
        record = atom_record("C", basis="def2-svp", energy_grid_level=3)
        self.assertTrue(record["converged"])
        self.assertAlmostEqual(record["base_energy"], -37.80, delta=0.05)
        self.assertEqual(set(record["inputs"]), set(GRID_FIELDS))

    def test_stage_1_atoms(self) -> None:
        """The thousand-point option of the Stage 1 cases keeps targets and energies."""

        model = random_model(6)
        settings = dict(symbols=("Be", "O"), basis="cc-pvdz", grid_level=4)
        for full, axial in zip(hf_atom_cases(**settings), hf_atom_cases(**settings, axial=True), strict=True):
            self.assertAlmostEqual(float(full.target_xc_energy), float(axial.target_xc_energy), places=9)
            self.assertLess(axial.inputs["rho_up"].numel(), 1100)
            self.assertAlmostEqual(
                learned_energy(model, axial.inputs) / learned_energy(model, full.inputs), 1.0, delta=1.0e-3
            )


@unittest.skipUnless(HAVE_PYSCF and importlib.util.find_spec("dftd3"), "dftd3 is not installed")
class Dispersion(unittest.TestCase):
    def test_two_argon_atoms(self) -> None:
        """-C6/R^6 far apart, with D3's C6 = 64.65 Eh a0^6; nothing for a single atom."""

        self.assertEqual(dispersion_energy(("Ar",), ((0.0, 0.0, 0.0),)), 0.0)
        distance = 60.0
        energy = dispersion_energy(("Ar", "Ar"), ((0.0, 0.0, 0.0), (0.0, 0.0, distance)))
        self.assertAlmostEqual(-energy * distance**6 / 64.65, 1.0, delta=0.01)


class DatasetFile(unittest.TestCase):
    def test_round_trip_and_format(self) -> None:
        mesh = DescriptorMesh((6, 6, 6))
        molecule = {
            "composition": {"X": 1}, "base_energy": -1.0, "charge": 0, "orbitals": torch.zeros(2, 2),
            "nodes": torch.tensor([3], dtype=torch.int32), "node_weights": torch.tensor([1.0]),
        }
        atom = {"base_energy": -0.5, "inputs": {}}
        reaction = {"stoich": {"m": -1.0, "a": 1.0}, "reference": 0.5, "set": "test"}
        dataset = assemble_dataset(mesh, {"m": molecule}, {"a": atom}, [reaction], source="test")
        self.assertNotIn("orbitals", dataset["molecules"]["m"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.pt"
            torch.save(dataset, path)
            again = load_dataset(path)
            self.assertEqual(again["reactions"], [reaction])
            self.assertEqual(again["mesh"], mesh.settings())
            self.assertIsNone(again["dispersion"])
            torch.save({"format": "something else"}, path)
            with self.assertRaisesRegex(ValueError, "build_reaction_tables"):
                load_dataset(path)

    def test_a_name_cannot_be_both_molecule_and_atom(self) -> None:
        record = {"composition": {}, "base_energy": 0.0, "charge": 0, "inputs": {},
                  "nodes": torch.zeros(0), "node_weights": torch.zeros(0)}
        with self.assertRaises(ValueError):
            assemble_dataset(DescriptorMesh((5, 5, 5)), {"a": record}, {"a": record}, [])


if __name__ == "__main__":
    unittest.main()
