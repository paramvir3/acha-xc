r"""The production functional must run through every seam the code offers.

A review found that :class:`SemilocalACFunctional` -- the functional the README
calls production -- could not be trained on any dataset made by the project's
own builder, and could not be run self-consistently at all.  Both seams passed
``hf_exchange_energy``, which the builder stores in every record and which this
model does not take, so each raised ``TypeError``.  Every SCF and ``v_xc`` test
used the hole model instead, and the training-wiring test built its own records
without the field, so the suite was green throughout.

These tests use the production model, its production configuration (density
anchors, the coupling-constant transformer, dispersion on), and records in the
exact format the dataset builder writes.
"""

import unittest

import torch

from attn_dft import SemilocalACFunctional, grid_functional_derivatives
from attn_dft.stages import hydrogenic_one_electron_density
from attn_dft.training import molecule_total_energy


def _has_pyscf() -> bool:
    try:
        import pyscf  # noqa: F401
    except Exception:
        return False
    return True


def _production_model(seed: int = 0, nonlocal_mode: str = "density") -> SemilocalACFunctional:
    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode=nonlocal_mode,
        lambda_nodes=4, use_dispersion=True,
    ).double()
    # Move every parameter off its initial value: several heads and gains are
    # zero-initialised, and a derivative test at exactly zero proves little.
    generator = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.2 * torch.randn(parameter.shape, generator=generator,
                                             dtype=parameter.dtype))
    return model


def _builder_record() -> dict:
    """A record with every field scripts/build_pyscf_frozen_density_dataset.py writes.

    The density is a two-electron singlet (a hydrogenic 1s orbital doubly
    occupied), not a one-electron one.  A one-electron density switches every
    learned term off by construction, so the parameter gradients this test
    checks are exactly zero there; an earlier version used hydrogen and passed
    only on rounding noise of order 1e-25.
    """

    record = dict(hydrogenic_one_electron_density(1.0, n_radial=48))
    record["rho_down"] = record["rho_up"].clone()
    record["grad_rho_down"] = record["grad_rho_up"].clone()
    record["tau_down"] = record["tau_up"].clone()
    record["base_energy"] = torch.tensor(0.0, dtype=torch.float64)
    record["hartree_energy"] = torch.tensor(1.25, dtype=torch.float64)     # (2 x 1s)^2 x 5/16
    record["hf_exchange_energy"] = torch.tensor(-0.625, dtype=torch.float64)
    record["v_hartree"] = None
    record["atom_positions"] = torch.zeros(1, 3, dtype=torch.float64)
    record["atomic_numbers"] = torch.tensor([1], dtype=torch.long)
    record["charge"] = 0
    record["multiplicity"] = 1
    record["basis"] = "sto-3g"
    return record


class FrozenDensitySeamTests(unittest.TestCase):
    def test_a_builder_record_reaches_every_nonlocal_mode(self):
        record = _builder_record()
        for mode in ("local", "attf", "density"):
            model = _production_model(nonlocal_mode=mode)
            energy = molecule_total_energy(model, record)
            self.assertTrue(torch.isfinite(energy), mode)
            energy.backward()
            self.assertTrue(
                any(p.grad is not None and float(p.grad.abs().sum()) > 0.0
                    for p in model.parameters()),
                mode,
            )


class FunctionalDerivativeTests(unittest.TestCase):
    def _inputs(self):
        generator = torch.Generator().manual_seed(7)
        n_grid = 24
        positions = torch.randn(n_grid, 3, generator=generator, dtype=torch.float64)
        rho_up = 0.6 * torch.exp(-positions.pow(2).sum(-1)) + 0.05
        rho_down = 0.4 * torch.exp(-positions.pow(2).sum(-1)) + 0.05
        grad_up = -2.0 * positions * (rho_up - 0.05).unsqueeze(-1)
        grad_down = -2.0 * positions * (rho_down - 0.05).unsqueeze(-1)
        uniform = 0.3 * (6.0 * torch.pi**2) ** (2.0 / 3.0)
        tau_up = 1.3 * uniform * rho_up.pow(5.0 / 3.0) + grad_up.pow(2).sum(-1) / (8 * rho_up)
        tau_down = 1.3 * uniform * rho_down.pow(5.0 / 3.0) + grad_down.pow(2).sum(-1) / (8 * rho_down)
        return {
            "rho_up": rho_up, "rho_down": rho_down,
            "grad_rho_up": grad_up, "grad_rho_down": grad_down,
            "tau_up": tau_up, "tau_down": tau_down,
            "grid_positions": positions,
            "quadrature_weights": torch.full((n_grid,), 0.1, dtype=torch.float64),
            "atom_positions": torch.zeros(1, 3, dtype=torch.float64),
            "atomic_numbers": torch.tensor([1], dtype=torch.long),
            # what the SCF adapter used to pass unconditionally
            "hf_exchange_energy": torch.tensor(-0.3, dtype=torch.float64),
        }

    def test_v_xc_matches_central_finite_differences(self):
        model = _production_model()
        inputs = self._inputs()
        derivatives = grid_functional_derivatives(model, **inputs)
        forward = {k: v for k, v in inputs.items() if k != "hf_exchange_energy"}
        step = 1.0e-6
        for field, potential in (
            ("rho_up", derivatives.v_rho_up),
            ("rho_down", derivatives.v_rho_down),
            ("tau_up", derivatives.v_tau_up),
        ):
            for index in (0, 5, 17):
                plus, minus = dict(forward), dict(forward)
                plus[field] = forward[field].clone()
                minus[field] = forward[field].clone()
                plus[field][index] += step
                minus[field][index] -= step
                with torch.no_grad():
                    difference = (
                        model(**plus).total_xc_energy - model(**minus).total_xc_energy
                    ) / (2.0 * step)
                analytic = forward["quadrature_weights"][index] * potential[index]
                self.assertLess(
                    float((difference - analytic).abs()),
                    1.0e-6 * max(1.0, float(analytic.abs())),
                    f"{field}[{index}]",
                )


@unittest.skipUnless(_has_pyscf(), "PySCF is required")
class SelfConsistentSeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import gto

        from attn_dft.scf_training import self_consistent_record

        cls.model = _production_model(seed=3)
        cls.molecules = {
            "H2": gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="sto-3g",
                        spin=0, verbose=0),
            "H": gto.M(atom="H 0 0 0", unit="Bohr", basis="sto-3g", spin=1, verbose=0),
        }
        cls.records = {
            name: self_consistent_record(mol, cls.model, grid_level=1,
                                         conv_tol=1.0e-9, max_cycle=80)
            for name, mol in cls.molecules.items()
        }

    def test_the_scf_converges_with_the_production_functional(self):
        for name, record in self.records.items():
            self.assertTrue(record.converged, name)

    def test_the_record_reproduces_the_scf_energy(self):
        """``base_energy + E_xc[rho]`` must equal PySCF's own total energy.

        This is the identity Stage 3 relies on: the loss differentiates the
        right-hand side, and is only training the SCF's energy if the two agree.
        """

        from attn_dft import make_acha_uks
        from attn_dft.scf_training import self_consistent_total_energy

        for name, mol in self.molecules.items():
            mf = make_acha_uks(mol, self.model, grid_level=1, conv_tol=1.0e-9, max_cycle=80)
            total = mf.kernel()
            with torch.no_grad():
                rebuilt = float(self_consistent_total_energy(self.model, self.records[name]))
            self.assertLess(abs(rebuilt - total), 1.0e-7, name)

    def test_stage_three_loss_is_differentiable_in_the_parameters(self):
        from attn_dft.scf_training import self_consistent_reaction_loss

        reactions = [{"stoich": {"H2": -1.0, "H": 2.0}, "reference_energy": torch.tensor(0.174)}]
        self.model.zero_grad()
        loss = self_consistent_reaction_loss(self.model, self.records, reactions)
        loss.backward()
        norm = sum(float(p.grad.pow(2).sum()) for p in self.model.parameters()
                   if p.grad is not None) ** 0.5
        self.assertGreater(norm, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(norm)))


if __name__ == "__main__":
    unittest.main()
