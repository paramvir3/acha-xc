r"""Stage 3: fine-tuning on the model's own self-consistent densities."""

import unittest

import torch

from attn_dft import ACHARadialHoleFunctional


def _model() -> ACHARadialHoleFunctional:
    torch.manual_seed(0)
    return ACHARadialHoleFunctional(
        hidden_dim=32, num_layers=1, nonlocal_mode="local", use_dispersion=False
    ).double()


def _has_pyscf() -> bool:
    try:
        import pyscf  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_has_pyscf(), "PySCF is required")
class SelfConsistentTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import gto

        from attn_dft.scf_training import self_consistent_record

        cls.model = _model()
        cls.records = {}
        for name, atom, spin in (("H2", "H 0 0 0; H 0 0 1.4", 0), ("H", "H 0 0 0", 1)):
            mol = gto.M(atom=atom, unit="Bohr", basis="sto-3g", spin=spin, verbose=0)
            cls.records[name] = self_consistent_record(
                mol, cls.model, grid_level=1, conv_tol=1.0e-8, max_cycle=60
            )

    def test_the_scf_converges_with_our_functional(self):
        for name, record in self.records.items():
            self.assertTrue(record.converged, name)
            self.assertGreater(record.rho_up.numel(), 0)
            self.assertTrue(torch.all(torch.isfinite(record.rho_up)))

    def test_the_converged_density_carries_no_graph(self):
        r"""This is what licenses dropping the implicit term.

        The derivative of the converged energy splits as

            dE/dtheta = (dE/dtheta)|_rho + int (dE/drho)(drho/dtheta),

        and the second term vanishes at self-consistency because the Kohn-Sham
        solution makes the energy stationary against exactly those density
        variations.  Detaching rho is how that is enforced in code; if the
        density still carried a graph, backpropagation would silently add a
        term that the argument says should not be there.
        """

        for record in self.records.values():
            for tensor in (
                record.rho_up,
                record.rho_down,
                record.grad_rho_up,
                record.tau_up,
                record.base_energy,
            ):
                self.assertFalse(tensor.requires_grad)

    def test_the_energy_is_differentiable_in_the_parameters(self):
        from attn_dft.scf_training import self_consistent_total_energy

        energy = self_consistent_total_energy(self.model, self.records["H2"])
        self.assertTrue(energy.requires_grad)
        self.model.zero_grad()
        energy.backward()
        norm = sum(
            float(p.grad.pow(2).sum()) for p in self.model.parameters() if p.grad is not None
        ) ** 0.5
        self.assertGreater(norm, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(norm)))

    def test_reaction_loss_is_differentiable(self):
        from attn_dft.scf_training import self_consistent_reaction_loss

        reactions = [
            {"stoich": {"H2": -1.0, "H": 2.0}, "reference_energy": torch.tensor(0.174)}
        ]
        self.model.zero_grad()
        loss = self_consistent_reaction_loss(self.model, self.records, reactions)
        self.assertTrue(loss.requires_grad)
        loss.backward()
        norm = sum(
            float(p.grad.pow(2).sum()) for p in self.model.parameters() if p.grad is not None
        ) ** 0.5
        self.assertGreater(norm, 0.0)

    def test_unconverged_species_are_excluded(self):
        """The stationarity argument holds only at convergence."""

        import dataclasses

        from attn_dft.scf_training import self_consistent_reaction_loss

        broken = dict(self.records)
        broken["H"] = dataclasses.replace(self.records["H"], converged=False)
        reactions = [
            {"stoich": {"H2": -1.0, "H": 2.0}, "reference_energy": torch.tensor(0.174)}
        ]
        with self.assertRaises(ValueError):
            self_consistent_reaction_loss(self.model, broken, reactions)
        # ...unless the caller deliberately opts out
        loss = self_consistent_reaction_loss(
            self.model, broken, reactions, require_converged=False
        )
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
