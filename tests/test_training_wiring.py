r"""The training path must actually reach the model.

A peer review of this project found every exact condition satisfied and every
equation correctly implemented -- while the entire adiabatic-connection
architecture was unreachable from ``scripts/train_acha.py``, and ``v_hartree``
appeared in no script at all.  The test suite was green throughout, because
every test called the model directly.

These tests exercise the seam instead.
"""

import unittest

import torch

from attn_dft import ACHARadialHoleFunctional, SemilocalACFunctional
from attn_dft.checkpoints import build_model
from attn_dft.hartree import hydrogenic_hartree_potential
from attn_dft.stages import hydrogenic_one_electron_density
from attn_dft.training import molecule_total_energy


def _record(atomic_number: float = 1.0, occupation: float = 1.0) -> dict:
    case = hydrogenic_one_electron_density(atomic_number, n_radial=48)
    radius = torch.linalg.norm(case["grid_positions"], dim=-1)
    record = dict(case)
    for key in ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down"):
        record[key] = occupation * record[key]
    record["base_energy"] = torch.tensor(0.0, dtype=torch.float64)
    record["atomic_numbers"] = torch.tensor([int(atomic_number)], dtype=torch.long)
    record["atom_positions"] = torch.zeros(1, 3, dtype=torch.float64)
    record["v_hartree"] = occupation * hydrogenic_hartree_potential(radius, atomic_number)
    return record


class TrainingWiringTests(unittest.TestCase):
    def test_ac_result_exposes_the_energy_under_the_expected_name(self):
        """``molecule_total_energy`` reads ``total_xc_energy``.

        The AC functionals return ``ACInterpolationResult``, whose energy field
        is ``xc_energy``; without the alias the training loop raises
        ``AttributeError`` on the first molecule.
        """

        model = SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
        ).double()
        case = hydrogenic_one_electron_density(1.0, n_radial=24)
        with torch.no_grad():
            result = model(**case)
        self.assertTrue(hasattr(result, "total_xc_energy"))
        self.assertEqual(float(result.total_xc_energy), float(result.xc_energy))

    def test_the_hartree_potential_reaches_the_model_through_the_loop(self):
        """Supplying ``v_hartree`` in the record must change the energy.

        If the key is silently dropped anywhere between the dataset and the
        forward call, this is the test that fails.  The occupation is
        fractional because the semilocal path is now exact for the integer
        hydrogen atom too; only at f < 1 do the two differ (f^2 vs f^{4/3}).
        """

        occupation = 0.5
        exact = -(occupation**2) * 0.3125
        model = SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local",
            use_dispersion=False, use_hartree_endpoint=True,
        ).double()
        record = _record(occupation=occupation)
        stripped = dict(record)
        stripped["v_hartree"] = None
        with torch.no_grad():
            supplied = float(molecule_total_energy(model, record))
            omitted = float(molecule_total_energy(model, stripped))
        self.assertGreater(abs(supplied - omitted), 1.0e-3)
        # and it moves the answer towards the exact one, not away from it
        self.assertLess(abs(supplied - exact), abs(omitted - exact))
        self.assertLess(abs(supplied - exact), 1.0e-5)

    def test_a_model_that_cannot_use_the_potential_still_accepts_the_record(self):
        """Datasets carrying ``v_hartree`` must stay backward compatible."""

        model = ACHARadialHoleFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
        ).double()
        self.assertFalse(getattr(model, "accepts_hartree_potential", False))
        with torch.no_grad():
            energy = float(molecule_total_energy(model, _record()))
        self.assertTrue(torch.isfinite(torch.tensor(energy)))

    def test_every_architecture_the_trainer_offers_can_be_built_and_run(self):
        """Guards the ``--architecture`` / ``--nonlocal-mode`` matrix."""

        record = _record()
        with torch.no_grad():
            energy = float(molecule_total_energy(build_model({"architecture": "bounded-mgga"}).double(),
                                                 record))
        self.assertTrue(torch.isfinite(torch.tensor(energy)))
        for architecture in ("hole", "semilocal-ac"):
            for mode in ("local", "attf", "density"):
                if architecture == "hole" and mode == "density":
                    continue  # the hole model has no density-anchored variant
                if architecture == "hole":
                    model = ACHARadialHoleFunctional(
                        hidden_dim=16, num_layers=1, nonlocal_mode=mode, use_dispersion=False
                    ).double()
                else:
                    model = SemilocalACFunctional(
                        hidden_dim=16, num_layers=1, nonlocal_mode=mode,
                        use_dispersion=False,
                    ).double()
                with torch.no_grad():
                    energy = float(molecule_total_energy(model, record))
                self.assertTrue(
                    torch.isfinite(torch.tensor(energy)), f"{architecture}/{mode}"
                )


if __name__ == "__main__":
    unittest.main()
