"""Stage 1 for the r2SCAN-anchored functional: atomic exchange and correlation references."""

from __future__ import annotations

import copy
import dataclasses
import unittest

import torch

from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.stages import (
    ATOMIC_REFERENCES,
    CATIONS,
    NEUTRAL_ATOMS,
    hf_atom_cases,
    hf_singlet_cases,
    make_reference_energy_cases,
    reference_energy_errors,
    reference_energy_loss,
    train_reference_energy_epoch,
)

try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except ImportError:  # pragma: no cover
    HAVE_PYSCF = False

SMALL = dict(basis="cc-pvdz", grid_level=2)


class ReferenceTable(unittest.TestCase):
    def test_correlation_is_exact_minus_uhf(self):
        for symbol, (two_s, exact, uhf, correlation) in ATOMIC_REFERENCES.items():
            # to the table's last printed digit (see ATOMIC_REFERENCES)
            self.assertAlmostEqual(exact - uhf, correlation, delta=1.05e-4, msg=symbol)
            self.assertLess(correlation, 0.0)
        self.assertEqual(set(NEUTRAL_ATOMS) | set(CATIONS), set(ATOMIC_REFERENCES))
        self.assertFalse(set(NEUTRAL_ATOMS) & set(CATIONS))


@unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
class AtomCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        cls.cases = hf_atom_cases(("He", "Li", "Be", "Na+"), **SMALL)

    def test_targets_and_grids(self):
        for case in self.cases:
            meta = case.metadata
            self.assertEqual(case.kind, "atom_hf")
            self.assertAlmostEqual(float(case.target_xc_energy), meta["exchange"] + meta["correlation"])
            electrons = float(torch.sum(case.inputs["quadrature_weights"]
                                        * (case.inputs["rho_up"] + case.inputs["rho_down"])))
            self.assertAlmostEqual(electrons, meta["electrons"], delta=2e-3, msg=meta["system"])
        # Na+ is a closed-shell cation with ten electrons
        self.assertEqual(self.cases[3].metadata["electrons"], 10)
        # Li is a doublet: one more up electron than down
        li = self.cases[1].inputs
        w = li["quadrature_weights"]
        self.assertAlmostEqual(float(torch.sum(w * (li["rho_up"] - li["rho_down"]))), 1.0, delta=2e-3)

    def test_exchange_of_a_closed_shell_singlet_is_minus_half_hartree(self):
        """For He the UHF exchange formula must reduce to the RHF identity E_x = -E_H/2."""

        singlet = hf_singlet_cases(systems=("He",), **SMALL)[0]
        self.assertAlmostEqual(self.cases[0].metadata["exchange"], singlet.metadata["exchange"],
                               delta=1e-8)

    def test_loss_is_separate_per_electron_errors_and_ignores_validation(self):
        model = BoundedMetaGGA().double()
        fit = tuple(self.cases[:3])
        rows = reference_energy_errors(model, fit)
        expected = sum((dx / case.metadata["electrons"]) ** 2 + (dc / case.metadata["electrons"]) ** 2
                       for (_, _, dx, dc), case in zip(rows, fit)) / len(fit)
        self.assertAlmostEqual(float(reference_energy_loss(model, fit)), expected, places=8)
        held = tuple(dataclasses.replace(case, role="validate") for case in self.cases[:1])
        self.assertAlmostEqual(float(reference_energy_loss(model, fit[1:] + held)),
                               float(reference_energy_loss(model, fit[1:])), places=12)

    def test_training_reduces_the_loss(self):
        torch.manual_seed(0)
        model = BoundedMetaGGA().double()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
        cases = self.cases[:3]
        start = float(reference_energy_loss(model, cases))
        for _ in range(15):
            train_reference_energy_epoch(model, optimizer, cases)
        self.assertLess(float(reference_energy_loss(model, cases)), 0.9 * start)


@unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
class Stage1Builder(unittest.TestCase):
    def test_roles(self):
        cases = make_reference_energy_cases(fit_atoms=("He", "Be"), validation_atoms=("B",), **SMALL)
        roles = {}
        for case in cases:
            roles.setdefault((case.kind, case.role), []).append(case.metadata.get("system"))
        self.assertEqual(roles[("atom_hf", "fit")], ["He", "Be"])
        self.assertEqual(roles[("atom_hf", "validate")], ["B"])
        self.assertEqual(sorted(roles[("two_electron_hf", "fit")]), ["H- (HF)", "H2 (HF)"])
        for kind in ("one_electron", "uniform_gas", "fractional_spin"):
            self.assertIn((kind, "verify"), roles)
        self.assertFalse(any(kind == "two_electron" for kind, _ in roles))
        self.assertFalse(any(role == "fit" for (kind, role) in roles if kind == "fractional_spin"))



@unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
class AtomizationDrift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from attn_dft.stages import atomization_anchor_cases

        cls.addClassCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        cls.cases = atomization_anchor_cases(names=("LiH", "HF"), held_out=("HF",),
                                             basis="def2-svp", grid_level=1)

    def test_zero_for_r2scan_and_the_formula_otherwise(self):
        from attn_dft.stages import KCAL_PER_HARTREE, atomization_drift

        untrained = BoundedMetaGGA().double()
        drift = atomization_drift(untrained, self.cases)
        self.assertEqual(set(drift), {"LiH", "HF"})
        self.assertEqual(drift["HF"][0], "validate")
        for _, value in drift.values():
            self.assertLess(abs(float(value)), 1e-9)
        torch.manual_seed(2)
        model = BoundedMetaGGA().double()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.5 * torch.randn_like(p))

        def change(name):
            case = next(c for c in self.cases if c.metadata["system"] == name)
            out = model(**case.inputs)
            anchor = out.anchor_exchange_energy_density + out.anchor_correlation_energy_density
            return float(torch.sum(case.inputs["quadrature_weights"] * (out.xc_energy_density - anchor)))

        expected = KCAL_PER_HARTREE * (change("Li") + change("H") - change("LiH"))
        self.assertAlmostEqual(float(atomization_drift(model, self.cases)["LiH"][1]), expected, places=9)

    def test_penalty_enters_only_when_weighted(self):
        from attn_dft.stages import atomization_drift

        atoms = hf_atom_cases(("He",), **SMALL)
        cases = atoms + self.cases
        torch.manual_seed(3)
        model = BoundedMetaGGA().double()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.5 * torch.randn_like(p))
        base = float(reference_energy_loss(model, cases))
        drift = float(atomization_drift(model, cases)["LiH"][1])
        for weight in (0.0, 0.7):
            trial = copy.deepcopy(model)
            optimizer = torch.optim.SGD(trial.parameters(), lr=0.0)
            loss = train_reference_energy_epoch(trial, optimizer, cases, atomization_weight=weight)
            self.assertAlmostEqual(loss, base + weight * drift**2, places=8)


if __name__ == "__main__":
    unittest.main()
