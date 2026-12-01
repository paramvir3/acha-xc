import unittest

import torch

from attn_dft import ACHARadialHoleFunctional
from attn_dft.stages import (
    SelfConsistentTargets,
    hydrogenic_one_electron_density,
    make_analytic_condition_cases,
    self_consistent_supervision_loss,
    train_exact_condition_epoch,
    verify_exact_conditions,
)


def _model() -> ACHARadialHoleFunctional:
    return ACHARadialHoleFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
    ).double()


class StagedTrainingTests(unittest.TestCase):
    def test_hydrogenic_case_is_a_normalized_consistent_density(self):
        for atomic_number in (1.0, 3.0):
            case = hydrogenic_one_electron_density(atomic_number, n_radial=48)
            electrons = float((case["rho_up"] * case["quadrature_weights"]).sum())
            self.assertAlmostEqual(electrons, 1.0, places=10)
            # tau must equal the von Weizsaecker value for a single orbital, and
            # the gradient must be the analytic gradient of the same density.
            grad_norm = torch.linalg.norm(case["grad_rho_up"], dim=-1)
            self.assertLess(
                float((grad_norm - 2.0 * atomic_number * case["rho_up"]).abs().max()), 1.0e-12
            )
            # tau = tau_W exactly for a single orbital.  Compare only where the
            # density has not underflowed to zero in the far tail.
            occupied = case["rho_up"] > 0.0
            tau_w = grad_norm[occupied].pow(2) / (8.0 * case["rho_up"][occupied])
            self.assertLess(float((case["tau_up"][occupied] - tau_w).abs().max()), 1.0e-12)
            self.assertTrue(torch.all(torch.isfinite(case["tau_up"])))

    def test_analytic_pretraining_update_is_finite(self):
        model = _model()
        cases = make_analytic_condition_cases(atomic_numbers=(1.0,), fractional_spins=(0.5,), n_radial=24)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        loss = train_exact_condition_epoch(model, optimizer, cases)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_uniform_gas_case_is_verified_not_fitted(self):
        cases = make_analytic_condition_cases(n_radial=24)
        roles = {case.kind: case.role for case in cases}
        self.assertEqual(roles["uniform_gas"], "verify")
        # the one-electron limit became structural once the same-spin prior was
        # calibrated to ONE_ELECTRON_ENHANCEMENT and the network was gated off
        # in one-electron regions, so it is verified rather than fitted
        self.assertEqual(roles["one_electron"], "verify")
        self.assertEqual(roles["fractional_spin"], "fit")
        residuals = verify_exact_conditions(_model(), cases)
        # Both the uniform-gas limit and the one-electron limit are now exact by
        # construction, so both are verified rather than fitted.  The
        # one-electron condition became structural once the network was gated
        # off in one-electron regions and the same-spin prior was calibrated to
        # the universal ratio ONE_ELECTRON_ENHANCEMENT.
        self.assertLess(residuals["uniform_gas[0]"], 1.0e-10)
        self.assertLess(residuals["one_electron[0]"], 1.0e-3)

    def test_one_electron_limit_is_structural_not_trained(self):
        r"""The one-electron energy must not depend on the parameters at all.

        Two ingredients make this structural rather than trained: the same-spin
        prior is calibrated to the universal ratio
        ``ONE_ELECTRON_ENHANCEMENT = (80/81) 6^{-1/3} pi^{2/3}``, which is the
        exact/Slater ratio for *every* hydrogenic density because both energies
        are linear in ``Z``; and everything the network controls -- the hole
        scale and the shape deviation -- is gated by ``1 - theta_1``.
        """

        cases = make_analytic_condition_cases(
            atomic_numbers=(1.0, 2.0), fractional_spins=(), uniform_cells=(), n_radial=48
        )
        residuals = []
        for seed in range(4):
            torch.manual_seed(seed)
            model = _model()
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.copy_(
                        torch.randn(parameter.shape, generator=generator).double() * 1.5
                    )
            residuals.append(verify_exact_conditions(model, cases)["one_electron[0]"])
        # every parameter draw gives the same answer, and it is accurate
        self.assertLess(max(residuals), 2.0e-4)
        self.assertLess(max(residuals) - min(residuals), 1.0e-6)

    def test_self_consistent_loss_handles_energy_only_and_full_observables(self):
        energy_target = SelfConsistentTargets(energy=torch.tensor(-1.0))
        energy_loss = self_consistent_supervision_loss(
            {"energy": torch.tensor(-0.8)}, energy_target
        )
        self.assertAlmostEqual(float(energy_loss), 0.04, places=6)
        full_target = SelfConsistentTargets(
            energy=torch.tensor(-1.0),
            density=torch.tensor([1.0, 2.0]),
            forces=torch.tensor([[0.0, 0.2, 0.0]]),
        )
        full_loss = self_consistent_supervision_loss(
            {
                "energy": torch.tensor(-0.8),
                "density": torch.tensor([1.2, 1.8]),
                "forces": torch.tensor([[0.1, 0.1, 0.0]]),
            },
            full_target,
        )
        self.assertGreater(float(full_loss), float(energy_loss))


class TwoElectronJointFitTests(unittest.TestCase):
    """Fractional spin is fitted jointly with the He and H- singlets."""

    def test_singlets_are_fitted_and_their_exchange_is_exact(self):
        from attn_dft import SemilocalACFunctional
        from attn_dft.stages import two_electron_correlation

        cases = make_analytic_condition_cases(n_radial=48)
        singlets = [case for case in cases if case.kind == "two_electron"]
        self.assertEqual([case.metadata["system"] for case in singlets], ["He", "H-"])
        self.assertTrue(all(case.role == "fit" for case in singlets))
        # x = 0 duplicated the one-electron case and was parameter independent
        self.assertNotIn(0.0, [case.metadata["fraction"] for case in cases
                               if case.kind == "fractional_spin"])
        torch.manual_seed(0)
        model = SemilocalACFunctional(hidden_dim=16, num_layers=1).double()
        with torch.no_grad():
            for case in singlets:
                # each spin channel is a one-electron hydrogenic density, so the
                # model exchange is exact by spin scaling: -5 zeta/8
                output = model(**case.inputs)
                exchange = float(torch.sum(output.exchange_energy_density
                                           * case.inputs["quadrature_weights"]))
                self.assertAlmostEqual(exchange, -5.0 * case.metadata["zeta"] / 8.0, delta=1.0e-3)
        correlation = two_electron_correlation(model, cases)
        self.assertLessEqual({"He", "H-"}, set(correlation))
        # untrained: the LSDA anchor, which over-correlates (exact -42 and -40)
        self.assertLess(correlation["He"], -0.08)


class HartreeFockSingletTests(unittest.TestCase):
    """He, H- and H2 at Hartree-Fock densities, with exact -E_H/2 exchange."""

    @classmethod
    def setUpClass(cls):
        try:
            import pyscf  # noqa: F401
        except ImportError:  # pragma: no cover
            raise unittest.SkipTest("PySCF not installed")
        from attn_dft.stages import hf_singlet_cases

        cls.cases = hf_singlet_cases(basis="aug-cc-pvtz", grid_level=2)

    def test_cases_integrate_two_electrons_with_hf_limit_exchange(self):
        names = [case.metadata["system"] for case in self.cases]
        self.assertEqual(names, ["He (HF)", "H- (HF)", "H2 (HF)"])
        hf_limit_exchange = {"He (HF)": -1.02577, "H- (HF)": -0.39610, "H2 (HF)": -0.65834}
        for case in self.cases:
            electrons = float((case.inputs["rho_up"] + case.inputs["rho_down"])
                              @ case.inputs["quadrature_weights"])
            self.assertAlmostEqual(electrons, 2.0, delta=1e-3)
            self.assertAlmostEqual(case.metadata["exchange"],
                                   hf_limit_exchange[case.metadata["system"]], delta=1e-3)
            self.assertEqual(case.role, "fit")

    def test_exchange_target_trains_the_single_orbital_exchange(self):
        from attn_dft import SemilocalACFunctional
        from attn_dft.stages import exact_condition_loss

        torch.manual_seed(0)
        model = SemilocalACFunctional(hidden_dim=8, num_layers=1).double()
        loss = exact_condition_loss(model, self.cases, monotonicity_weight=0.0)
        (gradient,) = torch.autograd.grad(loss, model.exchange.single_orbital.coefficients)
        self.assertGreater(float(gradient.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
