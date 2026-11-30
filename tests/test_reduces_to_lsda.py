r"""An untrained adiabatic-connection model must *be* its anchor.

The anchor is the model's own exchange plus PW92 correlation, which is LSDA at
the uniform gas.  This is the most basic sanity check for a functional built on
an anchor, and it did not exist.  Its absence hid a defect that produced a
522 kcal/mol atomization error before a single gradient step, on a model whose
118 other tests all passed.  An earlier anchor reproduced LSDA itself; it
clamped wherever the calibrated exchange was deeper than LSDA, and this test
missed that because its density has alpha = 1 everywhere.  The real-molecule
check is in ``test_phase0_regressions.py``.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.lambda_curve import LambdaCurveTransformer, anchor_descent


def _molecule_like(seed: int, n_side: int = 9) -> dict:
    """A *physically consistent* inhomogeneous many-electron density.

    A sum of atom-centred Gaussians on a cubic grid, with the gradient taken
    analytically and ``tau >= tau_W`` by construction, so ``alpha`` is a
    physical iso-orbital indicator rather than an arbitrary number.  This
    matters: feeding random ``tau`` and ``grad_rho`` that do not correspond to
    any density puts ``alpha`` outside its physical range, the interpolation
    anchor then leaves ``(0, 1)`` and clamps, and the test measures the clamp
    rather than the functional.
    """

    torch.manual_seed(seed)
    axis = torch.linspace(-3.0, 3.0, n_side, dtype=torch.float64)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    points = grid.reshape(-1, 3)
    centres = torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, -0.7]], dtype=torch.float64)
    density = torch.zeros(points.shape[0], dtype=torch.float64)
    gradient = torch.zeros(points.shape[0], 3, dtype=torch.float64)
    for centre, width, amplitude in zip(centres, (1.1, 0.9), (1.4, 1.0)):
        offset = points - centre
        gaussian = amplitude * torch.exp(-width * offset.pow(2).sum(-1))
        density = density + gaussian
        gradient = gradient - 2.0 * width * gaussian.unsqueeze(-1) * offset
    density = density + 1.0e-3
    spacing = float(axis[1] - axis[0])
    weights = torch.full_like(density, spacing**3)
    # split the density unevenly between the spins, keeping each consistent
    fraction = 0.6
    weizsacker = lambda n, g: g.pow(2).sum(-1) / (8.0 * n)  # noqa: E731
    case = {}
    for label, part in (("up", fraction), ("down", 1.0 - fraction)):
        n_sigma, g_sigma = part * density, part * gradient
        case[f"rho_{label}"] = n_sigma
        case[f"grad_rho_{label}"] = g_sigma
        # tau = tau_W + a positive uniform-gas-like piece, so alpha > 0
        case[f"tau_{label}"] = weizsacker(n_sigma, g_sigma) + 0.3 * (
            6.0 * math.pi**2
        ) ** (2.0 / 3.0) * n_sigma.pow(5.0 / 3.0)
    case["quadrature_weights"] = weights
    case["grid_positions"] = points
    return case


class ReducesToLSDATests(unittest.TestCase):
    def test_untrained_model_is_its_anchor_on_an_inhomogeneous_density(self):
        r"""``e_xc = w_0 + (1 - theta_#) e_c^PW92`` identically at initialization.

        The anchor is ``Phi_anchor = 1 + (1 - theta_#) e_c / (w_0 - w_inf_eff)``,
        so ``w_inf_eff + (w_0 - w_inf_eff) Phi_anchor`` collapses to the model's
        own exchange plus PW92 correlation.  Any deviation means something is
        perturbing ``Phi`` at initialization.  (At the uniform gas ``w_0`` is
        Slater exchange, so this is LSDA there.)
        """

        from attn_dft.ac_interpolation import one_electron_indicator
        from attn_dft.energy import spin_lda_exchange_energy_density
        from attn_dft.radial_hole import semilocal_invariants

        for lambda_nodes in (0, 4, 8):
            for seed in (0, 1):
                case = _molecule_like(seed)
                torch.manual_seed(seed)
                model = SemilocalACFunctional(
                    hidden_dim=32, num_layers=2, nonlocal_mode="local",
                    use_dispersion=False, lambda_nodes=lambda_nodes,
                ).double()
                with torch.no_grad():
                    result = model(**case)
                    invariants = semilocal_invariants(
                        case["rho_up"], case["rho_down"], case["grad_rho_up"],
                        case["grad_rho_down"], case["tau_up"], case["tau_down"],
                    )
                    correlation = (
                        spin_lda_xc_energy_density(case["rho_up"], case["rho_down"])
                        - spin_lda_exchange_energy_density(case["rho_up"], case["rho_down"])
                    ) * (1.0 - one_electron_indicator(invariants, 0.1, 0.1))
                    reference = float(torch.sum(
                        (result.exchange_energy_density + correlation)
                        * case["quadrature_weights"]
                    ))
                energy = float(result.xc_energy)
                self.assertLess(
                    abs(energy - reference), 1.0e-9,
                    f"lambda_nodes={lambda_nodes} seed={seed}: "
                    f"untrained model is {energy - reference:+.3e} Eh from its anchor",
                )

    def test_lambda_transformer_returns_zero_at_initialization(self):
        r"""The correction must be exactly zero before training.

        Zero-initializing the logit layer is *not* sufficient and was the
        original defect: a softmax of zeros is **uniform**, giving the descent
        ``(0.111, 0.222, ..., 0.889)`` against an analytic anchor of
        ``(0.006, 0.028, ..., 0.201)``.  Since the module returns their
        difference, the correction started near ``0.3``.  A zero-initialized
        output gain fixes it whatever the softmax does.
        """

        torch.manual_seed(0)
        block = LambdaCurveTransformer(embedding_dim=16, n_nodes=8).double()
        h = torch.randn(50, 16, dtype=torch.float64)
        eta = torch.rand(50, dtype=torch.float64) * 3.0
        shape = torch.rand(50, dtype=torch.float64) * 5.0
        with torch.no_grad():
            correction, descent = block(h, eta, shape)
        self.assertEqual(float(correction.abs().max()), 0.0)
        # the uniform descent is still there underneath -- only the gain is zero
        self.assertGreater(
            float((descent - anchor_descent(shape, block.nodes)).abs().max()), 0.1
        )

    def test_the_gain_lets_the_correction_grow(self):
        """The fix must not make the head permanently inert."""

        torch.manual_seed(0)
        block = LambdaCurveTransformer(embedding_dim=16, n_nodes=8).double()
        with torch.no_grad():
            block.output_gain.fill_(1.0)
            correction, _ = block(
                torch.randn(50, 16, dtype=torch.float64),
                torch.rand(50, dtype=torch.float64) * 3.0,
                torch.rand(50, dtype=torch.float64) * 5.0,
            )
        self.assertGreater(float(correction.abs().max()), 1.0e-3)
        self.assertLess(float(correction.abs().max()), 1.0)


if __name__ == "__main__":
    unittest.main()


class HartreeEndpointScopeTests(unittest.TestCase):
    r"""The Hartree endpoint is valid only for globally 1- or 2-electron systems.

    :math:`w_0^{\rm SIC}=-\tfrac12\sum_\sigma n_\sigma v_{\rm H}[n_\sigma]`
    assumes the same-spin hole is :math:`-n_\sigma(\mathbf r')`, which
    integrates to :math:`-N_\sigma`.  The exact hole integrates to :math:`-1`,
    so the expression overcounts by exactly the number of electrons in the spin
    channel.  No semilocal indicator can detect this, because :math:`\alpha\to0`
    in the core of every atom, where the local 1s orbital dominates.
    """

    def test_the_endpoint_is_off_by_default(self):
        model = SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
        ).double()
        self.assertFalse(model.use_hartree_endpoint)
        self.assertFalse(model.accepts_hartree_potential)

    def test_supplying_the_potential_is_inert_unless_enabled(self):
        case = _molecule_like(0)
        potential = torch.stack(
            [torch.rand_like(case["rho_up"]) * 5.0, torch.rand_like(case["rho_up"]) * 5.0]
        )
        torch.manual_seed(0)
        model = SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
        ).double()
        with torch.no_grad():
            self.assertAlmostEqual(
                float(model(**case, v_hartree=potential).xc_energy),
                float(model(**case).xc_energy),
                places=14,
            )

    def test_enabling_it_changes_the_answer_where_it_should(self):
        """It must still act when switched on -- and only where alpha ~ 0.

        ``_molecule_like`` deliberately has ``tau >> tau_W``, so ``alpha`` is
        large, ``theta_SIC`` is zero and the endpoint is inert there.  That is
        correct behaviour, not a failure: the endpoint fires only in
        single-orbital regions.  A hydrogenic density has ``alpha = 0`` exactly.
        """

        from attn_dft.hartree import hydrogenic_hartree_potential
        from attn_dft.stages import hydrogenic_one_electron_density

        # A FRACTIONAL occupation.  Since the one-electron blend leak was fixed,
        # the semilocal path is exact for the integer hydrogen atom too, so only
        # f < 1 separates the two: -f^2 5/16 with v_H against -f^{4/3} 5/16.
        occupation = 0.5
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        for key in ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down"):
            case[key] = occupation * case[key]
        radius = torch.linalg.norm(case["grid_positions"], dim=-1)
        potential = torch.stack(
            [occupation * hydrogenic_hartree_potential(radius, 1.0), torch.zeros_like(radius)]
        )
        torch.manual_seed(0)
        model = SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local",
            use_dispersion=False, use_hartree_endpoint=True,
        ).double()
        self.assertTrue(model.accepts_hartree_potential)
        with torch.no_grad():
            supplied = float(model(**case, v_hartree=potential).xc_energy)
            omitted = float(model(**case).xc_energy)
        exact = -(occupation**2) * 0.3125
        self.assertGreater(abs(supplied - omitted), 1.0e-3)
        # and it moves onto the exact fractional-charge energy
        self.assertLess(abs(supplied - exact), 1.0e-5)
