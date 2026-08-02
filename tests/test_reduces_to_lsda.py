r"""An untrained adiabatic-connection model must *be* LSDA.

This is the most basic sanity check for a functional built on a uniform-gas
anchor, and it did not exist.  Its absence hid a defect that produced a
522 kcal/mol atomization error before a single gradient step, on a model whose
118 other tests all passed.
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
    def test_untrained_model_is_lsda_on_an_inhomogeneous_density(self):
        r"""``e_xc = w_inf + (w_0 - w_inf) Phi_anchor = e_xc^LSDA`` identically.

        The anchor is defined as
        ``Phi_anchor = (e_xc^LSDA - w_inf_eff)/(w_0 - w_inf_eff)``, so the
        algebra collapses exactly.  Any deviation means something is perturbing
        ``Phi`` at initialization.
        """

        for lambda_nodes in (0, 4, 8):
            for seed in (0, 1):
                case = _molecule_like(seed)
                reference = float(
                    torch.sum(
                        spin_lda_xc_energy_density(case["rho_up"], case["rho_down"])
                        * case["quadrature_weights"]
                    )
                )
                torch.manual_seed(seed)
                model = SemilocalACFunctional(
                    hidden_dim=32, num_layers=2, nonlocal_mode="local",
                    use_dispersion=False, lambda_nodes=lambda_nodes,
                ).double()
                with torch.no_grad():
                    energy = float(model(**case).xc_energy)
                self.assertLess(
                    abs(energy - reference), 1.0e-6,
                    f"lambda_nodes={lambda_nodes} seed={seed}: "
                    f"untrained model is {energy - reference:+.4f} Eh from LSDA",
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
