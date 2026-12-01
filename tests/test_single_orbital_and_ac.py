r"""Phase 1, items 1 and 4: learnable single-orbital exchange; AC monotonicity.

* Where a spin channel holds one orbital, the exchange enhancement is a learned
  ``F(s)``, constrained by one linear condition so that every hydrogenic
  density stays exact (and with it every two-electron hydrogenic singlet).
* The functional's own ``W_lambda = d/dlambda[lambda^2 E_xc[n_{1/lambda}]]`` is
  evaluated exactly from density scaling, and a penalty keeps it decreasing.
"""

import math
import sys
import unittest
from pathlib import Path

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.adiabatic import ac_monotonicity_penalty, coupling_constant_curve
from attn_dft.checkpoints import build_model
from attn_dft.radial_hole import (
    BATHTUB_ENHANCEMENT,
    ONE_ELECTRON_ENHANCEMENT,
    LocalRadialHoleTransport,
    SingleOrbitalExchange,
)
from attn_dft.stages import hydrogenic_one_electron_density, two_electron_singlet_density

sys.path.insert(0, str(Path(__file__).parent))
from test_reduces_to_lsda import _molecule_like  # noqa: E402

PI = math.pi


def _gaussian_one_electron(exponent: float = 0.5) -> dict:
    grid = hydrogenic_one_electron_density(1.0, n_radial=120)
    r = grid["grid_positions"].norm(dim=-1)
    n = (2.0 * exponent / PI) ** 1.5 * torch.exp(-2.0 * exponent * r**2)
    grad = -4.0 * exponent * n[:, None] * grid["grid_positions"]
    return dict(grid, rho_up=n, grad_rho_up=grad,
                tau_up=(grad**2).sum(-1) / (8.0 * n.clamp(min=1.0e-300)))


def _perturb(model: torch.nn.Module, seed: int, sigma: float) -> torch.nn.Module:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn(parameter.shape, generator=generator,
                                               dtype=parameter.dtype))
    return model


class SingleOrbitalExchangeTests(unittest.TestCase):
    def test_bounded_and_untrained_is_f1(self):
        module = SingleOrbitalExchange().double()
        s = torch.linspace(0.0, 50.0, 2001, dtype=torch.float64)
        torch.testing.assert_close(module(s), torch.full_like(s, ONE_ELECTRON_ENHANCEMENT))
        with torch.no_grad():
            module.coefficients.copy_(torch.tensor([9.0, -9.0, 9.0, -9.0]))
        value = module(s)
        self.assertLessEqual(float(value.max()), BATHTUB_ENHANCEMENT + 1e-12)
        self.assertGreaterEqual(float(value.min()), 2 * ONE_ELECTRON_ENHANCEMENT
                                - BATHTUB_ENHANCEMENT - 1e-12)

    def test_hydrogenic_means_match_dense_quadrature(self):
        r = torch.linspace(1.0e-7, 60.0, 1_000_001, dtype=torch.float64)
        n = torch.exp(-2.0 * r) / PI
        s = (6.0 * PI**2 * n) ** (-1.0 / 3.0)
        t = s / (1.0 + s)
        weight = n ** (4.0 / 3.0) * r**2
        dense = torch.stack([(weight * t**j).sum() / weight.sum() for j in range(1, 5)])
        torch.testing.assert_close(SingleOrbitalExchange().double().means, dense,
                                   rtol=1e-8, atol=0)

    def test_hydrogenic_densities_stay_exact_and_others_learn(self):
        torch.manual_seed(0)
        model = SemilocalACFunctional(hidden_dim=16, num_layers=1).double()
        gaussian = _gaussian_one_electron()
        energies = []
        for coefficients in ([0.0] * 4, [3.0, -3.0, 3.0, -3.0], [-2.0, 1.0, 0.5, 2.0]):
            with torch.no_grad():
                model.exchange.single_orbital.coefficients.copy_(torch.tensor(coefficients))
                for z in (1.0, 2.0, 4.0):
                    energy = float(model(**hydrogenic_one_electron_density(z, n_radial=120)).xc_energy)
                    self.assertAlmostEqual(energy, -5.0 * z / 16.0, delta=1e-9)
                for zeta in (27.0 / 16.0, 11.0 / 16.0):
                    singlet = two_electron_singlet_density(zeta, n_radial=120)
                    output = model(**singlet)
                    exchange = float(torch.sum(output.exchange_energy_density
                                               * singlet["quadrature_weights"]))
                    self.assertAlmostEqual(exchange, -5.0 * zeta / 8.0, delta=1e-9)
                energies.append(float(model(**gaussian).xc_energy))
        # a non-hydrogenic one-orbital density is no longer frozen
        self.assertGreater(max(energies) - min(energies), 1.0e-4)

    def test_the_submodule_follows_the_module_dtype(self):
        transport = LocalRadialHoleTransport(hidden_dim=8, num_layers=1, exchange_only=True)
        for dtype in (torch.float32, torch.float64):
            transport = transport.to(dtype)
            self.assertEqual(transport.single_orbital.means.dtype, dtype)

    def test_exchange_deviation_scale_is_configurable(self):
        model = build_model({"architecture": "semilocal-ac", "exchange_deviation_scale": 0.05})
        self.assertEqual(model.exchange.deviation_scale, 0.05)


class CouplingConstantCurveTests(unittest.TestCase):
    def test_pure_exchange_gives_a_flat_curve(self):
        """E_x[n_gamma] = gamma E_x[n], so W_lambda = E_x for every lambda."""

        torch.manual_seed(0)
        exchange = LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                            exchange_only=True).double()
        case = _molecule_like(0)

        class Wrapped(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, **kwargs):
                kwargs.pop("grid_positions", None)
                result = self.inner(**kwargs)
                return type("R", (), {"total_xc_energy": result.xc_energy})()

        curve = coupling_constant_curve(_perturb(Wrapped(exchange), 1, 0.1), case)
        with torch.no_grad():
            reference = float(exchange(**{k: v for k, v in case.items()
                                          if k != "grid_positions"}).xc_energy)
        torch.testing.assert_close(curve, torch.full_like(curve, reference),
                                   rtol=1e-9, atol=1e-9)

    def test_untrained_functional_is_monotone(self):
        torch.manual_seed(0)
        model = SemilocalACFunctional(hidden_dim=32, num_layers=2).double()
        for case in (two_electron_singlet_density(27.0 / 16.0, n_radial=48), _molecule_like(0)):
            self.assertEqual(float(ac_monotonicity_penalty(model, case)), 0.0)

    def test_the_penalty_sees_and_differentiates_a_violation(self):
        torch.manual_seed(0)
        model = _perturb(SemilocalACFunctional(hidden_dim=32, num_layers=2).double(), 4, 2.0)
        lambdas = torch.linspace(0.02, 1.0, 50).tolist()
        penalty = ac_monotonicity_penalty(
            model, two_electron_singlet_density(27.0 / 16.0, n_radial=48), lambdas)
        self.assertGreater(float(penalty.detach()), 0.0)
        gradients = torch.autograd.grad(penalty, [p for p in model.parameters()],
                                        allow_unused=True)
        norm = sum(float(g.abs().sum()) for g in gradients if g is not None)
        self.assertTrue(math.isfinite(norm))
        self.assertGreater(norm, 0.0)


if __name__ == "__main__":
    unittest.main()
