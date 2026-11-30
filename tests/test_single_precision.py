r"""Single precision must give the double-precision answer to single-precision accuracy.

It did not.  The positivity line search kept the same-spin contact sample,
where the Pauli equality makes the pair factor exactly zero and the deviation
exactly unable to move it.  In float32 that "exactly zero" effect rounds to
~1e-7 of the largest one, above the fixed 1e-12 tolerance, so the search read
the row as blocking with no headroom and returned a step of zero almost
everywhere.  The neural deviation was switched off, and on N2 the energy moved
281 mEh.  Any training run with ``--dtype float32`` was affected.

The failure needs *active* heads: zero-initialized heads give no deviation to
block, which is why every earlier test, run at initialization or with float64
only, passed.  These tests perturb every weight and compare precisions.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.radial_hole import LocalRadialHoleTransport


def _density(n=1500, seed=0):
    generator = torch.Generator().manual_seed(seed)
    positions = torch.randn(n, 3, generator=generator, dtype=torch.float64) * 1.5
    r2 = positions.pow(2).sum(-1)
    rho = 2.0 * torch.exp(-1.2 * r2) + 0.3 * torch.exp(-0.3 * r2) + 1.0e-6
    grad = -positions * (4.8 * torch.exp(-1.2 * r2) + 0.18 * torch.exp(-0.3 * r2)).unsqueeze(-1)
    uniform = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0)
    tau = 1.1 * uniform * rho.pow(5.0 / 3.0) + grad.pow(2).sum(-1) / (8.0 * rho)
    return {
        "rho_up": 0.55 * rho, "rho_down": 0.45 * rho,
        "grad_rho_up": 0.55 * grad, "grad_rho_down": 0.45 * grad,
        "tau_up": 0.55 * tau, "tau_down": 0.45 * tau,
        "quadrature_weights": torch.full((n,), 30.0 / n, dtype=torch.float64),
    }


def _perturbed(model, seed=1, sigma=0.05):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn(parameter.shape, generator=generator,
                                               dtype=parameter.dtype))
    return model.eval()


def _single(inputs):
    return {k: v.float() if v.is_floating_point() else v for k, v in inputs.items()}


class SinglePrecisionTests(unittest.TestCase):
    def test_the_positivity_search_does_not_block_in_single_precision(self):
        # sigma = 0.01: since the learned terms are no longer damped by G and the
        # exchange-energy sign row is imposed, larger random perturbations
        # propose sign-flipping exchange and are (correctly) scaled back, which
        # would hide the float32 contact-row blocking this test exists to catch.
        torch.manual_seed(0)
        double = _perturbed(LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                                     exchange_only=True).double(), sigma=0.01)
        single = _perturbed(LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                                     exchange_only=True).double(), sigma=0.01)
        single.load_state_dict(double.state_dict())
        single = single.float()
        inputs = _density()
        with torch.no_grad():
            a, b = double(**inputs), single(**_single(inputs))
        self.assertGreater(float(a.feasible_step.mean()), 0.5)   # the deviation is live
        self.assertLess(float((a.feasible_step - b.feasible_step.double()).abs().max()), 1.0e-3)
        self.assertLess(abs(float(a.xc_energy) - float(b.xc_energy)), 1.0e-4 * abs(float(a.xc_energy)))

    def test_the_production_functional_agrees_across_precisions(self):
        torch.manual_seed(0)
        double = _perturbed(SemilocalACFunctional(hidden_dim=16, num_layers=1,
                                                  nonlocal_mode="local", lambda_nodes=4,
                                                  use_dispersion=False).double())
        single = SemilocalACFunctional(hidden_dim=16, num_layers=1, nonlocal_mode="local",
                                       lambda_nodes=4, use_dispersion=False).double()
        single.load_state_dict(double.state_dict())
        single = single.float().eval()
        inputs = _density(seed=2)
        with torch.no_grad():
            a, b = double(**inputs), single(**_single(inputs))
        self.assertLess(abs(float(a.xc_energy) - float(b.xc_energy)), 1.0e-4 * abs(float(a.xc_energy)))

    def test_double_precision_positivity_is_still_exact(self):
        """Dropping the contact row must not let any sample go negative."""

        torch.manual_seed(0)
        model = LocalRadialHoleTransport(hidden_dim=16, num_layers=1).double()
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(1.5 * torch.randn(parameter.shape, generator=generator,
                                                  dtype=torch.float64))
        inputs = _density(seed=4)
        with torch.no_grad():
            result = model(**inputs)
        self.assertGreaterEqual(float(result.min_pair_factor.min()), -1.0e-12)
        # Pauli: the same-spin hole at contact is -n_sigma, so g(0) = 0 exactly
        for index, key in enumerate(("rho_up", "rho_down")):
            residual = result.same_spin_on_top[..., index] + inputs[key]
            self.assertLess(float((residual.abs() / inputs[key]).max()), 1.0e-9)


if __name__ == "__main__":
    unittest.main()
