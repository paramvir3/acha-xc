r"""The Lieb--Oxford bound on exchange, applied per spin channel.

The theorem bounds the exchange of any density, including the fully polarized
one-channel density :math:`n_\sigma`:
:math:`E_x[n_\sigma,0]\ge-C_{\rm LO}\int n_\sigma^{4/3}`.  Capping each channel
against it, pointwise, implies the total bound for every polarization,

.. math::  e_\uparrow+e_\downarrow\ \ge\ -C_{\rm LO}(n_\uparrow^{4/3}+n_\downarrow^{4/3})
           \ \ge\ -C_{\rm LO}\,n^{4/3},

and keeps each channel a functional of its own spin, so spin scaling survives.
The previous per-spin cap was weaker by :math:`2^{1/3}` and admitted
:math:`F_x=2.79` at full polarization against the theorem's 2.215.
"""

import math
import unittest

import torch

from attn_dft.radial_hole import LIEB_OXFORD_FACTOR, LocalRadialHoleTransport

C_LO = LIEB_OXFORD_FACTOR * 0.75 * (3.0 / math.pi) ** (1.0 / 3.0)


class _DeepExchange(LocalRadialHoleTransport):
    """Same model, with each same-spin hole energy replaced by 40x Slater.

    No physical parameter set reaches this regime easily, which is exactly why
    the cap must be tested by forcing it: a test that never makes the cap bind
    passes whether or not the cap is right.  The forced value is fixed rather
    than a multiple of the model's own term, which for some parameter draws is
    positive and would exercise the e_x <= 0 branch of the cap instead.
    """

    def _energy_density_terms(self, rho_up, rho_down, *args, **kwargs):
        terms = super()._energy_density_terms(rho_up, rho_down, *args, **kwargs)
        slater = 0.75 * (6.0 / math.pi) ** (1.0 / 3.0)
        return {**terms,
                "uu": -40.0 * slater * rho_up.pow(4.0 / 3.0),
                "dd": -40.0 * slater * rho_down.pow(4.0 / 3.0)}


def _density(zeta: float, n_grid: int = 120, seed: int = 3):
    generator = torch.Generator().manual_seed(seed)
    total = torch.rand(n_grid, generator=generator, dtype=torch.float64) * 0.5 + 0.05
    up, down = 0.5 * (1.0 + zeta) * total, 0.5 * (1.0 - zeta) * total
    grad = torch.randn(n_grid, 3, generator=generator, dtype=torch.float64) * 0.6
    uniform = 0.3 * (6.0 * math.pi**2) ** (2.0 / 3.0)
    tau_up = 2.0 * uniform * up.pow(5.0 / 3.0) + (0.5 * (1 + zeta) * grad).pow(2).sum(-1) / (8 * up.clamp(min=1e-30))
    tau_down = 2.0 * uniform * down.pow(5.0 / 3.0) + (0.5 * (1 - zeta) * grad).pow(2).sum(-1) / (8 * down.clamp(min=1e-30))
    return {
        "rho_up": up, "rho_down": down,
        "grad_rho_up": 0.5 * (1 + zeta) * grad, "grad_rho_down": 0.5 * (1 - zeta) * grad,
        "tau_up": tau_up, "tau_down": tau_down,
        "quadrature_weights": torch.full((n_grid,), 0.05, dtype=torch.float64),
    }


class PerSpinLiebOxfordTests(unittest.TestCase):
    def _model(self):
        torch.manual_seed(0)
        model = _DeepExchange(hidden_dim=16, num_layers=1, exchange_only=True).double()
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.3 * torch.randn(parameter.shape, generator=generator,
                                                 dtype=torch.float64))
        return model.eval()

    def test_the_cap_binds_and_the_total_bound_holds_at_every_polarization(self):
        model = self._model()
        for zeta in (0.0, 0.3, 0.7, 1.0):
            case = _density(zeta)
            with torch.no_grad():
                e = model(**case).xc_energy_density
            # A saturated cap returns the bound itself, so equality holds to
            # rounding (measured 2e-16 relative); allow 1e-14.
            slack = 1.0 + 1.0e-14
            total = case["rho_up"] + case["rho_down"]
            bound = -C_LO * total.pow(4.0 / 3.0)
            self.assertTrue(torch.all(e >= slack * bound), f"zeta={zeta}")
            # the per-channel bound, which is the stronger statement
            per_channel = -C_LO * (case["rho_up"].pow(4.0 / 3.0) + case["rho_down"].pow(4.0 / 3.0))
            self.assertTrue(torch.all(e >= slack * per_channel), f"zeta={zeta}")
            # and the cap is genuinely active: the forced terms exceed it
            self.assertGreater(float((e / per_channel).max()), 0.9, f"zeta={zeta}")

    def test_full_polarization_is_held_to_the_theorem_not_2_79(self):
        model = self._model()
        case = _density(1.0)
        with torch.no_grad():
            e = model(**case).xc_energy_density
        lda = 0.75 * (3.0 / math.pi) ** (1.0 / 3.0) * case["rho_up"].pow(4.0 / 3.0)
        self.assertLessEqual(float((-e / lda).max()), LIEB_OXFORD_FACTOR * (1.0 + 1.0e-14))

    def test_spin_scaling_survives_the_cap(self):
        """The cap must remain a sum of one-spin functionals."""

        model = self._model()
        case = _density(0.4)
        with torch.no_grad():
            both = float(model(**case).xc_energy)
            up = float(model(case["rho_up"], case["rho_up"], case["grad_rho_up"],
                             case["grad_rho_up"], case["tau_up"], case["tau_up"],
                             case["quadrature_weights"]).xc_energy)
            down = float(model(case["rho_down"], case["rho_down"], case["grad_rho_down"],
                               case["grad_rho_down"], case["tau_down"], case["tau_down"],
                               case["quadrature_weights"]).xc_energy)
        self.assertLess(abs(both - 0.5 * (up + down)) / abs(both), 1.0e-14)


if __name__ == "__main__":
    unittest.main()
