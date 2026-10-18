r"""The Oliver--Perdew spin-scaling relation for exchange.

.. math::

    E_x[n_\uparrow,n_\downarrow]
      = \tfrac12\Big(E_x[2n_\uparrow] + E_x[2n_\downarrow]\Big),

where :math:`E_x[2n_\sigma]` is the **spin-unpolarized** functional evaluated at
total density :math:`2n_\sigma`, i.e. with both channels set to
:math:`n_\sigma`.  It is exact, and it is the relation conventional meta-GGAs
satisfy *by construction*: one builds the unpolarized form and defines the
polarized one through this identity.

This functional satisfies it to machine precision, because every same-spin
quantity -- features, gates, the blend and the Lieb--Oxford cap -- is built from
one spin alone.  It did not always: these tests began by pinning a violation of
order unity, and now guard its repair.
"""

import unittest

import torch

from attn_dft import ACHARadialHoleFunctional
from attn_dft.energy import spin_lda_exchange_energy_density


def _case(n_grid: int = 200, seed: int = 51):
    torch.manual_seed(seed)
    return {
        "rho_up": torch.rand(n_grid, dtype=torch.float64) * 0.4 + 0.03,
        "rho_down": torch.rand(n_grid, dtype=torch.float64) * 0.4 + 0.03,
        "grad_rho_up": torch.randn(n_grid, 3, dtype=torch.float64) * 0.2,
        "grad_rho_down": torch.randn(n_grid, 3, dtype=torch.float64) * 0.2,
        "tau_up": torch.rand(n_grid, dtype=torch.float64) * 0.3 + 0.03,
        "tau_down": torch.rand(n_grid, dtype=torch.float64) * 0.3 + 0.03,
        "quadrature_weights": torch.rand(n_grid, dtype=torch.float64) * 0.1 + 0.02,
    }


def _model(seed: int | None = None) -> ACHARadialHoleFunctional:
    torch.manual_seed(0)
    model = ACHARadialHoleFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
    ).double()
    model.transport.exchange_only = True
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator).double() * 1.5
                )
    return model


def _exchange(model, case, up, down, grad_up, grad_down, tau_up, tau_down) -> float:
    with torch.no_grad():
        result = model.transport(
            rho_up=up, rho_down=down, grad_rho_up=grad_up, grad_rho_down=grad_down,
            tau_up=tau_up, tau_down=tau_down,
            quadrature_weights=case["quadrature_weights"],
        )
        return float(torch.sum(result.xc_energy_density * case["quadrature_weights"]))


def _relative_violation(model, case) -> float:
    c = case
    mixed = _exchange(model, c, c["rho_up"], c["rho_down"], c["grad_rho_up"],
                      c["grad_rho_down"], c["tau_up"], c["tau_down"])
    up = _exchange(model, c, c["rho_up"], c["rho_up"], c["grad_rho_up"],
                   c["grad_rho_up"], c["tau_up"], c["tau_up"])
    down = _exchange(model, c, c["rho_down"], c["rho_down"], c["grad_rho_down"],
                     c["grad_rho_down"], c["tau_down"], c["tau_down"])
    reference = 0.5 * (up + down)
    return abs(mixed - reference) / abs(reference)


class SpinScalingTests(unittest.TestCase):
    def test_spin_slater_satisfies_the_relation_exactly(self):
        """A control: the analytic reference must give zero.

        Without this the other tests cannot distinguish a real violation from a
        mis-stated relation, which is exactly the error made when this test was
        first written -- the right-hand side was taken as
        ``E_x[2n_up, 0] + E_x[0, 2n_down]`` rather than the unpolarized
        functional at total density ``2 n_sigma``.
        """

        case = _case()
        weights = case["quadrature_weights"]
        slater = lambda a, b: float(  # noqa: E731
            torch.sum(spin_lda_exchange_energy_density(a, b) * weights)
        )
        mixed = slater(case["rho_up"], case["rho_down"])
        reference = 0.5 * (
            slater(case["rho_up"], case["rho_up"])
            + slater(case["rho_down"], case["rho_down"])
        )
        self.assertAlmostEqual(mixed, reference, places=14)

    def test_the_untrained_functional_satisfies_it(self):
        """Machine precision with the network heads at zero."""

        self.assertLess(_relative_violation(_model(), _case()), 1.0e-12)

    def test_an_active_network_still_satisfies_it(self):
        r"""Machine precision for arbitrary parameters.

        This is the condition, and it now holds identically rather than
        approximately.  Three ingredients were needed, each following from the
        fact that the exchange hole is diagonal in spin and so
        :math:`E_x=\sum_\sigma E_x^\sigma[n_\sigma]` exactly.

        First, everything driving a same-spin channel reads only that spin:
        the features are :math:`(s_\sigma,\alpha_\sigma)` with
        :math:`\alpha_\sigma=(\tau_\sigma-\tau_{W,\sigma})/\tau_{{\rm unif},\sigma}`,
        and the hole scale, shape deviation and one-electron calibration are all
        gated by a spin-resolved gate.  On its own this reduced the violation
        from ``4.7`` to ``0.31``.

        Second, the uniform-gas blend is applied **per channel**,

        .. math::

            e = \sum_\sigma\Big[G_\sigma h_\sigma
                + (1-G_\sigma)e_x^{{\rm S},\sigma}\Big]
              + \Big[G\,h_{\rm os} + (1-G)\big(e_{\rm anchor}-e_x^{\rm S}\big)\Big],

        rather than once on the summed energy density.  A single gate built from
        the total density multiplying an already-summed energy cannot decompose.
        The uniform-gas limit is untouched, since every gate vanishes there and
        the expression collapses to ``e_anchor`` exactly.

        Third, the Lieb--Oxford cap is applied per spin as
        :math:`\tfrac12\,\mathrm{LO}(2e_\sigma,2n_\sigma)`, which by the
        spin-scaling relation itself is the same enhancement definition while
        remaining a functional of one spin; and the strong-coupling bound, which
        is irreducibly a total-density statement, is skipped in exchange-only
        mode where it is redundant -- the host adiabatic-connection functional
        imposes :math:`e_{\rm xc}\ge w_\infty` on the interpolated energy.
        """

        violations = [_relative_violation(_model(seed), _case()) for seed in range(4)]
        self.assertLess(max(violations), 1.0e-12)

    def test_it_holds_for_several_independent_densities(self):
        """Not an accident of one random draw."""

        for seed in (7, 23, 91):
            self.assertLess(
                _relative_violation(_model(1), _case(seed=seed)), 1.0e-12
            )
