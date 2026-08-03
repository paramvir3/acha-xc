r"""The Oliver--Perdew spin-scaling relation for exchange.

.. math::

    E_x[n_\uparrow,n_\downarrow]
      = \tfrac12\Big(E_x[2n_\uparrow] + E_x[2n_\downarrow]\Big),

where :math:`E_x[2n_\sigma]` is the **spin-unpolarized** functional evaluated at
total density :math:`2n_\sigma`, i.e. with both channels set to
:math:`n_\sigma`.  It is exact, and it is the relation conventional meta-GGAs
satisfy *by construction*: one builds the unpolarized form and defines the
polarized one through this identity.

**This functional does not satisfy it.**  These tests pin the violation so it
cannot regress silently and so the size of the defect is on record.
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

    def test_the_untrained_functional_violates_it_slightly(self):
        """0.6 per cent with the network heads at zero.

        Reduced from the original defect but not eliminated; see
        :meth:`test_the_residual_violation_is_the_blend_gate`.
        """

        violation = _relative_violation(_model(), _case())
        self.assertGreater(violation, 1.0e-4)
        self.assertLess(violation, 2.0e-2)

    def test_an_active_network_violates_it_grossly(self):
        r"""Order unity once the parameters are non-trivial.

        The cause is structural, not a coding error:
        :func:`attn_dft.radial_hole.bounded_scaling_features` supplies ``s``,
        ``alpha`` and ``zeta``, every one of which is built from the **total**
        density.  The same-spin coefficients of the up channel therefore depend
        on the down density, and the sum does not decompose.

        Repairing it means feeding each same-spin channel only its own spin's
        invariants -- ``s_sigma`` and a spin-resolved ``alpha_sigma`` -- which is
        an architectural change, not a patch.
        """

        violations = [_relative_violation(_model(seed), _case()) for seed in range(3)]
        self.assertGreater(max(violations), 0.01)
        # was up to 4.7 before the same-spin channels were spin-resolved
        self.assertLess(max(violations), 1.0)

    def test_the_residual_violation_is_the_blend_gate(self):
        r"""What remains, and why it is not yet fixed.

        Everything *driving* a same-spin channel is now a functional of that
        spin alone: the features are ``(s_sigma, alpha_sigma)``, the hole scale
        and shape deviation are gated by a spin-resolved gate, and the
        one-electron calibration uses a spin-resolved indicator.  That took the
        violation from ``4.7`` to ``0.31`` at the worst seed.

        The remainder is the uniform-gas blend
        ``e = G e_hole + (1 - G) e_anchor``.  Both ``e_hole`` and ``e_anchor``
        decompose over spin, but ``G`` is built from the total density and
        multiplies an energy density already summed over channels, so the
        product does not decompose.  Removing it requires blending per channel,
        which is a restructuring of the energy assembly rather than a
        substitution, and is not attempted here.

        The Lieb-Oxford cap and the strong-coupling bound share the same defect
        but are *not* the cause: disabling both leaves the violation at
        ``0.310`` against ``0.308``.
        """

        from attn_dft.radial_hole import inhomogeneity_gate, same_spin_gate

        case = _case()
        from attn_dft.radial_hole import semilocal_invariants

        invariants = semilocal_invariants(
            case["rho_up"], case["rho_down"], case["grad_rho_up"],
            case["grad_rho_down"], case["tau_up"], case["tau_down"], eps=1.0e-7,
        )
        total = inhomogeneity_gate(invariants)
        up = same_spin_gate(invariants, "up")
        # the two differ, which is exactly why the blend does not decompose
        self.assertGreater(float((total - up).abs().max()), 1.0e-3)


if __name__ == "__main__":
    unittest.main()
