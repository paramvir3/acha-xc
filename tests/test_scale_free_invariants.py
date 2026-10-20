r"""No absolute scale may enter a quantity that must be scale invariant.

The dimensionless invariants, the Lieb--Oxford reference, the
correlation-strength descriptor and the three-point interpolation all used
fixed floors -- 1e-7 on densities, on tau, on tau_unif and on energy
densities.  Those are absolute scales: they are reached across every
molecular tail, and they broke three properties claimed as exact.

* uniform scaling of exchange held only to 4e-5 on a hydrogenic density;
* in the tail, alpha returned to 1 instead of 0, which reopened the network,
  so the one-electron energy depended on the parameters (spread up to
  3e-4 mEh) and on the grid (0.133 to 0.138 mEh);
* the Lieb--Oxford cap divided by max(|e_x^LDA|, 1e-7) and so replaced the
  tail exchange energy density by ~0.074 e_x^LDA.

Every test below fails on that code.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.constants import PI
from attn_dft.energy import spin_lda_exchange_energy_density
from attn_dft.radial_hole import (
    LocalRadialHoleTransport,
    semilocal_invariants,
    smooth_lieb_oxford_bound,
)
from attn_dft.sce import (
    correlation_strength,
    interpolation_shape_from_endpoints,
    sce_energy_density,
    sce_zero_point_energy_density,
)
from attn_dft.stages import hydrogenic_one_electron_density

DTYPE = torch.float64


def _draw(model, scale, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(scale * torch.randn(parameter.shape, generator=generator, dtype=DTYPE))
    return model.eval()


def _hydrogenic(Z, n=6000, extent=60.0):
    """A hydrogenic 1s density on a logarithmic radial grid reaching n ~ 1e-50."""

    x = torch.logspace(-6, math.log10(extent), n, dtype=DTYPE)
    dx = torch.cat([x[1:] - x[:-1], (x[-1] - x[-2]).unsqueeze(0)])
    r = x / Z
    density = (Z**3 / PI) * torch.exp(-2.0 * Z * r)
    grad = torch.zeros(n, 3, dtype=DTYPE)
    grad[:, 0] = -2.0 * Z * density
    zero = torch.zeros_like(density)
    return {
        "rho_up": density, "rho_down": zero,
        "grad_rho_up": grad, "grad_rho_down": torch.zeros_like(grad),
        "tau_up": 0.5 * Z**2 * density, "tau_down": zero,
        "quadrature_weights": 4.0 * PI * r.pow(2) * (dx / Z),
    }


class InvariantTests(unittest.TestCase):
    def test_alpha_is_zero_to_rounding_and_s_is_exact_across_a_one_electron_tail(self):
        r"""``alpha_up = 0`` to rounding and ``s_up = Z/k_F`` down to n ~ 1e-25.

        alpha is a difference of two equal quantities, each of size
        tau/tau_unif, which grows as n^{-2/3} in a tail; whatever the algebraic
        form, its absolute rounding error is ~eps tau/tau_unif.  The test holds
        it to that bound everywhere, and below 1e-5 wherever n > 1e-15.  The old
        1e-7 floors made alpha tend to 1 below n ~ 1e-5.
        """

        case = _hydrogenic(1.0)
        inv = semilocal_invariants(case["rho_up"], case["rho_down"], case["grad_rho_up"],
                                   case["grad_rho_down"], case["tau_up"], case["tau_down"])
        n = case["rho_up"]
        tail = (n > 1.0e-25) & (n < 1.0e-5)
        self.assertGreater(int(tail.sum()), 100)
        ratio = case["tau_up"] / (0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * n.pow(5.0 / 3.0))
        rounding = 64.0 * torch.finfo(DTYPE).eps * ratio
        self.assertTrue(torch.all(inv["alpha_up"][tail] <= rounding[tail]))
        resolved = tail & (n > 1.0e-15)
        self.assertLess(float(inv["alpha_up"][resolved].max()), 1.0e-5)
        kf = (6.0 * PI**2 * case["rho_up"][tail]).pow(1.0 / 3.0)
        self.assertLess(float(((inv["s_up"][tail] - 1.0 / kf) * kf).abs().max()), 1.0e-12)

    def test_the_ratio_form_of_alpha_is_the_definition(self):
        r"""``tau/tau_unif - (5/3)s^2/d_s`` equals ``(tau - tau_W)/tau_unif``."""

        generator = torch.Generator().manual_seed(0)
        up = torch.rand(500, generator=generator, dtype=DTYPE) + 0.05
        down = torch.rand(500, generator=generator, dtype=DTYPE) + 0.05
        gu = torch.randn(500, 3, generator=generator, dtype=DTYPE)
        gd = torch.randn(500, 3, generator=generator, dtype=DTYPE)
        tu = gu.pow(2).sum(-1) / (8 * up) + torch.rand(500, generator=generator, dtype=DTYPE)
        td = gd.pow(2).sum(-1) / (8 * down) + torch.rand(500, generator=generator, dtype=DTYPE)
        inv = semilocal_invariants(up, down, gu, gd, tu, td)
        n, grad = up + down, gu + gd
        tau_w = grad.pow(2).sum(-1) / (8.0 * n)
        tau_unif = 0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * (up.pow(5.0 / 3.0) + down.pow(5.0 / 3.0))
        direct = ((tu + td - tau_w) / tau_unif).clamp(min=0.0)
        self.assertLess(float((inv["alpha"] - direct).abs().max()), 1.0e-12)
        for key, density, g, t in (("up", up, gu, tu), ("down", down, gd, td)):
            spin_direct = ((t - g.pow(2).sum(-1) / (8 * density))
                           / (0.3 * (6 * PI**2) ** (2 / 3) * density.pow(5 / 3))).clamp(min=0.0)
            self.assertLess(float((inv[f"alpha_{key}"] - spin_direct).abs().max()), 1.0e-12)


class ExactnessTests(unittest.TestCase):
    def test_uniform_scaling_of_exchange_is_exact_with_the_tail(self):
        for seed in range(3):
            model = _draw(LocalRadialHoleTransport(hidden_dim=24, num_layers=2,
                                                   exchange_only=True).double(), 1.5, seed)
            with torch.no_grad():
                per_z = [float(model(**_hydrogenic(Z)).xc_energy) / Z for Z in (1.0, 2.0, 5.0, 10.0)]
            for value in per_z[1:]:
                self.assertLess(abs(value / per_z[0] - 1.0), 1.0e-14, seed)

    def test_the_one_electron_energy_does_not_depend_on_the_parameters(self):
        for n_radial in (48, 192):
            case = hydrogenic_one_electron_density(1.0, n_radial=n_radial)
            energies = []
            for seed in range(4):
                model = _draw(SemilocalACFunctional(hidden_dim=16, num_layers=1,
                                                    nonlocal_mode="local",
                                                    use_dispersion=False).double(), 1.5, seed)
                with torch.no_grad():
                    energies.append(float(model(**case).xc_energy))
            self.assertLess(max(energies) - min(energies), 1.0e-14, n_radial)

    def test_the_one_electron_energy_is_converged_in_the_grid(self):
        model = _draw(SemilocalACFunctional(hidden_dim=16, num_layers=1, nonlocal_mode="local",
                                            use_dispersion=False).double(), 1.5, 0)
        energies = []
        for n_radial in (48, 96, 192):
            with torch.no_grad():
                energies.append(float(model(**hydrogenic_one_electron_density(1.0, n_radial=n_radial)).xc_energy))
        self.assertLess(max(energies) - min(energies), 1.0e-9)


class TailTests(unittest.TestCase):
    def test_the_lieb_oxford_cap_is_the_identity_in_the_tail(self):
        """Inside its window the cap must not touch a tail energy density."""

        density = torch.logspace(-25, -5, 50, dtype=DTYPE)
        slater = spin_lda_exchange_energy_density(density, torch.zeros_like(density))
        for factor in (1.0, 1.2, 1.4):
            capped = smooth_lieb_oxford_bound(factor * slater, density)
            self.assertLess(float(((capped - factor * slater) / slater).abs().max()), 1.0e-14)

    def test_the_correlation_strength_is_scale_free(self):
        density = torch.logspace(-20, 1, 200, dtype=DTYPE)
        w0 = 1.2 * spin_lda_exchange_energy_density(0.5 * density, 0.5 * density)
        eta = correlation_strength(w0, density)
        for gamma in (1.0e-3, 10.0):
            scaled = correlation_strength(gamma**4 * w0, gamma**3 * density)
            self.assertLess(float((scaled - eta).abs().max()), 1.0e-14)
        self.assertLess(float((eta - eta[-1]).abs().max()), 1.0e-14)   # constant: same F_x

    def test_the_three_point_interpolation_survives_the_tail(self):
        density = torch.logspace(-20, -5, 50, dtype=DTYPE)
        w0 = spin_lda_exchange_energy_density(0.5 * density, 0.5 * density)
        shape = interpolation_shape_from_endpoints(
            w0, sce_energy_density(density), sce_zero_point_energy_density(density))
        self.assertTrue(torch.all(shape > 0.0))


if __name__ == "__main__":
    unittest.main()
