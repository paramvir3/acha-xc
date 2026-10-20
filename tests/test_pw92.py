r"""Perdew--Wang 1992 correlation: the uniform-gas reference of the functional.

Every exact uniform-gas limit in this package reproduces this function, so it
must itself be right.  It replaced Perdew--Zunger 1981, whose two branches
jumped by 3.2e-5 Eh per electron at r_s = 1, which had no spin stiffness, and
whose implementation clamped the density at 1e-7 and so froze epsilon_c over
the whole molecular tail.  Each test below fails on that code.
"""

import math
import unittest

import torch

from attn_dft.energy import (
    lda_correlation_per_particle_pw92,
    spin_lda_exchange_energy_density,
    spin_lda_xc_energy_density,
)
from attn_dft.sce import sce_energy_density

DTYPE = torch.float64


def _densities(rs, zeta):
    n = 3.0 / (4.0 * math.pi * rs**3)
    return 0.5 * n * (1.0 + zeta), 0.5 * n * (1.0 - zeta)


def _has_pyscf() -> bool:
    try:
        from pyscf.dft import libxc  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_has_pyscf(), "PySCF (libxc) is required")
class AgreementWithLibxcTests(unittest.TestCase):
    """Against libxc's LDA_C_PW_MOD, the form PBE is defined with."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from pyscf.dft import libxc

        rng = np.random.default_rng(0)
        cls.rs = 10.0 ** rng.uniform(-3.0, 3.0, 3000)
        cls.zeta = rng.uniform(-0.999, 0.999, 3000)
        n = 3.0 / (4.0 * np.pi * cls.rs**3)
        cls.up, cls.down = 0.5 * n * (1.0 + cls.zeta), 0.5 * n * (1.0 - cls.zeta)
        cls.exc, cls.vxc = libxc.eval_xc("LDA_C_PW_MOD", (cls.up, cls.down), spin=1, deriv=1)[:2]

    def test_the_energy_per_electron_agrees_to_rounding(self):
        ours = lda_correlation_per_particle_pw92(
            torch.tensor(self.up, dtype=DTYPE), torch.tensor(self.down, dtype=DTYPE)
        ).numpy()
        relative = abs(ours - self.exc) / abs(self.exc)
        # r_s up to 1e3 is n down to 2.4e-10: the old 1e-7 clamp fails here
        self.assertLess(float(relative.max()), 1.0e-11)

    def test_the_potential_agrees_to_rounding(self):
        up = torch.tensor(self.up, dtype=DTYPE, requires_grad=True)
        down = torch.tensor(self.down, dtype=DTYPE, requires_grad=True)
        ((up + down) * lda_correlation_per_particle_pw92(up, down)).sum().backward()
        ours = torch.stack([up.grad, down.grad], dim=1).numpy()
        relative = abs(ours - self.vxc[0]) / abs(self.vxc[0])
        self.assertLess(float(relative.max()), 1.0e-10)


class AnalyticPropertyTests(unittest.TestCase):
    def test_there_is_no_jump_at_rs_one(self):
        """Perdew--Zunger jumped by 3.2e-5 Eh per electron here."""

        def eps_c(rs, zeta):
            up, down = _densities(rs, zeta)
            return float(lda_correlation_per_particle_pw92(
                torch.tensor([up], dtype=DTYPE), torch.tensor([down], dtype=DTYPE)))

        step = 1.0e-9
        for zeta in (0.0, 0.6, 1.0):
            across = abs(eps_c(1.0 + step, zeta) - eps_c(1.0 - step, zeta))
            # the change a smooth function has over the same interval nearby
            slope = abs(eps_c(1.01 + 1.0e-6, zeta) - eps_c(1.01 - 1.0e-6, zeta)) / 2.0e-6
            self.assertLess(across, 2.0 * slope * 2.0 * step + 1.0e-14, f"zeta={zeta}")

    def test_the_high_density_limit_is_the_exact_logarithm(self):
        r"""``epsilon_c -> A ln r_s + const`` with ``A = (1 - ln 2)/pi^2``."""

        exact = (1.0 - math.log(2.0)) / math.pi**2          # 0.0310907
        slopes = []
        for rs in (1.0e-6, 1.0e-5):
            up, down = _densities(rs, 0.0)
            a = float(lda_correlation_per_particle_pw92(torch.tensor([up]), torch.tensor([down])))
            up2, down2 = _densities(rs * math.e, 0.0)
            b = float(lda_correlation_per_particle_pw92(torch.tensor([up2]), torch.tensor([down2])))
            slopes.append(b - a)                               # d eps / d ln r_s
        self.assertLess(abs(slopes[0] - exact), 1.0e-5)

    def test_the_tail_is_not_frozen(self):
        """The old clamp made every density below 1e-7 behave like r_s = 134."""

        values = [
            float(lda_correlation_per_particle_pw92(torch.tensor([0.5 * n], dtype=DTYPE),
                                                    torch.tensor([0.5 * n], dtype=DTYPE)))
            for n in (1.0e-8, 1.0e-10, 1.0e-12)
        ]
        self.assertLess(abs(values[0]), 1.0)
        self.assertGreater(abs(values[0]) / abs(values[1]), 3.0)
        self.assertGreater(abs(values[1]) / abs(values[2]), 3.0)

    def test_vacuum_is_exactly_zero_and_full_polarization_is_finite(self):
        zero = torch.zeros(3, dtype=DTYPE)
        self.assertEqual(float(spin_lda_xc_energy_density(zero, zero).abs().max()), 0.0)
        up = torch.tensor([1.0e-3, 0.1, 2.0], dtype=DTYPE, requires_grad=True)
        down = torch.zeros(3, dtype=DTYPE, requires_grad=True)
        spin_lda_xc_energy_density(up, down).sum().backward()
        self.assertTrue(torch.isfinite(up.grad).all())
        self.assertTrue(torch.isfinite(down.grad).all())

    def test_the_lsda_limit_respects_the_strong_coupling_floor(self):
        """Within r_s < 1e4 at every polarization.

        Beyond, the fully polarized fit extrapolates past the exact Wigner
        limit (-0.904/r_s against -0.896/r_s) and the floor, not the fit, is
        right; under Perdew--Zunger the crossing was at r_s ~ 300.
        """

        rs = torch.logspace(-1, 4, 2001, dtype=DTYPE)
        n = 3.0 / (4.0 * math.pi * rs**3)
        for zeta in (0.0, 0.5, 1.0):
            up, down = 0.5 * n * (1.0 + zeta), 0.5 * n * (1.0 - zeta)
            lsda = spin_lda_xc_energy_density(up, down)
            floor = sce_energy_density(n, calibration="wigner")
            self.assertTrue(torch.all(lsda >= floor), f"zeta={zeta}")
            self.assertTrue(torch.all(lsda <= spin_lda_exchange_energy_density(up, down)))


if __name__ == "__main__":
    unittest.main()
