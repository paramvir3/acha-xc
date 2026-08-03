r"""Analytic Fourier transforms of the radial hole basis.

These are a **diagnostic**, not a constraint.  See
:func:`attn_dft.radial_hole.structure_factor_residual` for why.
"""

import math
import unittest

import torch

from attn_dft.radial_hole import (
    basis_fourier_transform,
    make_radial_hole_basis,
    structure_factor_residual,
)


class FourierTransformTests(unittest.TestCase):
    def test_every_element_carries_unit_charge(self):
        r""":math:`\hat B(0)=1` for every basis function."""

        basis = make_radial_hole_basis()
        value = basis_fourier_transform(basis, torch.tensor([1.0e-9], dtype=torch.float64))
        self.assertTrue(torch.allclose(value[0], torch.ones(basis.size, dtype=torch.float64)))

    def test_analytic_transforms_match_brute_force_quadrature(self):
        r"""Against :math:`\hat B(q)=\frac{4\pi}{q}\int u B(u)\sin(qu)\,du`.

        The Fermi element decays only algebraically, so it is integrated to
        ``u = 300`` and still carries the largest residual; the Gaussians and
        Slaters agree to machine precision.
        """

        basis = make_radial_hole_basis()
        radius = torch.linspace(1.0e-7, 300.0, 600_001, dtype=torch.float64)
        step = float(radius[1] - radius[0])
        sampled = basis.evaluate(radius)
        for q in (0.25, 0.75, 1.5, 3.0):
            analytic = basis_fourier_transform(
                basis, torch.tensor([q], dtype=torch.float64)
            )[0]
            numeric = (
                4.0 * math.pi / q
                * torch.sum(radius.unsqueeze(-1) * sampled * torch.sin(q * radius).unsqueeze(-1), dim=0)
                * step
            )
            self.assertLess(float((analytic - numeric).abs().max()), 1.0e-4)

    def test_exchange_hole_reproduces_the_analytic_structure_factor(self):
        r"""``C = -1`` on the Fermi element is the LSDA exchange hole, whose
        structure factor is ``S_x = 3q/4 - q^3/16`` for ``q <= 2`` and ``1``
        beyond -- non-negative everywhere, as N-representability requires of a
        homogeneous system."""

        basis = make_radial_hole_basis()
        coefficients = torch.zeros(basis.size, dtype=torch.float64)
        coefficients[0] = -1.0
        for q in (0.5, 1.0, 2.0, 4.0):
            expected = 0.75 * q - q**3 / 16.0 if q <= 2.0 else 1.0
            value = float(
                structure_factor_residual(
                    coefficients,
                    basis_fourier_transform(basis, torch.tensor([q], dtype=torch.float64)),
                )[0]
            )
            self.assertAlmostEqual(value, expected, places=9)
            self.assertGreaterEqual(value, 0.0)


if __name__ == "__main__":
    unittest.main()
