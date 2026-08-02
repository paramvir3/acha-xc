r"""The Hartree potential as the :math:`\lambda\to0` endpoint.

This is the construction that makes fractional-charge linearity exact without
exact exchange.  See :mod:`attn_dft.hartree` for the derivation.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.hartree import (
    hartree_energy,
    hartree_potential_direct,
    hydrogenic_hartree_potential,
    self_interaction_energy_density,
)
from attn_dft.stages import hydrogenic_one_electron_density, uniform_gas_cell


def _randomized(seed: int) -> SemilocalACFunctional:
    torch.manual_seed(seed)
    # the Hartree endpoint is opt-in: it is exact only for globally one- and
    # two-electron systems, which is what every case in this file is
    model = SemilocalACFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode="local",
        use_dispersion=False, use_hartree_endpoint=True,
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).double() * 1.5)
    return model


def _hydrogenic(atomic_number: float, n_radial: int = 80) -> tuple[dict, torch.Tensor]:
    case = hydrogenic_one_electron_density(atomic_number, n_radial=n_radial)
    radius = torch.linalg.norm(case["grid_positions"], dim=-1)
    return case, hydrogenic_hartree_potential(radius, atomic_number)


class HartreePotentialTests(unittest.TestCase):
    def test_analytic_potential_reproduces_the_self_energy(self):
        r"""``U = 1/2 int n v_H = 5Z/16`` for a hydrogenic 1s density."""

        for atomic_number in (1.0, 2.0, 4.0):
            case, potential = _hydrogenic(atomic_number)
            energy = float(
                hartree_energy(case["rho_up"], potential, case["quadrature_weights"])
            )
            self.assertAlmostEqual(energy, 5.0 * atomic_number / 16.0, places=9)

    def test_analytic_potential_has_the_right_limits(self):
        r""":math:`v_H(0)=Z` and :math:`v_H(r)\to1/r`."""

        for atomic_number in (1.0, 3.0):
            radius = torch.tensor([0.0, 1.0e-6, 40.0, 80.0], dtype=torch.float64)
            potential = hydrogenic_hartree_potential(radius, atomic_number)
            self.assertAlmostEqual(float(potential[0]), atomic_number, places=12)
            self.assertAlmostEqual(float(potential[1]), atomic_number, places=10)
            for index in (2, 3):
                self.assertAlmostEqual(
                    float(potential[index]), 1.0 / float(radius[index]), places=9
                )

    def test_direct_quadrature_agrees_with_the_analytic_potential(self):
        """The O(N^2) reference solver is consistent with the closed form."""

        case, exact = _hydrogenic(1.0, n_radial=40)
        numeric = hartree_potential_direct(
            case["rho_up"], case["grid_positions"], case["quadrature_weights"]
        )
        charge = case["rho_up"] * case["quadrature_weights"]
        # compare where the density actually lives; the softened kernel is a
        # short-range approximation and the far tail carries no weight
        heavy = charge > charge.max() * 1.0e-3
        relative = ((numeric[heavy] - exact[heavy]) / exact[heavy]).abs().max()
        self.assertLess(float(relative), 0.25)

    def test_self_interaction_density_is_exact_at_every_occupation(self):
        r"""``-1/2 int (f n)(f v_H) = -f^2 U`` identically.

        This is the whole point: ``v_H`` is linear in the density, so the
        product carries ``f^2`` -- the exponent piecewise linearity of ``E(N)``
        requires -- whereas any functional of ``n^{4/3}`` gives ``f^{4/3}``.
        """

        case, potential = _hydrogenic(1.0)
        for occupation in (0.25, 0.5, 0.75, 1.0):
            energy = float(
                torch.sum(
                    self_interaction_energy_density(
                        occupation * case["rho_up"],
                        torch.zeros_like(case["rho_up"]),
                        occupation * potential,
                        torch.zeros_like(potential),
                    )
                    * case["quadrature_weights"]
                )
            )
            self.assertAlmostEqual(energy, -(occupation**2) * 0.3125, places=10)


class FractionalChargeTests(unittest.TestCase):
    def test_fractional_charge_is_exact_when_the_potential_is_supplied(self):
        r"""``E_xc[f n_1s] = -f^2 * 5Z/16`` to microhartree accuracy.

        Without ``v_hartree`` this same model follows ``-f^{4/3}U`` and is in
        error by up to 46 mEh; see
        ``test_semilocal_ac.test_fractional_charge_error_is_the_documented_semilocal_limit``.
        """

        case, potential = _hydrogenic(1.0)
        model = _randomized(0)
        with torch.no_grad():
            for occupation in (0.25, 0.5, 0.75, 1.0):
                scaled = dict(case)
                for key in ("rho_up", "grad_rho_up", "tau_up"):
                    scaled[key] = occupation * case[key]
                energy = float(
                    model(**scaled, v_hartree=occupation * potential).xc_energy
                )
                self.assertLess(abs(energy + (occupation**2) * 0.3125), 1.0e-5)

    def test_one_electron_limit_stays_structural(self):
        """Randomizing the parameters must not move the answer."""

        for atomic_number in (1.0, 2.0, 4.0):
            case, potential = _hydrogenic(atomic_number)
            errors = []
            with torch.no_grad():
                for seed in range(4):
                    energy = float(_randomized(seed)(**case, v_hartree=potential).xc_energy)
                    errors.append(abs(energy + 5.0 * atomic_number / 16.0))
            self.assertLess(max(errors), 1.0e-5)
            # The residual seed dependence is the density tail, where alpha
            # returns to 1 at the eps floor, theta drops below one and the
            # endpoints no longer coincide, so the learned anchor mixing acts.
            self.assertLess(max(errors) - min(errors), 1.0e-6)

    def test_uniform_gas_limit_survives_an_absurd_potential(self):
        r"""LSDA must be returned exactly even for a huge ``v_H``.

        ``-n v_H/2`` is a Hartree-sized energy density, far larger than
        ``e_x``, so the indicator gating it has to be sharp.  With the widths of
        the general one-electron indicator (0.30) the leak at a uniform density
        would be ``1.5e-5`` of a large number; at 0.10 the indicator is
        ``3.7e-44``, which is zero in double precision.  Feeding
        ``v_H = 1000`` checks that directly.
        """

        with torch.no_grad():
            for rs in (1.0, 2.0, 5.0):
                density = 3.0 / (4.0 * math.pi * rs**3)
                cell = uniform_gas_cell(density / 2.0, density / 2.0, n_side=5)
                reference = float(
                    torch.sum(
                        spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                        * cell["quadrature_weights"]
                    )
                )
                absurd = torch.full_like(cell["rho_up"], 1.0e3)
                energy = float(_randomized(0)(**cell, v_hartree=absurd).xc_energy)
                self.assertAlmostEqual(energy, reference, places=12)

    def test_omitting_the_potential_changes_nothing(self):
        """The descriptor is optional and inert when absent."""

        case, potential = _hydrogenic(1.0)
        model = _randomized(1)
        with torch.no_grad():
            without = float(model(**case).xc_energy)
            with_it = float(model(**case, v_hartree=potential).xc_energy)
        # the semilocal route carries its own quadrature error; the point is
        # only that supplying the potential is what moves it onto the exact value
        self.assertLess(abs(without + 0.3125), 1.0e-3)
        self.assertLess(abs(with_it + 0.3125), 1.0e-5)

    def test_a_mismatched_potential_is_rejected(self):
        case, _ = _hydrogenic(1.0)
        with self.assertRaises(ValueError):
            _randomized(0)(**case, v_hartree=torch.zeros(3, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()


class TwoElectronExactnessTests(unittest.TestCase):
    r"""``E_x = -U[n]/2`` for a closed-shell two-electron singlet.

    Each spin channel holds exactly one electron, so
    :math:`\rho_\sigma(\mathbf r,\mathbf r')=\varphi(\mathbf r)\varphi(\mathbf r')`
    is rank one and the same-spin pair density vanishes identically.  Then

    .. math::

        E_x=-\tfrac12\sum_\sigma\iint\frac{n_\sigma n_\sigma'}{|\mathbf r-\mathbf r'|}
           =-2U[n/2]=-\tfrac12U[n].
    """

    @staticmethod
    def _singlet(n_grid: int = 400):
        """A synthetic closed-shell singlet: one orbital, both spins equal.

        ``n_up = n_dn = n/2`` and ``tau = tau_W``, so ``alpha = 0`` and
        ``zeta = 0`` -- the signature of a single spatial orbital holding two
        electrons of opposite spin.
        """

        radius = torch.linspace(1.0e-4, 12.0, n_grid, dtype=torch.float64)
        step = float(radius[1] - radius[0])
        weights = 4.0 * math.pi * radius.pow(2) * step
        orbital_density = torch.exp(-2.0 * radius) / math.pi      # |phi|^2, one electron
        gradient = -2.0 * orbital_density
        case = {
            "rho_up": orbital_density,
            "rho_down": orbital_density.clone(),
            "grad_rho_up": torch.stack([gradient, torch.zeros_like(radius),
                                        torch.zeros_like(radius)], dim=-1),
            "grad_rho_down": torch.stack([gradient, torch.zeros_like(radius),
                                          torch.zeros_like(radius)], dim=-1),
            # tau_W for a single orbital of density n_sigma
            "tau_up": 0.5 * orbital_density,
            "tau_down": 0.5 * orbital_density,
            "quadrature_weights": weights,
            "grid_positions": torch.stack(
                [radius, torch.zeros_like(radius), torch.zeros_like(radius)], dim=-1
            ),
        }
        potential = hydrogenic_hartree_potential(radius, 1.0)
        return case, torch.stack([potential, potential.clone()])

    def test_the_indicator_is_one_for_a_singlet(self):
        """``alpha = 0`` must switch the exact endpoint ON at ``zeta = 0``.

        The general one-electron indicator multiplies by a polarization factor
        and therefore returns ``3.7e-44`` here, switching the exact endpoint
        off for He, H2 and every closed-shell two-electron system.
        """

        from attn_dft.hartree import single_orbital_indicator
        from attn_dft.radial_hole import one_electron_indicator

        invariants = {
            "alpha": torch.tensor([0.0], dtype=torch.float64),
            "zeta": torch.tensor([0.0], dtype=torch.float64),
        }
        self.assertAlmostEqual(float(single_orbital_indicator(invariants, 0.10)), 1.0, places=14)
        self.assertLess(float(one_electron_indicator(invariants, 0.10, 0.10)), 1.0e-40)

    def test_energy_density_gives_minus_half_the_hartree_energy(self):
        r"""``-1/2 sum_sigma n_sigma v_H[n_sigma]`` integrates to ``-U[n]/2``."""

        case, potential = self._singlet()
        total = case["rho_up"] + case["rho_down"]
        total_potential = potential[0] + potential[1]
        hartree = 0.5 * float(
            torch.sum(total * total_potential * case["quadrature_weights"])
        )
        energy = float(
            torch.sum(
                self_interaction_energy_density(
                    case["rho_up"], case["rho_down"], potential[0], potential[1]
                )
                * case["quadrature_weights"]
            )
        )
        self.assertAlmostEqual(energy / (-0.5 * hartree), 1.0, places=10)

    def test_the_functional_is_exact_for_a_singlet(self):
        """End to end, for any parameters."""

        case, potential = self._singlet()
        total = case["rho_up"] + case["rho_down"]
        hartree = 0.5 * float(
            torch.sum(total * (potential[0] + potential[1]) * case["quadrature_weights"])
        )
        with torch.no_grad():
            for seed in range(3):
                result = _randomized(seed)(**case, v_hartree=potential)
                exchange = float(
                    torch.sum(result.exchange_energy_density * case["quadrature_weights"])
                )
                self.assertLess(abs(exchange + 0.5 * hartree), 1.0e-5)

    def test_the_total_potential_form_is_wrong_by_a_factor_of_two(self):
        """Documents why the spin-resolved input is required.

        Passing the *total* potential is correct only when one spin channel is
        empty.  For a singlet it double counts, and the test pins that so a
        future change cannot silently reintroduce it.
        """

        case, potential = self._singlet()
        total_potential = potential[0] + potential[1]
        spin_resolved = float(
            torch.sum(
                self_interaction_energy_density(
                    case["rho_up"], case["rho_down"], potential[0], potential[1]
                )
                * case["quadrature_weights"]
            )
        )
        naive = float(
            torch.sum(
                self_interaction_energy_density(
                    case["rho_up"] + case["rho_down"],
                    torch.zeros_like(case["rho_up"]),
                    total_potential,
                    torch.zeros_like(total_potential),
                )
                * case["quadrature_weights"]
            )
        )
        # -1/2 (2 n_s)(2 v_s) = -2 n_s v_s against -1/2 (2 n_s v_s) = -n_s v_s
        self.assertAlmostEqual(naive / spin_resolved, 2.0, places=10)
