"""Exact-condition tests for the adiabatic-connection interpolation.

Parameters are randomized to a large scale throughout: every property claimed
here is claimed for *every* parameter value, not for a trained or freshly
initialized model.
"""

import math
import unittest

import torch

from attn_dft.ac_interpolation import (
    ACInterpolationFunctional,
    one_electron_indicator,
    phi_from_shape,
    shape_from_phi,
)
from attn_dft.conditions import (
    fractional_charge_cases,
    fractional_charge_curvature,
    hydrogenic_hartree_energy,
)
from attn_dft.energy import spin_lda_exchange_energy_density, spin_lda_xc_energy_density
from attn_dft.radial_hole import semilocal_invariants
from attn_dft.sce import (
    PC_COEFFICIENT,
    PC_PER_ELECTRON,
    WIGNER_PER_ELECTRON,
    cumulative_electron_number,
    exact_two_electron_sce,
    sce_energy_density,
    sce_hole_radius,
    sce_pair_factor,
)
from attn_dft.stages import hydrogenic_one_electron_density


def _model(seed: int = 0, scale: float = 2.0, **kwargs) -> ACInterpolationFunctional:
    model = ACInterpolationFunctional(
        hidden_dim=24, num_layers=2, nonlocal_mode="local", use_dispersion=False, **kwargs
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).double() * scale)
    return model


def _hydrogenic_inputs(atomic_number: float = 1.0, occupation: float = 1.0, n_radial: int = 64):
    r"""Hydrogenic case with the *analytic* exact-exchange energy density.

    For a density matrix of rank one scaled by ``f``,
    ``|rho_sigma|^2 = f^2 n_1(r) n_1(r') = n(r) n(r')``, so

        w_0 = -(1/2) n(r) v_H[n](r),   v_H[n_1s^Z](r) = 1/r - (Z + 1/r) e^{-2Zr}.

    This is exact, which lets the test check the functional rather than a
    basis-set approximation to it.
    """

    base = hydrogenic_one_electron_density(atomic_number, n_radial=n_radial)
    case = dict(base)
    case["rho_up"] = occupation * base["rho_up"]
    case["grad_rho_up"] = occupation * base["grad_rho_up"]
    case["tau_up"] = occupation * base["tau_up"]
    radius = torch.linalg.norm(base["grid_positions"], dim=-1)
    safe = radius.clamp(min=1.0e-30)
    potential = torch.where(
        radius > 1.0e-12,
        1.0 / safe - (atomic_number + 1.0 / safe) * torch.exp(-2.0 * atomic_number * radius),
        torch.full_like(radius, float(atomic_number)),
    )
    case["exchange_energy_density"] = -0.5 * case["rho_up"] * occupation * potential
    case.pop("grid_positions")
    return case


class ShapeFunctionTests(unittest.TestCase):
    def test_phi_and_its_inverse_agree(self):
        r"""``Phi(a) = 2/(1+sqrt(1+a))`` and ``a(Phi) = (2/Phi-1)^2-1``."""

        a = torch.tensor([1.0e-8, 1.0e-3, 1.0, 8.0, 1.0e3, 1.0e6], dtype=torch.float64)
        phi = phi_from_shape(a)
        self.assertLess(float((shape_from_phi(phi) - a).abs().max() / a.max()), 1.0e-10)
        self.assertAlmostEqual(float(phi_from_shape(torch.tensor([8.0]))), 0.5, places=12)

    def test_phi_is_bounded_and_monotone(self):
        a = torch.logspace(-6, 8, 200, dtype=torch.float64)
        phi = phi_from_shape(a)
        self.assertTrue(torch.all(phi > 0.0))
        self.assertTrue(torch.all(phi < 1.0 + 1.0e-15))
        self.assertTrue(torch.all(phi[1:] <= phi[:-1] + 1.0e-15))

    def test_phi_matches_the_direct_lambda_integral(self):
        """``Phi`` must equal the quadrature of ``(1+a lambda)^{-1/2}``."""

        for value in (0.5, 3.0, 40.0):
            lam = torch.linspace(0.0, 1.0, 200001, dtype=torch.float64)
            direct = torch.trapz((1.0 + value * lam).rsqrt(), lam)
            closed = phi_from_shape(torch.tensor([value], dtype=torch.float64))
            self.assertLess(abs(float(direct) - float(closed)), 1.0e-9)


class SCETests(unittest.TestCase):
    def test_point_charge_constants(self):
        r"""``-(9/10)(4 pi/3)^{1/3}`` and exactly ``9/10`` per electron."""

        self.assertAlmostEqual(PC_COEFFICIENT, 1.4507927586, places=9)
        self.assertAlmostEqual(PC_PER_ELECTRON, 0.9, places=14)

    def test_wigner_calibration_reproduces_the_low_density_limit(self):
        for rs in (1.0, 5.0, 20.0):
            n = 3.0 / (4.0 * math.pi * rs**3)
            value = float(sce_energy_density(torch.tensor([n], dtype=torch.float64))) / n
            self.assertAlmostEqual(value, -WIGNER_PER_ELECTRON / rs, places=12)

    def test_sce_is_a_valid_lower_bound_on_lsda(self):
        r"""``E_xc >= W_infty`` follows from ``dW/dlambda <= 0``."""

        for rs in (0.1, 1.0, 10.0, 100.0):
            n = 3.0 / (4.0 * math.pi * rs**3)
            rho = torch.tensor([n], dtype=torch.float64)
            half = rho / 2.0
            self.assertGreaterEqual(
                float(spin_lda_xc_energy_density(half, half)),
                float(sce_energy_density(rho)),
                f"r_s = {rs}",
            )

    def test_sce_hole_is_physical_and_normalized(self):
        r"""``g_infty in [0,1]`` and ``4 pi int u^2 h du = -1``."""

        rho = torch.tensor([0.02, 0.5, 4.0], dtype=torch.float64)
        u = torch.linspace(0.0, 12.0, 40001, dtype=torch.float64)
        g = sce_pair_factor(rho, u)
        self.assertGreaterEqual(float(g.min()), -1.0e-12)
        self.assertLessEqual(float(g.max()), 1.0 + 1.0e-12)
        for index in range(rho.shape[0]):
            charge = 4.0 * math.pi * torch.trapz(u.pow(2) * (g[index] - 1.0) * rho[index], u)
            self.assertLess(abs(float(charge) + 1.0), 2.0e-4)

    def test_exact_two_electron_sce_orders_correctly(self):
        r"""``W_infty <= E_x`` for a two-electron density, and ``N`` is right."""

        for atomic_number in (1.0, 2.0):
            radius = torch.linspace(1.0e-6, 40.0 / atomic_number, 20001, dtype=torch.float64)
            rho = 2.0 * (atomic_number**3 / math.pi) * torch.exp(-2.0 * atomic_number * radius)
            self.assertAlmostEqual(
                float(cumulative_electron_number(radius, rho)[-1]), 2.0, places=5
            )
            w_infinity = float(exact_two_electron_sce(radius, rho))
            # exact exchange of a two-electron singlet is -U/2 = -(5Z/4)/2
            exchange = -0.5 * (5.0 * atomic_number / 4.0)
            self.assertLess(w_infinity, exchange)

    def test_the_hartree_energy_is_exact_on_logarithmic_grids(self):
        r"""``U[2 n_1s] = 5Z/4``, at second order on the grids atoms use.

        A uniform grid hid an off-by-one in the interval widths of the outer
        integral: measured 2.4e-3 Eh on 4000 logarithmic points, converging
        only at first order.
        """

        from attn_dft.sce import spherical_hartree_energy

        for atomic_number in (1.0, 2.0):
            errors = []
            for points in (4000, 16000):
                radius = torch.logspace(-6, math.log10(40.0 / atomic_number), points,
                                        dtype=torch.float64)
                rho = 2.0 * (atomic_number**3 / math.pi) * torch.exp(-2.0 * atomic_number * radius)
                errors.append(abs(float(spherical_hartree_energy(radius, rho))
                                  - 5.0 * atomic_number / 4.0))
            self.assertLess(errors[0], 2.0e-5 * atomic_number)
            # fourfold refinement: second order gives ~16x, first order ~4x
            self.assertGreater(errors[0] / errors[1], 10.0)

    def test_exact_two_electron_sce_does_not_depend_on_the_grid_type(self):
        uniform = torch.linspace(1.0e-6, 40.0, 40001, dtype=torch.float64)
        logarithmic = torch.logspace(-6, math.log10(40.0), 8000, dtype=torch.float64)
        values = []
        for radius in (uniform, logarithmic):
            rho = 2.0 / math.pi * torch.exp(-2.0 * radius)
            values.append(float(exact_two_electron_sce(radius, rho)))
        self.assertLess(abs(values[0] - values[1]), 2.0e-5)


class ExactConditionTests(unittest.TestCase):
    def test_one_electron_is_exact_for_every_parameter_value(self):
        r"""Both endpoints equal ``-E_H``, so ``E_xc = -E_H`` for any ``Phi``."""

        for atomic_number in (1.0, 2.0):
            case = _hydrogenic_inputs(atomic_number)
            target = -hydrogenic_hartree_energy(atomic_number)
            for seed in range(4):
                with torch.no_grad():
                    energy = float(_model(seed=seed)(**case).xc_energy)
                self.assertLess(abs(energy - target), 1.0e-9, f"Z={atomic_number} seed={seed}")

    def test_fractional_charge_linearity_is_exact(self):
        r"""``E_xc[f n_1s] = -f^2 U[n_1s]`` -- zero delocalization error.

        The curvature of ``E(N)`` between integers is the delocalization error
        that ruins barrier heights and charge-transfer energies.  Here it
        vanishes identically because exact exchange cancels ``U[fn]`` exactly
        for a rank-one density matrix, at every occupation.
        """

        occupations = (0.25, 0.5, 0.75, 1.0)
        hartree = hydrogenic_hartree_energy(1.0)
        for seed in range(3):
            model = _model(seed=seed)
            for occupation in occupations:
                case = _hydrogenic_inputs(1.0, occupation)
                with torch.no_grad():
                    energy = float(model(**case).xc_energy)
                self.assertLess(abs(energy + occupation**2 * hartree), 1.0e-9)

    def test_adiabatic_connection_bounds_hold_pointwise(self):
        r"""``w_infty <= e_xc <= w_0`` at every grid point, every parameter."""

        case = _hydrogenic_inputs(2.0)
        # perturb into a genuinely correlated regime by adding a partner spin
        case = dict(case)
        case["rho_down"] = 0.4 * case["rho_up"]
        case["grad_rho_down"] = 0.4 * case["grad_rho_up"]
        case["tau_down"] = 0.4 * case["tau_up"]
        for seed in range(4):
            with torch.no_grad():
                result = _model(seed=seed)(**case)
            self.assertGreaterEqual(float(result.lower_bound_residual.min()), -1.0e-12)
            self.assertGreaterEqual(float(result.upper_bound_residual.min()), -1.0e-12)
            self.assertTrue(torch.all(result.phi > 0.0))
            self.assertTrue(torch.all(result.phi < 1.0))

    def test_uniform_gas_limit_is_exact(self):
        n_grid = 64
        for rho_up, rho_down in ((0.0625, 0.0625), (0.05, 0.01), (2.0, 2.0)):
            up = torch.full((n_grid,), rho_up, dtype=torch.float64)
            down = torch.full((n_grid,), rho_down, dtype=torch.float64)
            prefactor = 0.3 * (6.0 * math.pi**2) ** (2.0 / 3.0)
            case = {
                "rho_up": up,
                "rho_down": down,
                "grad_rho_up": torch.zeros(n_grid, 3, dtype=torch.float64),
                "grad_rho_down": torch.zeros(n_grid, 3, dtype=torch.float64),
                "tau_up": prefactor * up.pow(5.0 / 3.0),
                "tau_down": prefactor * down.pow(5.0 / 3.0),
                "quadrature_weights": torch.full((n_grid,), 0.1, dtype=torch.float64),
                # for a uniform gas the exact-exchange energy density IS the
                # LDA exchange energy density, by definition of the LDA
                "exchange_energy_density": spin_lda_exchange_energy_density(up, down),
            }
            reference = float(
                (spin_lda_xc_energy_density(up, down) * case["quadrature_weights"]).sum()
            )
            for seed in range(3):
                with torch.no_grad():
                    energy = float(_model(seed=seed)(**case).xc_energy)
                self.assertLess(abs(energy - reference), 1.0e-10 * max(1.0, abs(reference)))

    def test_spin_label_symmetry_is_exact(self):
        case = _hydrogenic_inputs(1.5)
        case = dict(case)
        case["rho_down"] = 0.3 * case["rho_up"]
        case["grad_rho_down"] = 0.3 * case["grad_rho_up"]
        case["tau_down"] = 0.3 * case["tau_up"]
        swapped = dict(case)
        swapped["rho_up"], swapped["rho_down"] = case["rho_down"], case["rho_up"]
        swapped["grad_rho_up"], swapped["grad_rho_down"] = (
            case["grad_rho_down"], case["grad_rho_up"],
        )
        swapped["tau_up"], swapped["tau_down"] = case["tau_down"], case["tau_up"]
        model = _model(seed=5)
        with torch.no_grad():
            self.assertLess(
                abs(float(model(**case).xc_energy) - float(model(**swapped).xc_energy)),
                1.0e-12,
            )

    def test_size_consistency_is_exact(self):
        case = _hydrogenic_inputs(1.0, n_radial=32)
        model = _model(seed=3)
        combined = {
            key: torch.cat([value, value]) if value.ndim >= 1 else value
            for key, value in case.items()
        }
        with torch.no_grad():
            single = float(model(**case).xc_energy)
            double = float(model(**combined).xc_energy)
        self.assertLess(abs(double - 2.0 * single), 1.0e-10)


class IndicatorTests(unittest.TestCase):
    def test_one_electron_indicator_separates_the_three_regimes(self):
        r"""Needs ``alpha = 0`` *and* ``|zeta| = 1``.

        A two-electron singlet has ``alpha = 0`` but ``zeta = 0``; a
        spin-polarized many-electron region has ``|zeta| = 1`` but
        ``alpha != 0``.  Only a genuine one-electron region has both.
        """

        def indicator(alpha, zeta):
            return float(
                one_electron_indicator(
                    {
                        "alpha": torch.tensor([alpha], dtype=torch.float64),
                        "zeta": torch.tensor([zeta], dtype=torch.float64),
                    }
                )
            )

        self.assertGreater(indicator(0.0, 1.0), 0.99)      # one electron
        self.assertLess(indicator(0.0, 0.0), 1.0e-4)       # two-electron singlet
        self.assertLess(indicator(1.0, 1.0), 1.0e-4)       # polarized many-electron


class VacuumTests(unittest.TestCase):
    def test_energy_density_vanishes_in_vacuum(self):
        case = _hydrogenic_inputs(1.0, n_radial=48)
        empty = case["rho_up"] <= 0.0
        if not bool(empty.any()):
            self.skipTest("no exactly-zero density points on this grid")
        for seed in range(3):
            with torch.no_grad():
                density = _model(seed=seed)(**case).xc_energy_density
            leaked = float(
                (density[empty] * case["quadrature_weights"][empty]).abs().sum()
            )
            self.assertLess(leaked, 1.0e-12, f"seed {seed}: {leaked} Eh leaked")


class CurvatureTests(unittest.TestCase):
    def test_curvature_helper_detects_a_straight_line(self):
        occupations = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
        straight = -0.5 * occupations
        self.assertLess(float(fractional_charge_curvature(straight, occupations).abs().max()), 1.0e-14)
        convex = -0.5 * occupations + 0.1 * occupations.pow(2)
        self.assertGreater(float(fractional_charge_curvature(convex, occupations).abs().max()), 1.0e-3)

    def test_fractional_charge_cases_carry_the_right_targets(self):
        cases = fractional_charge_cases(atomic_numbers=(1.0, 2.0), occupations=(0.5, 1.0), n_radial=24)
        self.assertEqual(len(cases), 4)
        for case in cases:
            atomic_number = case.metadata["atomic_number"]
            occupation = case.metadata["occupation"]
            expected = -(occupation**2) * hydrogenic_hartree_energy(atomic_number)
            self.assertAlmostEqual(float(case.target_xc_energy), expected, places=12)
            electrons = float((case.inputs["rho_up"] * case.inputs["quadrature_weights"]).sum())
            # the n_radial = 24 grid integrates to ~3e-8; the target itself is exact
            self.assertAlmostEqual(electrons, occupation, places=6)


if __name__ == "__main__":
    unittest.main()
