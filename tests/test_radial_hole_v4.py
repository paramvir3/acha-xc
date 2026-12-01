"""Exact-condition tests for ACHA-XC v4 (local radial hole).

Every test here is written so that it fails if a constraint is satisfied only
approximately or only at initialization.  Parameters are randomized to a large
scale, because the point of v4 is that these properties hold for *every*
parameter value, not merely for the trained or freshly initialized model.
"""

import math
import unittest

import torch

from attn_dft import ACHARadialHoleFunctional
from attn_dft.energy import spin_lda_exchange_energy_density, spin_lda_xc_energy_density
from attn_dft.radial_hole import (
    LIEB_OXFORD_FACTOR,
    fermi_hole_shape_factor,
    make_radial_hole_basis,
    project_onto_affine_constraints,
    project_onto_constraint_null_space,
    smooth_lieb_oxford_bound,
)
from attn_dft.stages import size_consistency_error, uniform_gas_cell

TAU_UNIFORM = 0.3 * (6.0 * math.pi**2) ** (2.0 / 3.0)


def _model(seed: int = 0, scale: float = 1.5, **kwargs) -> ACHARadialHoleFunctional:
    """A model with deliberately large random parameters."""

    model = ACHARadialHoleFunctional(
        hidden_dim=24, num_layers=2, nonlocal_mode=kwargs.pop("nonlocal_mode", "local"),
        use_dispersion=False, **kwargs
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).double() * scale)
    return model


def _density(n_grid: int = 60, seed: int = 3, n_up: float = 3.0, n_down: float = 2.0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    weights = torch.rand(n_grid, generator=generator, dtype=torch.float64) * 0.3 + 0.1
    rho_up = torch.rand(n_grid, generator=generator, dtype=torch.float64) + 0.3
    rho_down = torch.rand(n_grid, generator=generator, dtype=torch.float64) + 0.3
    return {
        "rho_up": n_up * rho_up / (weights * rho_up).sum(),
        "rho_down": n_down * rho_down / (weights * rho_down).sum(),
        "grad_rho_up": torch.randn(n_grid, 3, generator=generator, dtype=torch.float64) * 0.3,
        "grad_rho_down": torch.randn(n_grid, 3, generator=generator, dtype=torch.float64) * 0.3,
        "tau_up": torch.rand(n_grid, generator=generator, dtype=torch.float64) + 0.4,
        "tau_down": torch.rand(n_grid, generator=generator, dtype=torch.float64) + 0.4,
        "grid_positions": torch.randn(n_grid, 3, generator=generator, dtype=torch.float64) * 0.9,
        "quadrature_weights": weights,
    }


class RadialBasisTests(unittest.TestCase):
    @staticmethod
    def _numerical_moments(cutoff: float = 240.0, n_points: int = 4_000_001):
        r"""Brute-force basis moments plus the analytic Fermi oscillatory tail.

        Every family except ``fermi`` decays exponentially and is captured to
        machine precision.  The Fermi shape decays only algebraically,
        ``s_F(x) -> 9\cos^2 x/(6\pi^2 x^4)``, so the truncated integrals miss

            charge tail  = 4\pi \int_X^\infty x^2 s_F dx = 3/(\pi X),
            energy tail  = 4\pi \int_X^\infty x   s_F dx = 3/(2\pi X^2),

        using ``<cos^2> = 1/2``.  Adding those closed-form tails tests both the
        tabulated moments and the asymptotic form of the Fermi hole.
        """

        # Request float64 explicitly: the basis otherwise follows the global
        # default dtype so that a module's buffers match its parameters, and
        # these analytic moments are checked to 1e-9.
        basis = make_radial_hole_basis(dtype=torch.float64)
        x = torch.linspace(1.0e-9, cutoff, n_points, dtype=torch.float64)
        values = basis.evaluate(x)
        charge = 4.0 * math.pi * torch.trapz(x.pow(2).unsqueeze(-1) * values, x, dim=0)
        energy = 4.0 * math.pi * torch.trapz(x.unsqueeze(-1) * values, x, dim=0)
        is_fermi = torch.tensor(
            [kind == "fermi" for kind in basis.kinds], dtype=torch.float64
        )
        charge = charge + is_fermi * (3.0 / (math.pi * cutoff))
        energy = energy + is_fermi * (3.0 / (2.0 * math.pi * cutoff**2))
        return basis, charge, energy

    def test_every_basis_function_carries_unit_charge(self):
        """``4 pi int x^2 B_k dx = 1`` is what makes the charge rule ``sum C = -1``."""

        _basis, charge, _energy = self._numerical_moments()
        self.assertLess(float((charge - 1.0).abs().max()), 1.0e-5)

    def test_energy_and_boundary_moments_match_the_analytic_values(self):
        basis, _charge, energy = self._numerical_moments()
        self.assertLess(float((energy - basis.energy_moment).abs().max()), 1.0e-5)
        small = torch.tensor([0.0, 1.0e-6], dtype=torch.float64)
        at_origin = basis.evaluate(small)
        self.assertLess(float((at_origin[0] - basis.on_top).abs().max()), 1.0e-9)
        slope = (at_origin[1] - at_origin[0]) / 1.0e-6
        self.assertLess(float((slope - basis.on_top_slope).abs().max()), 1.0e-3)

    def test_fermi_shape_factor_series_is_stable_where_the_closed_form_is_not(self):
        r"""``3(\sin x - x\cos x)/x^3`` loses all precision as ``x -> 0``."""

        moderate = torch.tensor([0.01, 0.5, 3.0, 17.0], dtype=torch.float64)
        closed = 3.0 * (torch.sin(moderate) - moderate * torch.cos(moderate)) / moderate.pow(3)
        self.assertLess(float((fermi_hole_shape_factor(moderate) - closed).abs().max()), 1.0e-11)
        # Near the origin the series must reproduce 1 - x^2/10 + x^4/280 while
        # the closed form suffers catastrophic cancellation.
        tiny = torch.tensor([1.0e-5, 1.0e-4, 9.0e-4], dtype=torch.float64)
        series = 1.0 - tiny.pow(2) / 10.0 + tiny.pow(4) / 280.0
        self.assertLess(float((fermi_hole_shape_factor(tiny) - series).abs().max()), 1.0e-15)
        self.assertAlmostEqual(float(fermi_hole_shape_factor(torch.zeros(1))), 1.0, places=15)


class ProjectionTests(unittest.TestCase):
    def test_affine_projection_is_exact_and_minimum_norm(self):
        torch.manual_seed(0)
        constraint = torch.randn(7, 2, 5, dtype=torch.float64)
        target = torch.randn(7, 2, dtype=torch.float64)
        raw = torch.randn(7, 5, dtype=torch.float64)
        projected = project_onto_affine_constraints(raw, constraint, target)
        residual = torch.einsum("brk,bk->br", constraint, projected) - target
        self.assertLess(float(residual.abs().max()) / float(target.abs().max()), 1.0e-11)
        # the correction must lie in the row space, i.e. be orthogonal to the
        # null space, which is the minimum-norm property
        correction = projected - raw
        null = project_onto_constraint_null_space(torch.randn(7, 5, dtype=torch.float64), constraint)
        overlap = (correction * null).sum(dim=-1).abs().max()
        scale = correction.norm(dim=-1).max() * null.norm(dim=-1).max()
        self.assertLess(float(overlap / scale), 1.0e-12)

    def test_null_space_projection_preserves_every_constraint(self):
        torch.manual_seed(1)
        constraint = torch.randn(4, 2, 6, dtype=torch.float64)
        vectors = torch.randn(4, 6, dtype=torch.float64) * 10.0
        projected = project_onto_constraint_null_space(vectors, constraint)
        residual = torch.einsum("brk,bk->br", constraint, projected).abs().max()
        self.assertLess(float(residual) / float(vectors.abs().max()), 1.0e-11)


class ExactConditionTests(unittest.TestCase):
    def test_uniform_gas_limit_is_exact_for_every_parameter_value(self):
        """``G(s, alpha) = 0`` must give LSDA identically, not approximately."""

        for rho_up, rho_down in ((0.0625, 0.0625), (0.05, 0.01), (2.0, 2.0), (0.002, 0.002)):
            cell = uniform_gas_cell(rho_up, rho_down, n_side=4)
            reference = float(
                (
                    spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                    * cell["quadrature_weights"]
                ).sum()
            )
            for seed in range(3):
                with torch.no_grad():
                    energy = float(_model(seed=seed)(**cell).total_xc_energy)
                self.assertLess(abs(energy - reference), 1.0e-10 * max(1.0, abs(reference)))

    def test_size_consistency_is_exact(self):
        """v3 fails this by ~650 kcal/mol; a local hole cannot."""

        for mode in ("local", "attf"):
            model = _model(nonlocal_mode=mode)
            fragment_a = _density(n_grid=40, seed=1, n_up=2.0, n_down=2.0)
            fragment_b = _density(n_grid=40, seed=2, n_up=1.0, n_down=1.0)
            if mode == "attf":
                fragment_a["atom_positions"] = torch.zeros(1, 3, dtype=torch.float64)
                fragment_b["atom_positions"] = torch.zeros(1, 3, dtype=torch.float64)
            for separation in (50.0, 5000.0):
                error = size_consistency_error(model, fragment_a, fragment_b, separation)
                self.assertLess(abs(error), 1.0e-10, f"mode={mode} R={separation}")

    def test_hole_charge_pauli_on_top_and_cusp_hold_pointwise(self):
        case = _density(n_grid=80, seed=7)
        for seed in range(3):
            model = _model(seed=seed)
            with torch.no_grad():
                result = model.transport(
                    rho_up=case["rho_up"], rho_down=case["rho_down"],
                    grad_rho_up=case["grad_rho_up"], grad_rho_down=case["grad_rho_down"],
                    tau_up=case["tau_up"], tau_down=case["tau_down"],
                    quadrature_weights=case["quadrature_weights"],
                )
            charge = result.hole_charge  # [N, 4] ordered uu, dd, ud, du
            self.assertLess(float((charge[:, :2] + 1.0).abs().max()), 1.0e-10)
            self.assertLess(float(charge[:, 2:].abs().max()), 1.0e-10)
            on_top_target = -torch.stack([case["rho_up"], case["rho_down"]], dim=-1)
            self.assertLess(float((result.same_spin_on_top - on_top_target).abs().max()), 1.0e-9)
            self.assertLess(float(result.cusp_residual.abs().max()), 1.0e-8)

    def test_exchange_obeys_uniform_coordinate_scaling_exactly(self):
        r"""``E_x[n_gamma] = gamma E_x[n]`` for ``n_gamma(r) = gamma^3 n(gamma r)``."""

        model = _model(seed=3, exchange_only=True, enforce_lieb_oxford=False)
        case = _density(n_grid=60, seed=11)
        with torch.no_grad():
            reference = float(model(**case).total_xc_energy)
        for gamma in (1.3, 2.0, 3.7):
            scaled = {
                "rho_up": gamma**3 * case["rho_up"],
                "rho_down": gamma**3 * case["rho_down"],
                "grad_rho_up": gamma**4 * case["grad_rho_up"],
                "grad_rho_down": gamma**4 * case["grad_rho_down"],
                "tau_up": gamma**5 * case["tau_up"],
                "tau_down": gamma**5 * case["tau_down"],
                "grid_positions": case["grid_positions"] / gamma,
                "quadrature_weights": case["quadrature_weights"] / gamma**3,
            }
            with torch.no_grad():
                energy = float(model(**scaled).total_xc_energy)
            self.assertLess(abs(energy - gamma * reference), 1.0e-10 * abs(gamma * reference))

    def test_exchange_only_baseline_is_slater_exchange(self):
        """With the gate switched off the exchange anchor must be exactly Slater."""

        cell = uniform_gas_cell(0.0625, 0.0625, n_side=4)
        model = _model(seed=5, exchange_only=True, enforce_lieb_oxford=False)
        reference = float(
            (
                spin_lda_exchange_energy_density(cell["rho_up"], cell["rho_down"])
                * cell["quadrature_weights"]
            ).sum()
        )
        with torch.no_grad():
            energy = float(model(**cell).total_xc_energy)
        self.assertLess(abs(energy - reference), 1.0e-10 * abs(reference))

    def test_spin_label_symmetry_is_exact(self):
        case = _density(n_grid=50, seed=5, n_up=3.0, n_down=1.0)
        swapped = dict(case)
        swapped["rho_up"], swapped["rho_down"] = case["rho_down"], case["rho_up"]
        swapped["grad_rho_up"], swapped["grad_rho_down"] = (
            case["grad_rho_down"], case["grad_rho_up"],
        )
        swapped["tau_up"], swapped["tau_down"] = case["tau_down"], case["tau_up"]
        model = _model(seed=9)
        with torch.no_grad():
            self.assertLess(
                abs(float(model(**case).total_xc_energy) - float(model(**swapped).total_xc_energy)),
                1.0e-12,
            )

    def test_lieb_oxford_bound_is_enforced_and_is_c1(self):
        rho = torch.logspace(-4, 2, 60, dtype=torch.float64)
        lda = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0) * rho.pow(4.0 / 3.0)
        for factor in (0.5, 1.5, 3.0, 20.0):
            bounded = smooth_lieb_oxford_bound(factor * lda, rho)
            enhancement = bounded / lda
            self.assertLess(float(enhancement.max()), LIEB_OXFORD_FACTOR + 1.0e-12)
        # identity below the onset
        gentle = 1.2 * lda
        self.assertLess(float((smooth_lieb_oxford_bound(gentle, rho) - gentle).abs().max()), 1.0e-14)
        # continuity of value and slope at the join
        onset, eps = 1.8, 1.0e-6
        below = smooth_lieb_oxford_bound((onset - eps) * lda, rho)
        above = smooth_lieb_oxford_bound((onset + eps) * lda, rho)
        at = smooth_lieb_oxford_bound(onset * lda, rho)
        self.assertLess(float((below - at).abs().max()), 1.0e-5 * float(lda.abs().max()))
        derivative = (above - below) / (2.0 * eps * lda)
        self.assertLess(float((derivative - 1.0).abs().max()), 1.0e-4)


class DtypeTests(unittest.TestCase):
    def test_module_dtype_is_internally_consistent(self):
        """Buffers must follow the module dtype, not a hard-coded float64.

        The radial-basis moments are registered buffers.  If they are built in
        float64 while the parameters follow a float32 default, the first
        contraction fails and neither ``.float()`` nor ``.double()`` can repair
        the mismatch afterwards.
        """

        original = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                model = ACHARadialHoleFunctional(
                    hidden_dim=8, num_layers=1, nonlocal_mode="local", use_dispersion=False
                )
                self.assertEqual(next(model.parameters()).dtype, dtype)
                self.assertEqual(model.transport.basis_energy_moment.dtype, dtype)
                self.assertEqual(model.transport.lambda_nodes.dtype, dtype)
                n = 16
                out = model(
                    rho_up=torch.rand(n) + 0.2, rho_down=torch.rand(n) + 0.2,
                    grad_rho_up=torch.randn(n, 3) * 0.05,
                    grad_rho_down=torch.randn(n, 3) * 0.05,
                    tau_up=torch.rand(n) + 0.1, tau_down=torch.rand(n) + 0.1,
                    grid_positions=torch.randn(n, 3),
                    quadrature_weights=torch.rand(n) * 0.1 + 0.05,
                )
                self.assertTrue(torch.isfinite(out.total_xc_energy))
        finally:
            torch.set_default_dtype(original)


class VacuumBehaviourTests(unittest.TestCase):
    """Regression tests for the ``eps``-floor artefact in the LSDA reference."""

    def test_lsda_energy_density_vanishes_in_vacuum(self):
        rho = torch.tensor([0.0, 1.0e-40, 1.0e-25, 1.0e-12, 1.0], dtype=torch.float64)
        zero = torch.zeros_like(rho)
        exchange = spin_lda_exchange_energy_density(rho, zero)
        total = spin_lda_xc_energy_density(rho, zero)
        self.assertEqual(float(exchange[0]), 0.0)
        self.assertEqual(float(total[0]), 0.0)
        self.assertEqual(float(exchange[1]), 0.0)
        # continuity: the energy density must track n^{4/3} once above the floor
        self.assertLess(abs(float(exchange[3]) / float(exchange[4]) - 1.0e-16), 1.0e-18)

    def test_large_vacuum_cells_contribute_nothing(self):
        r"""A tail cell with ``w ~ 10^{10}`` bohr^3 must not inject energy.

        Clamping ``n`` from below by ``eps = 1e-7`` used to give
        ``e_x -> -C eps^{4/3}`` in empty space; on an unbounded radial grid that
        produced ``-154`` Ha for a hydrogen atom instead of ``-0.29``.
        """

        rho = torch.tensor([1.0, 0.0], dtype=torch.float64)
        weights = torch.tensor([1.0, 1.0e10], dtype=torch.float64)
        density = spin_lda_xc_energy_density(rho, torch.zeros_like(rho))
        self.assertLess(abs(float((density * weights)[1])), 1.0e-30)

    def test_vacuum_gradients_are_finite(self):
        rho = torch.tensor([0.0, 1.0e-40, 0.5], dtype=torch.float64, requires_grad=True)
        spin_lda_xc_energy_density(rho, torch.zeros_like(rho)).sum().backward()
        self.assertTrue(torch.all(torch.isfinite(rho.grad)))


class ForwardBehaviourTests(unittest.TestCase):
    def test_gradients_are_finite_through_every_projection(self):
        case = _density(n_grid=40, seed=13)
        model = _model(seed=2, scale=0.5, nonlocal_mode="attf")
        case["atom_positions"] = torch.zeros(1, 3, dtype=torch.float64)
        for key in ("rho_up", "grad_rho_up", "tau_up"):
            case[key] = case[key].clone().requires_grad_(True)
        model(**case).total_xc_energy.backward()
        for key in ("rho_up", "grad_rho_up", "tau_up"):
            self.assertTrue(torch.all(torch.isfinite(case[key].grad)), key)
            self.assertGreater(float(case[key].grad.abs().max()), 0.0, key)

    def test_energy_is_independent_of_grid_ordering(self):
        """A pointwise functional must not depend on how the grid is listed."""

        case = _density(n_grid=45, seed=17)
        permutation = torch.randperm(45, generator=torch.Generator().manual_seed(4))
        shuffled = {
            key: value[permutation] if value.shape[0] == 45 else value
            for key, value in case.items()
        }
        model = _model(seed=6)
        with torch.no_grad():
            self.assertLess(
                abs(
                    float(model(**case).total_xc_energy)
                    - float(model(**shuffled).total_xc_energy)
                ),
                1.0e-12,
            )

    def test_grid_refinement_leaves_the_energy_unchanged(self):
        """Splitting every cell in two must not change a quadrature integral."""

        case = _density(n_grid=30, seed=19)
        model = _model(seed=8)
        doubled = {}
        for key, value in case.items():
            if key == "quadrature_weights":
                doubled[key] = torch.cat([0.5 * value, 0.5 * value])
            else:
                doubled[key] = torch.cat([value, value])
        with torch.no_grad():
            self.assertLess(
                abs(
                    float(model(**case).total_xc_energy)
                    - float(model(**doubled).total_xc_energy)
                ),
                1.0e-12,
            )


if __name__ == "__main__":
    unittest.main()


class PositivityTests(unittest.TestCase):
    """The pair density must be non-negative -- that is its definition."""

    def _hole(self, model, case):
        return model.transport(**{k: v for k, v in case.items() if k != "grid_positions"})

    def test_pair_density_is_non_negative_for_any_parameters(self):
        r"""``g^{\sigma\sigma'}(r,u) >= 0`` for every ``u``, every ``theta``.

        Before the positivity projection the *pretrained* model reached
        ``g = -13`` and randomized parameters reached ``g = -271``.
        """

        case = _density(n_grid=60, seed=3)
        for seed in range(6):
            with torch.no_grad():
                result = self._hole(_model(seed=seed, scale=2.0), case)
            self.assertGreaterEqual(float(result.min_pair_factor.min()), -1.0e-9, f"seed {seed}")

    def test_opposite_spin_on_top_lies_in_the_unit_interval(self):
        r"""``0 <= \bar g^{\uparrow\downarrow}(r,0) <= 1``.

        Every ``g_\lambda(0)`` along the adiabatic connection lies in ``[0,1]``:
        it is one at ``lambda = 0`` and correlation only depletes it.  The
        coupling-constant average therefore lies in ``[0,1]`` too.
        """

        case = _density(n_grid=60, seed=5)
        for seed in range(4):
            with torch.no_grad():
                result = self._hole(_model(seed=seed, scale=2.0), case)
            factor = result.opposite_spin_pair_factor
            self.assertGreaterEqual(float(factor.min()), -1.0e-9)
            self.assertLessEqual(float(factor.max()), 1.0 + 1.0e-9)

    def test_same_spin_prior_is_feasible_for_random_parameters(self):
        r"""The pair factor stays non-negative at the nodes for random parameters.

        The same-spin prior is the Fermi hole ``1 - f(k_F u)^2`` (``\ell = 1``),
        in ``[0, 1]`` by construction; the dense-grid check is in
        ``test_hole_constraints``.
        """

        case = _density(n_grid=40, seed=11)
        for seed in range(4):
            model = _model(seed=seed, scale=2.0)
            with torch.no_grad():
                result = self._hole(model, case)
            scale = result.hole_scale
            self.assertTrue(torch.all(scale > 0.0))
            self.assertGreaterEqual(float(result.min_pair_factor.min()), -1.0e-9)

    def test_energy_density_is_non_positive(self):
        """The exchange hole is non-positive, so ``e_xc <= 0`` pointwise."""

        case = _density(n_grid=50, seed=7)
        for seed in range(6):
            with torch.no_grad():
                energy = _model(seed=seed, scale=2.0)(**case).energy_density
            self.assertLessEqual(float(energy.max()), 1.0e-12, f"seed {seed}")

    def test_opposite_spin_scale_stays_finite_at_full_polarization(self):
        r"""``\lambda_{\rm os}`` uses the *total* Fermi wavevector.

        With ``\lambda \sim 1/k_{F\sigma}`` the cusp target ``\kappa n\lambda^4``
        diverges as one spin channel empties; the coefficients reached ``4e4``
        at ``n_\downarrow = 10^{-10}``, poisoning ``dE/dn_\sigma`` in exactly the
        spin-polarized systems the functional has to handle.
        """

        n_grid = 24
        model = _model(seed=7, scale=1.0)
        base = {
            "grad_rho_up": torch.randn(n_grid, 3, dtype=torch.float64) * 0.2,
            "grad_rho_down": torch.zeros(n_grid, 3, dtype=torch.float64),
            "tau_up": torch.rand(n_grid, dtype=torch.float64) + 0.4,
            "quadrature_weights": torch.full((n_grid,), 0.2, dtype=torch.float64),
            "rho_up": torch.rand(n_grid, dtype=torch.float64) + 0.5,
        }
        previous = None
        for minority in (1.0e-1, 1.0e-4, 1.0e-8, 0.0):
            case = dict(
                base,
                rho_down=torch.full((n_grid,), minority, dtype=torch.float64),
                tau_down=torch.full((n_grid,), minority ** (5.0 / 3.0), dtype=torch.float64),
            )
            with torch.no_grad():
                result = model.transport(**case)
            # the opposite-spin channel is the one that diverged; the same-spin
            # deviations are bounded by construction (deviation_scale / peak)
            self.assertLess(float(result.coefficients[:, 2].abs().max()), 10.0)
            self.assertLess(float(result.coefficients.abs().max()), 100.0)
            self.assertTrue(torch.all(torch.isfinite(result.hole_scale)))
            if previous is not None:
                self.assertLess(abs(float(result.hole_scale[:, 2].max()) - previous), 1.0)
            previous = float(result.hole_scale[:, 2].max())


class PairSymmetryTests(unittest.TestCase):
    def test_a_single_opposite_spin_channel_makes_pair_symmetry_exact(self):
        r"""``P^{\sigma\sigma'}(r,r') = P^{\sigma'\sigma}(r',r)``.

        The local spherically-averaged pair factor is identical for the two spin
        orders because the partner density cancels against the ``chi``
        prefactor, so one channel represents both exactly.  Carrying two
        independent channels, as an earlier version did, left the symmetry
        unchecked.
        """

        case = _density(n_grid=40, seed=13)
        with torch.no_grad():
            result = _model(seed=2).transport(
                **{k: v for k, v in case.items() if k != "grid_positions"}
            )
        # three channels only: uu, dd, os
        self.assertEqual(result.coefficients.shape[-2], 3)


class VacuumLeakRegressionTests(unittest.TestCase):
    r"""Vacuum cells must contribute exactly nothing to the energy.

    This is the third time an ``eps`` floor has leaked into an empty cell, and
    it is invisible on a normal molecular grid: the artefact is a *constant*
    energy density of order ``1e-11``, which only matters when multiplied by the
    enormous cell volumes of an unbounded radial grid.  On a hydrogenic grid
    with tail weights up to ``1e11 a_0^3`` it was worth ``-19`` Ha and it
    corrupted both the training signal and the reported accuracy.
    """

    def test_lieb_oxford_cap_vanishes_in_vacuum(self):
        from attn_dft.radial_hole import smooth_lieb_oxford_bound

        rho = torch.tensor([0.0, 1.0e-40, 1.0e-12, 1.0], dtype=torch.float64)
        for energy in (torch.zeros_like(rho), -0.5 * rho, torch.full_like(rho, -1.0e-11)):
            capped = smooth_lieb_oxford_bound(energy, rho)
            self.assertEqual(float(capped[0]), 0.0)
            self.assertEqual(float(capped[1]), 0.0)

    def test_energy_density_vanishes_where_the_density_does(self):
        case = _density(n_grid=40, seed=3)
        case["rho_up"] = case["rho_up"].clone()
        case["rho_down"] = case["rho_down"].clone()
        empty = torch.zeros(12, dtype=torch.bool)
        case["rho_up"][:12] = 0.0
        case["rho_down"][:12] = 0.0
        case["grad_rho_up"][:12] = 0.0
        case["grad_rho_down"][:12] = 0.0
        case["tau_up"][:12] = 0.0
        case["tau_down"][:12] = 0.0
        # tail cells of an unbounded radial grid are enormous
        case["quadrature_weights"] = case["quadrature_weights"].clone()
        case["quadrature_weights"][:12] = 1.0e11
        for seed in range(3):
            with torch.no_grad():
                out = _model(seed=seed, scale=2.0)(**case)
            leaked = float((out.energy_density[:12] * case["quadrature_weights"][:12]).abs().sum())
            self.assertLess(leaked, 1.0e-12, f"seed {seed}: {leaked} Eh leaked from vacuum")

    def test_hydrogenic_energy_is_grid_independent(self):
        """The same density on two radial grids must give the same energy."""

        from attn_dft.stages import hydrogenic_one_electron_density

        model = _model(seed=1, scale=0.5)
        energies = []
        for n_radial in (32, 64):
            case = hydrogenic_one_electron_density(1.0, n_radial=n_radial)
            with torch.no_grad():
                energies.append(float(model(**case).total_xc_energy))
        self.assertLess(abs(energies[0] - energies[1]), 1.0e-6)
