r"""The semilocal adiabatic-connection functional.

These tests pin down exactly what survives when the :math:`\lambda\to0`
endpoint is the model's own exchange hole instead of Fock exchange, and --
just as importantly -- what does not.
"""

import math
import unittest

import torch

from attn_dft.ac_interpolation import SemilocalACFunctional
from attn_dft.conditions import fractional_charge_cases, hydrogenic_hartree_energy
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.stages import hydrogenic_one_electron_density, uniform_gas_cell


def _uniform_cell(rs: float, zeta: float, n_side: int = 5) -> dict:
    rho = 3.0 / (4.0 * math.pi * rs**3)
    return uniform_gas_cell(rho * (1.0 + zeta) / 2.0, rho * (1.0 - zeta) / 2.0, n_side=n_side)


def _randomized(seed: int) -> SemilocalACFunctional:
    """A model with deliberately large random parameters.

    Structural conditions must hold for *any* parameters, not merely for the
    small values near initialization, so every exactness test below is run on
    parameters drawn from ``N(0, 1.5^2)``.
    """

    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
    ).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).double() * 1.5)
    return model


class SemilocalACTests(unittest.TestCase):
    def test_one_electron_energy_is_structural(self):
        r"""``E_xc[n_1s^Z] = -5Z/16`` for every parameter draw.

        Two independent mechanisms enforce this.  The indicator
        :math:`\theta_1\to1` collapses ``w_inf_eff`` onto ``w_0``, so the span
        of the interpolation closes and :math:`\Phi` becomes irrelevant; and
        ``w_0`` is itself the calibrated exchange hole, which is exact here.
        """

        for atomic_number in (1.0, 2.0, 4.0):
            case = hydrogenic_one_electron_density(atomic_number, n_radial=48)
            exact = -5.0 * atomic_number / 16.0
            errors = []
            with torch.no_grad():
                for seed in range(4):
                    errors.append(abs(float(_randomized(seed)(**case).xc_energy) - exact))
            # accurate to the radial quadrature, and identical across draws
            self.assertLess(max(errors), 2.5e-4 * atomic_number)
            self.assertLess(max(errors) - min(errors), 1.0e-6)

    def test_uniform_gas_limit_is_exact(self):
        """The interpolation is anchored so that a uniform density gives LSDA."""

        with torch.no_grad():
            for rs in (1.0, 2.0, 5.0):
                for zeta in (0.0, 1.0):
                    case = _uniform_cell(rs, zeta)
                    reference = float(
                        torch.sum(
                            spin_lda_xc_energy_density(case["rho_up"], case["rho_down"])
                            * case["quadrature_weights"]
                        )
                    )
                    for seed in range(3):
                        energy = float(_randomized(seed)(**case).xc_energy)
                        self.assertAlmostEqual(energy, reference, places=12)

    def test_adiabatic_connection_bounds_hold_pointwise(self):
        r""":math:`w_\infty^{\rm eff}\le e_{\rm xc}\le w_0` at every grid point.

        The lower bound is the rigorous strong-coupling bound -- the
        density-resolved form of Lieb--Oxford -- and holds because
        :math:`\partial W_\lambda/\partial\lambda\le0`.  Both follow from
        :math:`\Phi\in(0,1)` alone, so no amount of training can break them.
        """

        cases = [
            hydrogenic_one_electron_density(1.0, n_radial=48),
            hydrogenic_one_electron_density(3.0, n_radial=48),
            _uniform_cell(2.0, 0.3),
            _uniform_cell(6.0, 0.0),
            _uniform_cell(0.5, 1.0),
        ]
        with torch.no_grad():
            for seed in range(4):
                model = _randomized(seed)
                for case in cases:
                    result = model(**case)
                    self.assertGreaterEqual(float(result.lower_bound_residual.min()), -1.0e-14)
                    self.assertGreaterEqual(float(result.upper_bound_residual.min()), -1.0e-14)
                    self.assertGreaterEqual(float(result.phi.min()), 0.0)
                    self.assertLessEqual(float(result.phi.max()), 1.0)

    def test_exchange_endpoint_obeys_uniform_scaling(self):
        r"""``E_x[n_gamma] = gamma E_x[n]`` for ``n_gamma(r) = gamma^3 n(gamma r)``.

        A hydrogenic 1s density scales exactly this way under ``Z -> gamma Z``,
        so the atomic-number sequence is a uniform-scaling sequence.
        """

        model = _randomized(0)
        base = hydrogenic_one_electron_density(1.0, n_radial=48)
        with torch.no_grad():
            reference = float(
                torch.sum(model(**base).exchange_energy_density * base["quadrature_weights"])
            )
            for gamma in (2.0, 4.0):
                case = hydrogenic_one_electron_density(gamma, n_radial=48)
                scaled = float(
                    torch.sum(model(**case).exchange_energy_density * case["quadrature_weights"])
                )
                # limited by the radial quadrature, not by the functional
                self.assertLess(abs(scaled / (gamma * reference) - 1.0), 2.0e-5)

    def test_size_consistency_is_exact(self):
        """Two non-interacting replicas give exactly twice the energy."""

        model = _randomized(1)
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        doubled = {key: torch.cat([value, value], dim=0) for key, value in case.items()}
        with torch.no_grad():
            single = float(model(**case).xc_energy)
            pair = float(model(**doubled).xc_energy)
        self.assertLess(abs(pair - 2.0 * single), 1.0e-12)

    def test_fractional_charge_error_is_the_documented_semilocal_limit(self):
        r"""The delocalization error follows ``f^{4/3}``, not ``f^2``.

        This test asserts a *failure*, deliberately.  Piecewise linearity of
        ``E(N)`` requires ``E_xc[f n_1s] = -f^2 U[n_1s]``, but every functional
        built from ``n^{4/3}`` gives ``-f^{4/3} U[n_1s]`` because
        ``e_x^Slater[f n] = f^{4/3} e_x^Slater[n]``.  The exact requirement
        involves ``U[f n] = f^2 U[n]``, a *nonlocal* quantity that no semilocal
        form can track.

        Pinning the observed behaviour to ``f^{4/3}`` documents the cost of
        dropping exact exchange, and would catch any future change that
        silently altered the exchange scaling.
        """

        model = _randomized(0)
        hartree = hydrogenic_hartree_energy(1.0)
        worst = 0.0
        with torch.no_grad():
            for case in fractional_charge_cases(
                atomic_numbers=(1.0,), occupations=(0.25, 0.5, 0.75, 1.0), n_radial=48
            ):
                occupation = case.metadata["occupation"]
                energy = float(model(**case.inputs).xc_energy)
                # the semilocal scaling law, confirmed to quadrature accuracy
                # agrees with the f^{4/3} law to the radial quadrature error
                self.assertLess(
                    abs(energy + (occupation ** (4.0 / 3.0)) * hartree), 1.0e-4
                )
                worst = max(worst, abs(energy - float(case.target_xc_energy)))
        # the residual curvature of E(N): ~46 mEh at half occupation
        self.assertGreater(worst, 0.03)
        self.assertLess(worst, 0.06)

    def test_functional_is_semilocal_and_needs_no_orbitals(self):
        """No exact-exchange input is required, unlike the hybrid AC model."""

        model = _randomized(0)
        self.assertFalse(model.requires_exchange_energy_density)
        self.assertFalse(model.uses_external_hartree)

    def test_energy_wrapper_matches_forward(self):
        model = _randomized(2)
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        with torch.no_grad():
            self.assertAlmostEqual(
                float(model.energy(**case).total_xc_energy),
                float(model(**case).xc_energy),
                places=14,
            )


if __name__ == "__main__":
    unittest.main()


class PrecisionTests(unittest.TestCase):
    """Regressions for the dtype handling of the analytic buffers."""

    def test_analytic_buffers_do_not_depend_on_the_ambient_default_dtype(self):
        """A ``.double()`` model must carry genuinely float64 constants.

        The basis Gram matrix is conditioned at ~5e10, so deriving the
        pseudo-inverse through a float32 chain and widening it afterwards left
        an error of 3e-4 in a buffer that is supposed to be exact.  Building
        every derived buffer from a float64 master removes the dependence.
        """

        def build(default: torch.dtype):
            previous = torch.get_default_dtype()
            try:
                torch.set_default_dtype(default)
                torch.manual_seed(0)
                return SemilocalACFunctional(
                    hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
                ).double()
            finally:
                torch.set_default_dtype(previous)

        from_single = dict(build(torch.float32).named_buffers())
        from_double = dict(build(torch.float64).named_buffers())
        self.assertEqual(set(from_single), set(from_double))
        for name, value in from_single.items():
            self.assertEqual(value.dtype, torch.float64, name)
            self.assertTrue(torch.equal(value, from_double[name]), name)

    def test_single_precision_does_not_produce_nan_in_the_density_tail(self):
        r"""Float32 must give finite numbers end to end.

        The hydrogenic tail ``exp(-2Zr)`` underflows to exactly zero in float32
        on the outermost points of the grid.  The kinetic energy density was
        built there as the ratio ``|grad n|^2/(8n)`` behind a clamp at
        ``1e-300`` -- which is itself zero in float32 -- so the case generator
        produced ``0/0 = NaN`` and the functional faithfully propagated it into
        the total energy.  Evaluating ``tau_W = Z^2 n/2`` in closed form removes
        the division entirely.
        """

        torch.manual_seed(0)
        model = SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="local", use_dispersion=False
        )
        case = hydrogenic_one_electron_density(1.0, n_radial=48, dtype=torch.float32)
        self.assertGreater(int((case["rho_up"] == 0.0).sum()), 0)
        for name, value in case.items():
            self.assertTrue(torch.all(torch.isfinite(value)), name)
        with torch.no_grad():
            result = model(**case)
        self.assertTrue(torch.all(torch.isfinite(result.xc_energy_density)))
        self.assertTrue(torch.isfinite(result.xc_energy))
        self.assertLess(abs(float(result.xc_energy) + 0.3125), 5.0e-3)

    def test_vacuum_makes_no_contribution_to_the_energy(self):
        """Padding a case with empty grid points must not change the energy.

        Every semilocal invariant is built from a density clamped at ``eps``,
        which leaves a small nonzero energy density in empty space.  On a radial
        grid whose outer cells have volumes of order ``1e11 a_0^3`` that is
        worth whole hartrees, and it is the mechanism behind every vacuum leak
        this functional has had.
        """

        model = _randomized(0)
        case = hydrogenic_one_electron_density(1.0, n_radial=48)
        padded = {key: value.clone() for key, value in case.items()}
        pad = 64
        for key, value in case.items():
            block = torch.zeros(
                (pad, *value.shape[1:]), dtype=value.dtype, device=value.device
            )
            if key == "quadrature_weights":
                block = block + 1.0e11        # enormous empty cells
            padded[key] = torch.cat([value, block], dim=0)
        with torch.no_grad():
            bare = float(model(**case).xc_energy)
            with_vacuum = float(model(**padded).xc_energy)
        self.assertLess(abs(with_vacuum - bare), 1.0e-12)
