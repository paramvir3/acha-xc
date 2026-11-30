r"""Regression tests for the Phase 0 correctness fixes (review of November 2026).

Each test pins a defect the earlier suite could not see, because it ran on toy
grids, on synthetic densities with ``alpha = 1`` everywhere, or on one-AO
systems whose density no functional can change:

* negative quadrature weights were dropped, so PySCF grids integrated ~1% too
  many electrons;
* randomized models returned NaN potentials with finite energies;
* the uniform-gas anchor of ``Phi`` clamped on real molecules;
* a ``(1 - G)`` blend leak cost 0.125 Z mEh for every hydrogenic density;
* the two-electron SCE co-motion map was the shift, not the optimal
  anti-monotone map;
* the one-electron indicator had a cusp at ``zeta = 0``;
* the positivity step was only ``C^0``.
"""

import unittest

import numpy as np
import torch

from attn_dft.checkpoints import build_model
from attn_dft.radial_hole import LocalRadialHoleTransport
from attn_dft.stages import hydrogenic_one_electron_density

try:  # PySCF is an optional dependency of the package
    import pyscf  # noqa: F401

    HAVE_PYSCF = True
except ImportError:  # pragma: no cover
    HAVE_PYSCF = False


def _randomized(config: dict, seed: int, sigma: float) -> torch.nn.Module:
    """Build with ``seed``, then add N(0, sigma^2) to every parameter.

    The construction (seed, build, perturb from the same generator) is the one
    under which seeds 1001-1003 gave NaN potentials before the fix.
    """

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)   # draw the weights in float64
    try:
        torch.manual_seed(seed)
        model = build_model(config).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(sigma * torch.randn_like(parameter))
    finally:
        torch.set_default_dtype(previous)
    return model


CONFIGS = (
    {"architecture": "semilocal-ac", "nonlocal_mode": "local", "hidden_dim": 32, "num_layers": 2},
    {"architecture": "semilocal-ac", "nonlocal_mode": "attf", "hidden_dim": 32, "num_layers": 2},
    {"architecture": "hole", "nonlocal_mode": "local", "hidden_dim": 32, "num_layers": 2},
)


@unittest.skipUnless(HAVE_PYSCF, "PySCF is not installed")
class RealMoleculeTests(unittest.TestCase):
    """LiH/6-31G on a PySCF level-2 grid, whose default pruning has negative weights."""

    @classmethod
    def setUpClass(cls):
        from pyscf import dft, gto

        cls.mol = gto.M(atom="Li 0 0 0; H 0 0 1.596", basis="6-31g", verbose=0)
        cls.mf = dft.UKS(cls.mol)
        cls.mf.xc = "pbe"
        cls.mf.grids.level = 2
        cls.mf.kernel()
        cls.dm = np.asarray(cls.mf.make_rdm1())

    def _energy(self, model, dm) -> float:
        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

        inputs = pyscf_mgga_grid_inputs(self.mol, self.mf.grids, dm)
        inputs.pop("ao")
        inputs["atom_positions"] = torch.as_tensor(self.mol.atom_coords())
        inputs["atomic_numbers"] = torch.as_tensor(self.mol.atom_charges()).long()
        with torch.no_grad():
            return float(model(**inputs).total_xc_energy)

    def test_negative_quadrature_weights_are_kept(self):
        from attn_dft.pyscf_interface import check_grid_electron_count, pyscf_mgga_grid_inputs

        weights = np.asarray(self.mf.grids.weights)
        self.assertTrue(np.any(weights < 0.0), "premise: this grid has negative weights")
        inputs = pyscf_mgga_grid_inputs(self.mol, self.mf.grids, self.dm)
        kept = inputs["quadrature_weights"]
        rho = inputs["rho_up"] + inputs["rho_down"]
        self.assertTrue(bool((kept < 0.0).any()))
        self.assertLess(abs(float(torch.sum(kept * rho)) - self.mol.nelectron), 1.0e-4)
        # Dropping the negative weights is exactly what the check must catch.
        positive = kept > 0.0
        with self.assertRaises(ValueError):
            check_grid_electron_count(self.mol, self.dm, kept[positive].numpy(), rho[positive].numpy())

    def test_potential_is_finite_for_randomized_parameters(self):
        """Seeds 1001-1003 at sigma = 0.3 gave NaN potentials at thousands of points."""

        from attn_dft.pyscf_interface import evaluate_acha_xc_on_pyscf_grid

        for config in CONFIGS:
            for seed in (1001, 1002, 1003):
                model = _randomized(config, seed, 0.3)
                exc, vxc, derivatives = evaluate_acha_xc_on_pyscf_grid(
                    self.mol, self.mf.grids, self.dm, model
                )
                self.assertTrue(np.isfinite(exc))
                self.assertTrue(np.all(np.isfinite(vxc)), f"{config} seed {seed}: non-finite V_xc")
                for name in ("v_rho_up", "v_rho_down", "v_grad_rho_up", "v_grad_rho_down",
                             "v_tau_up", "v_tau_down"):
                    value = getattr(derivatives, name)
                    self.assertTrue(bool(torch.isfinite(value).all()),
                                    f"{config} seed {seed}: non-finite {name}")

    def test_fock_matrix_matches_finite_differences(self):
        """``Tr[F dD]`` against a central difference along an orbital rotation.

        A rotation keeps the density matrix positive semidefinite, so every
        displaced density is physical.  This is the variational-consistency
        test the SCF path lacked: it fails if the GKS matrix is not the exact
        derivative of the reported energy, or if E_xc is not smooth along the
        path at this resolution.
        """

        from scipy.linalg import expm

        from attn_dft.pyscf_interface import evaluate_acha_xc_on_pyscf_grid

        rng = np.random.default_rng(0)
        coefficients = np.asarray(self.mf.mo_coeff)
        occupations = np.asarray(self.mf.mo_occ)
        generators = np.zeros((2, coefficients.shape[2], coefficients.shape[2]))
        for spin in range(2):
            occupied, virtual = occupations[spin] > 0, occupations[spin] == 0
            block = rng.standard_normal((int(virtual.sum()), int(occupied.sum())))
            generators[spin][np.ix_(virtual, occupied)] = block
            generators[spin][np.ix_(occupied, virtual)] = -block.T

        def rotated(t: float) -> np.ndarray:
            return np.stack([
                coefficients[s] @ expm(t * generators[s]) @ np.diag(occupations[s])
                @ expm(-t * generators[s]) @ coefficients[s].T
                for s in range(2)
            ])

        direction = np.stack([
            coefficients[s] @ (generators[s] @ np.diag(occupations[s])
                               - np.diag(occupations[s]) @ generators[s]) @ coefficients[s].T
            for s in range(2)
        ])
        step = 1.0e-5
        for config in CONFIGS:
            for seed in (None, 1001):
                model = _randomized(config, seed, 0.05) if seed else build_model(config).double()
                _, vxc, _ = evaluate_acha_xc_on_pyscf_grid(self.mol, self.mf.grids, self.dm, model)
                analytic = float(np.einsum("sij,sji->", vxc, direction))
                numeric = (self._energy(model, rotated(step)) - self._energy(model, rotated(-step))) / (
                    2.0 * step
                )
                self.assertLess(
                    abs(numeric - analytic), 1.0e-3 * abs(analytic),
                    f"{config} seed {seed}: Tr[F dD] = {analytic:.8f}, finite difference {numeric:.8f}",
                )

    def test_untrained_ac_model_is_exchange_plus_lsda_correlation_on_helium(self):
        """The anchor must not clamp on a real two-electron density.

        The earlier LSDA anchor clamped over 87% of helium's XC energy, where
        the calibrated exchange is deeper than LSDA, leaving E_c = -4.8 mEh.
        """

        from pyscf import dft, gto

        from attn_dft.ac_interpolation import one_electron_indicator
        from attn_dft.energy import spin_lda_exchange_energy_density, spin_lda_xc_energy_density
        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs
        from attn_dft.radial_hole import semilocal_invariants

        helium = gto.M(atom="He 0 0 0", basis="def2-svp", verbose=0)
        mean_field = dft.UKS(helium)
        mean_field.xc = "pbe"
        mean_field.grids.level = 3
        mean_field.kernel()
        inputs = pyscf_mgga_grid_inputs(helium, mean_field.grids, mean_field.make_rdm1())
        inputs.pop("ao")
        model = build_model({"architecture": "semilocal-ac", "nonlocal_mode": "local"}).double()
        with torch.no_grad():
            result = model(**inputs)
            invariants = semilocal_invariants(
                inputs["rho_up"], inputs["rho_down"], inputs["grad_rho_up"],
                inputs["grad_rho_down"], inputs["tau_up"], inputs["tau_down"],
            )
            correlation = (
                spin_lda_xc_energy_density(inputs["rho_up"], inputs["rho_down"])
                - spin_lda_exchange_energy_density(inputs["rho_up"], inputs["rho_down"])
            ) * (1.0 - one_electron_indicator(invariants, 0.1, 0.1))
        weights = inputs["quadrature_weights"]
        anchor = float(torch.sum((result.exchange_energy_density + correlation) * weights))
        self.assertLess(abs(float(result.xc_energy) - anchor), 1.0e-9)
        clamped = (result.phi > 1.0 - 1.0e-5) | (result.phi < 1.0e-5)
        share = float(
            torch.sum((correlation.abs() * weights.abs())[clamped])
            / torch.sum(correlation.abs() * weights.abs())
        )
        self.assertLess(share, 1.0e-3)
        # correlation is present: the untrained model carries PW92 correlation
        correlation_energy = float(result.xc_energy) - float(
            torch.sum(result.exchange_energy_density * weights)
        )
        self.assertLess(correlation_energy, -0.05)


class AnalyticTests(unittest.TestCase):
    def test_hydrogenic_exchange_is_exact_for_any_parameters(self):
        """``E_xc[n_1s^Z] = -5Z/16`` for every parameter value, Z = 1 and 2.

        The blend used to leak (1 - G_sigma) of uncalibrated Slater exchange
        into single-orbital channels: +0.125 Z mEh, independent of the network.
        """

        for atomic_number in (1.0, 2.0):
            case = hydrogenic_one_electron_density(atomic_number)
            exact = -5.0 * atomic_number / 16.0
            for config in CONFIGS[0], CONFIGS[2]:
                local = dict(config, nonlocal_mode="local")
                for seed in (None, 1001):
                    model = _randomized(local, seed, 0.3) if seed else build_model(local).double()
                    with torch.no_grad():
                        energy = float(model(**case).total_xc_energy)
                    self.assertLess(abs(energy - exact), 1.0e-8,
                                    f"Z={atomic_number} {config['architecture']} seed {seed}")

    def test_two_electron_sce_map_is_anti_monotone(self):
        """``N_e(f(r)) = 2 - N_e(r)`` is optimal; the old shift map was 52 mEh too high."""

        from attn_dft.sce import (
            _enclosing_radius,
            cumulative_electron_number,
            exact_two_electron_sce,
            spherical_hartree_energy,
        )

        zeta = 27.0 / 16.0
        t = torch.linspace(0.0, 1.0, 100001, dtype=torch.float64)[1:-1]
        radius = t / (1.0 - t) * (2.0 / zeta)
        radius = torch.cat([torch.zeros(1, dtype=torch.float64), radius[radius < 60.0 / zeta]])
        rho = 2.0 * zeta**3 / torch.pi * torch.exp(-2.0 * zeta * radius)
        rho = rho * 2.0 / cumulative_electron_number(radius, rho)[-1]
        w_infinity = float(exact_two_electron_sce(radius, rho))
        self.assertLess(abs(w_infinity - (-1.5370)), 2.0e-3)
        # Any other measure-preserving map, here the old shift, costs more.
        ne = cumulative_electron_number(radius, rho)
        fraction = (torch.arange(20000, dtype=torch.float64) + 0.5) / 20000
        inner = _enclosing_radius(ne, radius, fraction)
        shifted = _enclosing_radius(ne, radius, fraction + 1.0)
        shift_value = float(torch.mean(1.0 / (inner + shifted))) - float(
            spherical_hartree_energy(radius, rho)
        )
        self.assertGreater(shift_value - w_infinity, 0.04)

    def test_one_electron_indicator_is_smooth_at_zero_polarization(self):
        from attn_dft import ac_interpolation, radial_hole

        for indicator in (ac_interpolation.one_electron_indicator,
                          radial_hole.one_electron_indicator):
            def theta(zeta: float) -> float:
                invariants = {"alpha": torch.tensor([0.0], dtype=torch.float64),
                              "zeta": torch.tensor([zeta], dtype=torch.float64)}
                return float(indicator(invariants))

            # |zeta| had a cusp here: theta(h) - theta(0) was O(h), now O(h^2)
            self.assertLess(abs(theta(1.0e-4) - theta(0.0)), 1.0e-10)
            self.assertEqual(theta(1.0e-4), theta(-1.0e-4))
            self.assertAlmostEqual(theta(1.0), 1.0, places=14)
            self.assertAlmostEqual(theta(-1.0), 1.0, places=14)

    def test_feasible_step_is_smooth_and_never_exceeds_the_hard_step(self):
        generator = torch.Generator().manual_seed(0)
        batch, rows = 512, 48
        headroom = torch.rand(batch, rows, generator=generator, dtype=torch.float64)
        headroom[:, 0] = 0.0                       # a row active at the prior
        deviation = torch.randn(batch, rows, generator=generator, dtype=torch.float64)
        deviation[:8] = deviation[:8].abs()        # nothing blocks: s must be 1
        deviation = deviation.clone().requires_grad_(True)
        step = LocalRadialHoleTransport._feasible_step(
            torch.zeros(batch, rows, dtype=torch.float64), deviation,
            torch.eye(rows, dtype=torch.float64), -headroom,
        )
        with torch.no_grad():
            blocking = deviation < 0.0
            ratio = torch.where(blocking, headroom / (-deviation).clamp(min=1.0e-300),
                                torch.full_like(headroom, float("inf")))
            hard = ratio.amin(dim=-1).clamp(max=1.0)
        self.assertTrue(bool((step <= hard + 1.0e-15).all()), "s must never exceed the hard step")
        self.assertTrue(bool((step[:8] == 1.0).all()))
        live = hard > 1.0e-6
        self.assertTrue(bool((step[live] >= 0.6 * hard[live]).all()))
        step.sum().backward()
        self.assertTrue(bool(torch.isfinite(deviation.grad).all()))
        # C^1 where the hard rule kinks: one blocking row with q = -d/p crossing 1.
        # The hard step min(1, 1/q) has slopes 0 and -1 on either side of q = 1.
        def smooth(q: float) -> float:
            return float(LocalRadialHoleTransport._feasible_step(
                torch.zeros(1, 1, dtype=torch.float64),
                torch.tensor([[-q]], dtype=torch.float64),
                torch.eye(1, dtype=torch.float64),
                torch.tensor([[-1.0]], dtype=torch.float64),
            ))
        h = 1.0e-6
        left = (smooth(1.0) - smooth(1.0 - h)) / h
        right = (smooth(1.0 + h) - smooth(1.0)) / h
        self.assertLess(abs(left - right), 1.0e-3)


if __name__ == "__main__":
    unittest.main()
