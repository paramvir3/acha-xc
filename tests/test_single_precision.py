r"""Single precision must give the double-precision answer to single-precision accuracy.

It did not.  The positivity line search kept the same-spin contact sample,
where the Pauli equality makes the pair factor exactly zero and the deviation
exactly unable to move it.  In float32 that "exactly zero" effect rounds to
~1e-7 of the largest one, above the fixed 1e-12 tolerance, so the search read
the row as blocking with no headroom and returned a step of zero almost
everywhere.  The neural deviation was switched off, and on N2 the energy moved
281 mEh.  Any training run with ``--dtype float32`` was affected.

The failure needs *active* heads: zero-initialized heads give no deviation to
block, which is why every earlier test, run at initialization or with float64
only, passed.  These tests perturb every weight and compare precisions.

A second failure needed *low densities*.  The derivative of ``tau / n**(5/3)``
was formed through ``(tau / n**(5/3)) / n**(5/3)``, which overflows float32
below ``n ~ 1e-17``.  The potential was then not finite in every molecular tail,
and a float32 SCF of water stopped at its first Fock matrix.  The earlier tests
used densities above 1e-6, so none of them saw it.  The tests of tails, nodal
planes and self-consistent runs below do.
"""

import math
import types
import unittest

import numpy as np
import torch

from attn_dft import SemilocalACFunctional
from attn_dft.checkpoints import build_model
from attn_dft.pyscf_interface import evaluate_acha_xc_on_pyscf_grid, make_acha_uks
from attn_dft.radial_hole import LocalRadialHoleTransport
from attn_dft.vxc import grid_functional_derivatives

try:
    from pyscf import dft, gto
except ImportError:  # pragma: no cover
    gto = None

ARCHITECTURES = ("bounded-mgga", "semilocal-ac", "hole")
POTENTIALS = ("v_rho_up", "v_rho_down", "v_grad_rho_up", "v_grad_rho_down",
              "v_tau_up", "v_tau_down")


def _density(n=1500, seed=0):
    generator = torch.Generator().manual_seed(seed)
    positions = torch.randn(n, 3, generator=generator, dtype=torch.float64) * 1.5
    r2 = positions.pow(2).sum(-1)
    rho = 2.0 * torch.exp(-1.2 * r2) + 0.3 * torch.exp(-0.3 * r2) + 1.0e-6
    grad = -positions * (4.8 * torch.exp(-1.2 * r2) + 0.18 * torch.exp(-0.3 * r2)).unsqueeze(-1)
    uniform = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0)
    tau = 1.1 * uniform * rho.pow(5.0 / 3.0) + grad.pow(2).sum(-1) / (8.0 * rho)
    return {
        "rho_up": 0.55 * rho, "rho_down": 0.45 * rho,
        "grad_rho_up": 0.55 * grad, "grad_rho_down": 0.45 * grad,
        "tau_up": 0.55 * tau, "tau_down": 0.45 * tau,
        "quadrature_weights": torch.full((n,), 30.0 / n, dtype=torch.float64),
    }


def _perturbed(model, seed=1, sigma=0.05):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn(parameter.shape, generator=generator,
                                               dtype=parameter.dtype))
    return model.eval()


def _tails_and_nodal_planes():
    r"""Meta-GGA inputs from ``n_up = 0.1`` down to vacuum, in float64.

    Tails: decay rate ``b = |grad n|/n`` and ``tau = tau_W + alpha tau_unif``.
    Nodal planes: ``tau`` stays finite while ``n`` vanishes, and ``tau_W`` is half
    of ``tau`` or all of it.  The minority spin holds an equal share of the
    density, a small one, or none.
    """

    def product(*axes):
        return torch.cartesian_prod(*(torch.as_tensor(a, dtype=torch.float64) for a in axes)).T

    decades, shares = 10.0 ** np.arange(-24.0, 0.0), (1.0, 1.0e-6, 0.0)
    channels = []
    for spin in (0, 1):
        n, share, b, alpha = product(decades, shares, (0.0, 2.0, 20.0), (0.0, 1.0, 1.0e3))
        n = n * share**spin
        uniform = 0.3 * (6.0 * math.pi**2) ** (2.0 / 3.0) * n.pow(5.0 / 3.0)
        tail = n, b, n * b * b / 8.0 + alpha * uniform
        n, share, tau, fraction = product(decades, shares, (1.0e-4, 1.0, 1.0e3), (0.5, 1.0))
        node = n * share**spin, (8.0 * fraction * tau / n).sqrt(), tau * share**spin
        channels.append([torch.cat(pair) for pair in zip(tail, node)])
    direction = torch.tensor([[1.0, 2.0, 2.0]], dtype=torch.float64) / 3.0
    (up, b_up, tau_up), (down, b_down, tau_down) = channels
    return {
        "rho_up": up, "rho_down": down,
        "grad_rho_up": (b_up * up).unsqueeze(-1) * direction,
        "grad_rho_down": (b_down * down).unsqueeze(-1) * direction,
        "tau_up": tau_up, "tau_down": tau_down,
        "grid_positions": torch.zeros(len(up), 3, dtype=torch.float64),
        "quadrature_weights": torch.ones(len(up), dtype=torch.float64),
    }


def _single(inputs):
    return {k: v.float() if v.is_floating_point() else v for k, v in inputs.items()}


class SinglePrecisionTests(unittest.TestCase):
    def test_the_positivity_search_does_not_block_in_single_precision(self):
        # sigma = 0.01: since the learned terms are no longer damped by G and the
        # exchange-energy sign row is imposed, larger random perturbations
        # propose sign-flipping exchange and are (correctly) scaled back, which
        # would hide the float32 contact-row blocking this test exists to catch.
        torch.manual_seed(0)
        double = _perturbed(LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                                     exchange_only=True).double(), sigma=0.01)
        single = _perturbed(LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                                     exchange_only=True).double(), sigma=0.01)
        single.load_state_dict(double.state_dict())
        single = single.float()
        inputs = _density()
        with torch.no_grad():
            a, b = double(**inputs), single(**_single(inputs))
        self.assertGreater(float(a.feasible_step.mean()), 0.5)   # the deviation is live
        self.assertLess(float((a.feasible_step - b.feasible_step.double()).abs().max()), 1.0e-3)
        self.assertLess(abs(float(a.xc_energy) - float(b.xc_energy)), 1.0e-4 * abs(float(a.xc_energy)))

    def test_the_production_functional_agrees_across_precisions(self):
        torch.manual_seed(0)
        double = _perturbed(SemilocalACFunctional(hidden_dim=16, num_layers=1,
                                                  nonlocal_mode="local",
                                                  use_dispersion=False).double())
        single = SemilocalACFunctional(hidden_dim=16, num_layers=1, nonlocal_mode="local",
                                       use_dispersion=False).double()
        single.load_state_dict(double.state_dict())
        single = single.float().eval()
        inputs = _density(seed=2)
        with torch.no_grad():
            a, b = double(**inputs), single(**_single(inputs))
        self.assertLess(abs(float(a.xc_energy) - float(b.xc_energy)), 1.0e-4 * abs(float(a.xc_energy)))

    def test_double_precision_positivity_is_still_exact(self):
        """Dropping the contact row must not let any sample go negative."""

        torch.manual_seed(0)
        model = LocalRadialHoleTransport(hidden_dim=16, num_layers=1).double()
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(1.5 * torch.randn(parameter.shape, generator=generator,
                                                  dtype=torch.float64))
        inputs = _density(seed=4)
        with torch.no_grad():
            result = model(**inputs)
        self.assertGreaterEqual(float(result.min_pair_factor.min()), -1.0e-12)
        # Pauli: the same-spin hole at contact is -n_sigma, so g(0) = 0 exactly
        for index, key in enumerate(("rho_up", "rho_down")):
            residual = result.same_spin_on_top[..., index] + inputs[key]
            self.assertLess(float((residual.abs() / inputs[key]).max()), 1.0e-9)

    def test_potentials_are_finite_in_tails_and_at_nodal_planes(self):
        inputs = _single(_tails_and_nodal_planes())
        for architecture in ARCHITECTURES:
            for sigma in (0.0, 0.3):
                torch.manual_seed(0)
                model = _perturbed(build_model({"architecture": architecture}).float(), sigma=sigma)
                out = grid_functional_derivatives(model, **inputs)
                self.assertTrue(math.isfinite(float(out.total_xc_energy)), architecture)
                for name in POTENTIALS:
                    bad = ~torch.isfinite(getattr(out, name)).reshape(len(inputs["rho_up"]), -1).all(-1)
                    self.assertEqual(int(bad.sum()), 0, f"{architecture}, sigma={sigma}: {name} at "
                                     f"n_up = {inputs['rho_up'][bad][:3].tolist()}")


@unittest.skipIf(gto is None, "pyscf not installed")
class SinglePrecisionSCF(unittest.TestCase):
    """The PySCF adapter with a float32 model, against the same model in float64."""

    @staticmethod
    def _model(sigma):
        torch.manual_seed(0)
        return _perturbed(build_model({}).double(), sigma=sigma)

    def test_self_consistent_energy_and_matrix_match_double_precision(self):
        water = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
        for atom, spin in ((water, 0), ("N 0 0 0", 3), ("He 0 0 0", 0)):
            mol = gto.M(atom=atom, spin=spin, basis="def2-svp", verbose=0)
            for sigma in (0.0, 0.1):
                model = self._model(sigma)
                double = make_acha_uks(mol, model, grid_level=1)
                double.kernel()
                density = double.make_rdm1()
                matrix = evaluate_acha_xc_on_pyscf_grid(mol, double.grids, density, model)[1]
                model.float()
                single = make_acha_uks(mol, model, grid_level=1)
                single.kernel()
                self.assertTrue(double.converged and single.converged, atom)
                self.assertLess(abs(single.e_tot - double.e_tot), 3.0e-6, atom)
                difference = evaluate_acha_xc_on_pyscf_grid(mol, double.grids, density, model)[1] - matrix
                self.assertLess(float(np.abs(difference).max()), 2.0e-5, atom)

    def test_a_weight_that_rounds_to_zero_is_dropped(self):
        """Becke weights reach 1e-83; benzene has 24 to 733 such points per grid."""

        mol = gto.M(atom="He 0 0 0", basis="def2-svp", verbose=0)
        grids = dft.gen_grid.Grids(mol)
        grids.level = 0
        grids.build()
        density = dft.RKS(mol).get_init_guess()
        model = self._model(0.0).float()
        energies = []
        for tiny in (0.0, 1.0e-60):
            weights = grids.weights.copy()
            weights[::50] = tiny
            grid = types.SimpleNamespace(coords=grids.coords, weights=weights)
            energies.append(evaluate_acha_xc_on_pyscf_grid(mol, grid, density, model)[0])
        self.assertEqual(*energies)

    def test_the_energy_is_summed_in_double_precision(self):
        """A float32 sum moves in steps of 1e-6 Eh, above the SCF threshold."""

        mol = gto.M(atom="Ne 0 0 0", basis="def2-svp", verbose=0)
        grids = dft.gen_grid.Grids(mol)
        grids.level = 0
        grids.build()
        weights = grids.weights[grids.weights != 0.0]
        density = dft.RKS(mol).get_init_guess()
        for architecture in ARCHITECTURES:
            torch.manual_seed(0)
            model = _perturbed(build_model({"architecture": architecture}).double())
            # one block, so that total_xc_energy is the model's own sum
            energy, _, parts = evaluate_acha_xc_on_pyscf_grid(mol, grids, density, model, block_size=None)
            self.assertAlmostEqual(energy, float(parts.total_xc_energy), delta=1.0e-12 * abs(energy))
            if architecture == "hole":        # reports no separate grid sum; keeps its own
                continue
            energy, _, parts = evaluate_acha_xc_on_pyscf_grid(mol, grids, density, model.float(),
                                                              block_size=500)
            dispersion = 0.0 if parts.dispersion_energy is None else float(parts.dispersion_energy)
            exact = float(np.dot(weights, parts.xc_energy_density.detach().double().numpy()))
            self.assertAlmostEqual(energy, exact + dispersion, delta=1.0e-12 * abs(energy))
            self.assertNotEqual(energy, float(np.float32(energy)))


if __name__ == "__main__":
    unittest.main()
