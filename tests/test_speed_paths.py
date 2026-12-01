"""The fast paths are exact rewrites of the slow ones.

Phase 1, item 8 of the November 2026 review: closed-form 2x2 Gram solves,
integer powers by squaring, one cube root per density in the invariants, the
two-product XC-matrix assembly, block-by-block evaluation of pointwise models,
and AO values cached across SCF iterations.  Each test compares a fast path
with the direct formula it replaces.
"""

import math
import unittest

import torch

from attn_dft import SemilocalACFunctional, ACHARadialHoleFunctional, grid_functional_derivatives
from attn_dft.pyscf_interface import assemble_gks_xc_matrix
from attn_dft.radial_hole import _gram_solve, _integer_power, semilocal_invariants

PI = math.pi


def _random_grid(n: int = 300, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    rho_up = torch.rand(n, generator=g, dtype=torch.float64) ** 3 + 1.0e-8
    rho_down = torch.rand(n, generator=g, dtype=torch.float64) ** 3
    rho_down[:20] = 0.0                                       # fully polarized points
    grad_up = 0.4 * torch.randn(n, 3, generator=g, dtype=torch.float64) * rho_up[:, None]
    grad_down = 0.4 * torch.randn(n, 3, generator=g, dtype=torch.float64) * rho_down[:, None]
    tau_up = (grad_up**2).sum(-1) / (8.0 * rho_up) * (1.0 + torch.rand(n, generator=g, dtype=torch.float64))
    tau_down = torch.where(
        rho_down > 0.0,
        (grad_down**2).sum(-1) / (8.0 * rho_down.clamp(min=1.0e-300))
        * (1.0 + torch.rand(n, generator=g, dtype=torch.float64)),
        torch.zeros_like(rho_down),
    )
    return dict(
        rho_up=rho_up, rho_down=rho_down, grad_rho_up=grad_up, grad_rho_down=grad_down,
        tau_up=tau_up, tau_down=tau_down,
        grid_positions=torch.randn(n, 3, generator=g, dtype=torch.float64),
        quadrature_weights=0.01 + 0.01 * torch.rand(n, generator=g, dtype=torch.float64),
    )


def _perturbed(model: torch.nn.Module, seed: int, sigma: float = 0.2) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn(parameter.shape, generator=g, dtype=parameter.dtype))
    return model


class PrimitiveTests(unittest.TestCase):
    def test_closed_form_gram_solve_matches_lapack(self):
        g = torch.Generator().manual_seed(1)
        for rank in (1, 2, 3):
            constraint = torch.randn(50, rank, 13, generator=g, dtype=torch.float64)
            residual = torch.randn(50, rank, generator=g, dtype=torch.float64)
            gram = constraint @ constraint.transpose(-1, -2)
            eye = torch.eye(rank, dtype=torch.float64)
            reference = torch.linalg.solve(gram + 1.0e-12 * eye, residual.unsqueeze(-1)).squeeze(-1)
            fast = _gram_solve(constraint, residual, 1.0e-12)
            torch.testing.assert_close(fast, reference, rtol=1.0e-10, atol=1.0e-12)

    def test_integer_power_matches_pow(self):
        x = torch.rand(200, dtype=torch.float64) * 3.0
        for k in range(1, 10):
            torch.testing.assert_close(_integer_power(x, k), x.pow(k), rtol=1.0e-14, atol=0.0)

    def test_invariants_match_the_direct_powers(self):
        grid = _random_grid()
        inv = semilocal_invariants(
            grid["rho_up"], grid["rho_down"], grid["grad_rho_up"], grid["grad_rho_down"],
            grid["tau_up"], grid["tau_down"],
        )
        rho = inv["rho"]
        torch.testing.assert_close(inv["rs"], (3.0 / (4.0 * PI * rho)).pow(1.0 / 3.0), rtol=1e-14, atol=0)
        torch.testing.assert_close(inv["kf_up"], (6.0 * PI**2 * inv["rho_up"]).pow(1.0 / 3.0),
                                   rtol=1e-14, atol=0)
        # alpha_sigma by the direct n^(5/3), where it is well conditioned
        density = inv["rho_up"]
        s = inv["s_up"]
        direct = (grid["tau_up"] / (0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * density.pow(5.0 / 3.0))
                  - (5.0 / 3.0) * s.pow(2)).clamp(min=0.0)
        well = grid["rho_up"] > 1.0e-4
        torch.testing.assert_close(inv["alpha_up"][well], direct[well], rtol=1e-11, atol=1e-12)


class AssemblyTests(unittest.TestCase):
    def test_two_product_assembly_matches_the_term_by_term_sum(self):
        g = torch.Generator().manual_seed(2)
        n, nao = 400, 17
        ao_value = torch.randn(n, nao, generator=g, dtype=torch.float64)
        ao_gradient = torch.randn(n, 3, nao, generator=g, dtype=torch.float64)
        weights = torch.rand(n, generator=g, dtype=torch.float64) - 0.1   # some negative
        v_rho = torch.randn(n, generator=g, dtype=torch.float64)
        v_grad = torch.randn(n, 3, generator=g, dtype=torch.float64)
        v_tau = torch.randn(n, generator=g, dtype=torch.float64)
        reference = ao_value.T @ ((weights * v_rho)[:, None] * ao_value)
        for a in range(3):
            d = ao_gradient[:, a, :]
            wv = (weights * v_grad[:, a])[:, None]
            reference = reference + d.T @ (wv * ao_value) + ao_value.T @ (wv * d)
            reference = reference + 0.5 * d.T @ ((weights * v_tau)[:, None] * d)
        fast = assemble_gks_xc_matrix(ao_value, ao_gradient, weights, v_rho, v_grad, v_tau)
        torch.testing.assert_close(fast, 0.5 * (reference + reference.T), rtol=1e-12, atol=1e-12)


class BlockedEvaluationTests(unittest.TestCase):
    def _compare(self, model: torch.nn.Module, block_size: int) -> None:
        grid = _random_grid()
        atoms = dict(atom_positions=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64),
                     atomic_numbers=torch.tensor([1, 1]))
        whole = grid_functional_derivatives(model, **grid, **atoms)
        blocked = grid_functional_derivatives(model, **grid, **atoms, block_size=block_size)
        torch.testing.assert_close(blocked.total_xc_energy.detach(), whole.total_xc_energy.detach(),
                                   rtol=1e-13, atol=1e-13)
        for name in ("v_rho_up", "v_rho_down", "v_grad_rho_up", "v_grad_rho_down",
                     "v_tau_up", "v_tau_down"):
            torch.testing.assert_close(getattr(blocked, name), getattr(whole, name),
                                       rtol=1e-12, atol=1e-12, msg=name)

    def test_blocks_reproduce_the_whole_grid_for_pointwise_models(self):
        torch.manual_seed(0)
        production = _perturbed(SemilocalACFunctional(
            hidden_dim=16, num_layers=1, use_dispersion=True).double(), 3)
        self.assertTrue(production.pointwise)
        self._compare(production, block_size=37)
        torch.manual_seed(0)
        hole = _perturbed(ACHARadialHoleFunctional(hidden_dim=16, num_layers=1).double(), 4)
        self.assertTrue(hole.pointwise)
        self._compare(hole, block_size=64)

    def test_a_nonlocal_model_is_never_split(self):
        torch.manual_seed(0)
        model = _perturbed(SemilocalACFunctional(
            hidden_dim=16, num_layers=1, nonlocal_mode="attf").double(), 5)
        self.assertFalse(model.pointwise)
        # identical to the whole-grid result, because block_size is ignored
        self._compare(model, block_size=10)


class PySCFFastPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from pyscf import dft, gto
        except ImportError:  # pragma: no cover
            raise unittest.SkipTest("PySCF not installed")
        cls.mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
                        basis="sto-3g", verbose=0)
        mf = dft.UKS(cls.mol)
        mf.xc = "pbe"
        mf.grids.level = 1
        mf.kernel()
        cls.grids = mf.grids
        cls.dm = mf.make_rdm1()

    def test_blocked_xc_matrix_matches_the_whole_grid(self):
        from attn_dft.pyscf_interface import evaluate_acha_xc_on_pyscf_grid

        torch.manual_seed(0)
        model = _perturbed(SemilocalACFunctional(hidden_dim=16, num_layers=1).double(), 6)
        e_whole, v_whole, _ = evaluate_acha_xc_on_pyscf_grid(
            self.mol, self.grids, self.dm, model, block_size=None)
        e_block, v_block, d_block = evaluate_acha_xc_on_pyscf_grid(
            self.mol, self.grids, self.dm, model, block_size=500)
        self.assertAlmostEqual(e_block, e_whole, delta=1e-11)
        self.assertLess(float(abs(v_block - v_whole).max()), 1e-11)
        self.assertEqual(d_block.v_rho_up.shape[0], int((self.grids.weights != 0).sum()))

    def test_ao_values_are_evaluated_once_per_scf(self):
        from pyscf.dft import numint

        from attn_dft.pyscf_interface import make_acha_uks

        torch.manual_seed(0)
        model = SemilocalACFunctional(hidden_dim=8, num_layers=1).double()
        mf = make_acha_uks(self.mol, model, grid_level=1, conv_tol=1e-7, block_size=700)
        calls = []
        original = mf._numint.eval_ao

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        mf._numint = numint.NumInt()
        mf._numint.eval_ao = counted
        mf.kernel()
        self.assertTrue(mf.converged)
        self.assertGreater(mf.cycles, 2)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
