import unittest

import torch

try:
    import numpy as np
    from pyscf import gto

    PYSCF_AVAILABLE = True
except ImportError:
    PYSCF_AVAILABLE = False

from attn_dft import (
    ACHALowRankFunctionalCore,
    ACHAXCHoleFunctionalCore,
    assemble_gks_xc_matrix,
    make_acha_uks,
)


class PySCFInterfaceTests(unittest.TestCase):
    def test_gks_matrix_matches_manual_formula(self):
        dtype = torch.float64
        ao = torch.tensor(
            [
                [1.0, 0.2],
                [0.4, 0.9],
                [0.7, -0.3],
            ],
            dtype=dtype,
        )
        grad = torch.tensor(
            [
                [[0.1, 0.0], [0.0, 0.2], [0.3, -0.1]],
                [[0.2, 0.1], [-0.1, 0.0], [0.0, 0.2]],
                [[-0.2, 0.2], [0.1, -0.3], [0.2, 0.1]],
            ],
            dtype=dtype,
        )
        weights = torch.tensor([0.3, 0.4, 0.5], dtype=dtype)
        v_rho = torch.tensor([-0.7, 0.2, 0.5], dtype=dtype)
        v_grad = torch.tensor(
            [[0.1, -0.2, 0.3], [0.0, 0.4, -0.1], [0.2, 0.1, 0.0]],
            dtype=dtype,
        )
        v_tau = torch.tensor([0.6, -0.1, 0.2], dtype=dtype)

        matrix = assemble_gks_xc_matrix(
            ao_value=ao,
            ao_gradient=grad,
            quadrature_weights=weights,
            v_rho=v_rho,
            v_grad_rho=v_grad,
            v_tau=v_tau,
        )
        manual = torch.zeros(2, 2, dtype=dtype)
        for i in range(ao.shape[0]):
            for mu in range(ao.shape[1]):
                for nu in range(ao.shape[1]):
                    grad_product = sum(
                        v_grad[i, axis]
                        * (grad[i, axis, mu] * ao[i, nu] + ao[i, mu] * grad[i, axis, nu])
                        for axis in range(3)
                    )
                    tau_product = 0.5 * v_tau[i] * sum(
                        grad[i, axis, mu] * grad[i, axis, nu]
                        for axis in range(3)
                    )
                    manual[mu, nu] += weights[i] * (
                        v_rho[i] * ao[i, mu] * ao[i, nu] + grad_product + tau_product
                    )
        self.assertLess(float((matrix - manual).abs().max()), 1.0e-12)
        self.assertLess(float((matrix - matrix.T).abs().max()), 1.0e-12)

    @unittest.skipUnless(PYSCF_AVAILABLE, "PySCF is not installed")
    def test_acha_uks_runs_real_pyscf_scf_with_diis(self):
        mol = gto.M(
            atom="H 0 0 0",
            unit="Bohr",
            basis="sto-3g",
            charge=0,
            spin=1,
            verbose=0,
        )
        model = ACHAXCHoleFunctionalCore(
            hidden_dim=4,
            num_layers=1,
            sinkhorn_iterations=40,
            pair_cutoff=1.0e6,
            use_sparse_pair_transport=True,
            sparse_pair_chunk_size=64,
            use_uniform_limit_correction=False,
            use_dispersion=False,
        ).double()
        mf = make_acha_uks(
            mol,
            model,
            grid_level=0,
            conv_tol=1.0e-6,
            max_cycle=12,
            damping=0.2,
            diis=True,
        )
        mf.grids.atom_grid = (6, 14)
        mf.grids.prune = None
        energy = mf.kernel()
        self.assertTrue(mf.converged)
        self.assertTrue(np.isfinite(energy))

    @unittest.skipUnless(PYSCF_AVAILABLE, "PySCF is not installed")
    def test_low_rank_pair_path_cancels_physical_pyscf_hartree_for_hydrogen(self):
        mol = gto.M(
            atom="H 0 0 0",
            unit="Bohr",
            basis="sto-3g",
            charge=0,
            spin=1,
            verbose=0,
        )
        model = ACHALowRankFunctionalCore(
            hidden_dim=4,
            rank=2,
            num_layers=1,
            n_coupling_nodes=1,
            sinkhorn_iterations=100,
            coulomb_chunk_size=64,
        ).double()
        mf = make_acha_uks(
            mol,
            model,
            grid_level=0,
            conv_tol=1.0e-6,
            max_cycle=12,
            damping=0.2,
            diis=True,
        )
        mf.grids.atom_grid = (6, 14)
        mf.grids.prune = None
        energy = mf.kernel()
        hcore = mf.get_hcore()
        dm = mf.make_rdm1()
        one_electron = np.einsum("ij,ji->", dm[0] + dm[1], hcore).real
        self.assertTrue(mf.converged)
        self.assertLess(abs(energy - one_electron), 1.0e-7)


if __name__ == "__main__":
    unittest.main()
