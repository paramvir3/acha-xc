import unittest

import torch

from attn_dft import assemble_gks_xc_matrix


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


if __name__ == "__main__":
    unittest.main()
