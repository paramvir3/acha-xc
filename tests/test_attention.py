import math
import unittest

import torch

from attn_dft.attention import (
    AtomCenteredFactorizedAttentionBlock,
    DenseDistanceWeightedSelfAttention,
    NonlocalIntegralAttention,
)
from attn_dft.kernels import exp_cubic_distance_kernel, pairwise_distances


def _set_identity(linear):
    with torch.no_grad():
        linear.weight.zero_()
        rows, cols = linear.weight.shape
        linear.weight[: min(rows, cols), : min(rows, cols)] = torch.eye(min(rows, cols))


class AttentionEquationTests(unittest.TestCase):
    def test_dense_distance_weighted_attention_matches_manual_equation(self):
        h = torch.tensor([[1.0, 0.5], [-0.5, 1.0], [0.25, -1.0]])
        pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        block = DenseDistanceWeightedSelfAttention(
            dim=2,
            temperature=1.0,
            cutoff=None,
            distance_gamma=0.5,
        )
        _set_identity(block.q_proj)
        _set_identity(block.k_proj)
        _set_identity(block.v_proj)
        _set_identity(block.out_proj)
        out, attn = block(h, pos, return_attention=True)

        scores = h @ h.T
        manual_attn = torch.softmax(scores, dim=-1)
        manual_attn = manual_attn * exp_cubic_distance_kernel(pairwise_distances(pos), gamma=0.5)
        manual_out = manual_attn @ h
        self.assertTrue(torch.allclose(attn.squeeze(0), manual_attn, atol=1.0e-6))
        self.assertTrue(torch.allclose(out, manual_out, atol=1.0e-6))

    def test_nonlocal_integral_attention_matches_manual_equation(self):
        h = torch.tensor([[1.0, 0.5], [-0.5, 1.0], [0.25, -1.0]])
        pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        weights = torch.tensor([0.2, 0.3, 0.5])
        block = NonlocalIntegralAttention(dim=2, cutoff=None, distance_gamma=0.5)
        _set_identity(block.q_proj)
        _set_identity(block.k_proj)
        _set_identity(block.v_proj)
        _set_identity(block.out_proj)
        out = block(h, pos, weights)
        sim = h @ h.T
        kernel = exp_cubic_distance_kernel(pairwise_distances(pos), gamma=0.5)
        manual = (sim * kernel * weights.unsqueeze(0)) @ h
        self.assertTrue(torch.allclose(out, manual, atol=1.0e-6))

    def test_atom_centered_block_is_translation_invariant_and_differentiable(self):
        torch.manual_seed(8)
        n = 9
        h = torch.randn(n, 6, requires_grad=True)
        grid = torch.randn(n, 3)
        atoms = torch.tensor([[0.0, 0.0, 0.0], [1.5, -0.5, 0.25]])
        weights = torch.rand(n) + 0.1
        rho = torch.rand(n) + 0.2
        block = AtomCenteredFactorizedAttentionBlock(embedding_dim=6, latent_dim=4, cutoff=5.0)
        out = block(h, grid, atoms, weights, rho)
        shift = torch.tensor([3.0, -2.0, 0.5])
        shifted = block(h, grid + shift, atoms + shift, weights, rho)
        self.assertTrue(torch.allclose(out, shifted, atol=1.0e-6, rtol=1.0e-6))
        loss = out.pow(2).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertGreater(float(h.grad.abs().sum()), 0.0)

    def test_atom_centered_block_rotation_invariance_on_scalar_messages(self):
        torch.manual_seed(9)
        n = 6
        h = torch.randn(n, 5)
        grid = torch.randn(n, 3)
        atoms = torch.tensor([[0.2, -0.1, 0.0], [1.0, 0.4, -0.3]])
        weights = torch.rand(n) + 0.1
        rho = torch.rand(n) + 0.2
        theta = math.pi / 3.0
        rot = torch.tensor(
            [
                [math.cos(theta), -math.sin(theta), 0.0],
                [math.sin(theta), math.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=grid.dtype,
        )
        block = AtomCenteredFactorizedAttentionBlock(embedding_dim=5, latent_dim=4, cutoff=5.0)
        out = block(h, grid, atoms, weights, rho)
        rotated = block(h, grid @ rot.T, atoms @ rot.T, weights, rho)
        self.assertTrue(torch.allclose(out, rotated, atol=5.0e-5, rtol=5.0e-5))


if __name__ == "__main__":
    unittest.main()
