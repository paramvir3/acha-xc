"""Differentiable long-range dispersion correction."""

from __future__ import annotations

import torch
from torch import nn


class LearnedDampedDispersion(nn.Module):
    """Trainable damped pairwise R^-6 long-range correction.

    This is intentionally compact. It provides a differentiable long-range term
    that can be trained or replaced by a production D3(BJ)/VV10-style model.
    """

    def __init__(
        self,
        max_atomic_number: int = 118,
        init_c6: float = 20.0,
        init_r0: float = 3.0,
        s6: float = 1.0,
    ) -> None:
        super().__init__()
        self.log_c6 = nn.Embedding(max_atomic_number + 1, 1)
        self.log_r0 = nn.Embedding(max_atomic_number + 1, 1)
        nn.init.constant_(self.log_c6.weight, torch.log(torch.tensor(init_c6)))
        nn.init.constant_(self.log_r0.weight, torch.log(torch.tensor(init_r0)))
        self.log_s6 = nn.Parameter(torch.log(torch.tensor(float(s6))))

    def forward(self, atomic_numbers: torch.Tensor, atom_positions: torch.Tensor) -> torch.Tensor:
        n_atoms = atomic_numbers.numel()
        if n_atoms < 2:
            return atom_positions.new_zeros(())
        pair_i, pair_j = torch.triu_indices(n_atoms, n_atoms, offset=1, device=atom_positions.device)
        zi = atomic_numbers.index_select(0, pair_i)
        zj = atomic_numbers.index_select(0, pair_j)
        c6_i = torch.exp(self.log_c6(zi).squeeze(-1))
        c6_j = torch.exp(self.log_c6(zj).squeeze(-1))
        r0_i = torch.exp(self.log_r0(zi).squeeze(-1))
        r0_j = torch.exp(self.log_r0(zj).squeeze(-1))
        c6 = torch.sqrt(c6_i * c6_j)
        r0 = r0_i + r0_j
        rij = torch.linalg.norm(
            atom_positions.index_select(0, pair_i) - atom_positions.index_select(0, pair_j),
            dim=-1,
        ).clamp_min(1.0e-8)
        s6 = torch.exp(self.log_s6)
        return -s6 * torch.sum(c6 / (rij.pow(6) + r0.pow(6)))
