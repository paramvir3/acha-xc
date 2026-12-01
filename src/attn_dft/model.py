"""The ACHA-XC functional core."""

from __future__ import annotations

import torch
from torch import nn

from .attention import AtomCenteredFactorizedAttentionBlock
from .dispersion import LearnedDampedDispersion
from .energy import XCResult
from .radial_hole import (
    LocalRadialHoleTransport,
    RadialHoleBasis,
    make_radial_hole_basis,
)


class ACHARadialHoleFunctional(nn.Module):
    r"""ACHA-XC v4: the recommended model.

    The learned object is the coupling-constant-averaged exchange-correlation
    hole in **relative coordinates**, :math:`\bar h^{\sigma\sigma'}(\mathbf r,u)`,
    expanded in a fixed unit-charge radial basis with per-point coefficients
    supplied by the attention stack.  Compared with the grid-pair transport of
    v2/v3 this changes the complexity class and repairs three exact conditions:

    ======================================  ============  ============
    property                                v3            v4
    ======================================  ============  ============
    hole normalization                      exact         exact
    same-spin Pauli on-top                  exact         exact
    opposite-spin cusp                      diagnostic    enforced
    uniform-gas limit                       **violated**  exact
    size consistency                        **violated**  exact
    Lieb-Oxford bound                       not imposed   enforced
    exchange uniform scaling                broken        exact
    cost                                    ``O(N^2)``    ``O(N K)``
    Hartree-cancellation quadrature error   fatal         absent
    ======================================  ============  ============

    The one property v3 has exactly and v4 does not is the one-electron
    self-interaction cancellation ``E_xc = -E_H``: a hole that is local in
    ``u`` cannot reproduce ``\bar h(\mathbf r,u) = -n(\mathbf r+\mathbf u)``
    for an arbitrary one-electron density.  In v4 the one-electron limit is a
    *trained* condition, driven by the iso-orbital indicator ``alpha``, and is
    reported honestly by :mod:`attn_dft.stages`.
    """

    uses_external_hartree = False

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 3,
        nonlocal_mode: str = "local",
        attention_cutoff: float = 4.0,
        n_coupling_nodes: int = 3,
        gate_scale: float = 4.0,
        max_log_scale: float = 0.5,
        deviation_scale: float = 0.15,
        basis: RadialHoleBasis | None = None,
        enforce_lieb_oxford: bool = True,
        exchange_only: bool = False,
        use_dispersion: bool = False,
    ) -> None:
        super().__init__()
        if nonlocal_mode not in {"attf", "local"}:
            raise ValueError(
                "v4 supports 'attf' (strictly local, size consistent) or 'local'. "
                "Grid-global softmax attention is not size consistent and is not "
                "offered here."
            )
        self.nonlocal_mode = nonlocal_mode
        self.use_dispersion = use_dispersion
        nonlocal_block = (
            AtomCenteredFactorizedAttentionBlock(
                embedding_dim=hidden_dim,
                latent_dim=max(8, hidden_dim // 2),
                cutoff=attention_cutoff,
            )
            if nonlocal_mode == "attf"
            else None
        )
        self.transport = LocalRadialHoleTransport(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            basis=basis if basis is not None else make_radial_hole_basis(),
            gate_scale=gate_scale,
            max_log_scale=max_log_scale,
            deviation_scale=deviation_scale,
            n_coupling_nodes=n_coupling_nodes,
            nonlocal_block=nonlocal_block,
            enforce_lieb_oxford=enforce_lieb_oxford,
            exchange_only=exchange_only,
        )
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

    @property
    def pointwise(self) -> bool:
        """Whether the energy is a sum of per-point terms, ``E = sum_i w_i e(x_i)``.

        True without a nonlocal block.  The SCF path then evaluates the grid in
        independent blocks, which bounds memory and gives the same energy and
        potential; a nonlocal model must see the whole grid at once.
        """

        return self.transport.nonlocal_block is None

    def hole(self, **kwargs):
        """Return the full :class:`~attn_dft.radial_hole.RadialHoleResult`."""

        return self.transport(**kwargs)

    def forward(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        atom_positions: torch.Tensor | None = None,
        atomic_numbers: torch.Tensor | None = None,
        hf_exchange_energy: torch.Tensor | float | None = None,
    ) -> XCResult:
        del hf_exchange_energy
        use_nonlocal = self.transport.nonlocal_block is not None and atom_positions is not None
        result = self.transport(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            quadrature_weights=quadrature_weights,
            grid_positions=grid_positions if use_nonlocal else None,
            atom_positions=atom_positions if use_nonlocal else None,
        )
        total = result.xc_energy
        dispersion_energy = None
        if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            total = total + dispersion_energy
        rho = torch.clamp(rho_up + rho_down, min=torch.finfo(rho_up.dtype).eps)
        return XCResult(
            energy_density=result.xc_energy_density,
            epsilon_xc=result.xc_energy_density / rho,
            semilocal_xc_energy=result.xc_energy,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
            hole_residual_energy=result.xc_energy - result.baseline_xc_energy,
            feasible_step=result.feasible_step,
        )
