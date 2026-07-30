"""Trainable functional cores assembled from the equation modules."""

from __future__ import annotations

import torch
from torch import nn

from .attention import (
    AtomCenteredFactorizedAttentionBlock,
    DenseDistanceWeightedSelfAttention,
    NonlocalIntegralAttention,
    ResidualMLP,
)
from .dispersion import LearnedDampedDispersion
from .energy import (
    B3LYPCoefficients,
    XCResult,
    constrained_enhancement_energy_density,
    enhanced_b3lyp_energy_density,
    integrate_xc_energy,
    paper2025_postprocess,
    spin_lda_xc_energy_density,
)
from .features import (
    density_features,
    preprocess_constrained_enhancement_features,
    preprocess_2025_features,
    preprocess_2026_correlation_features,
    preprocess_2026_exchange_features,
)
from .pair_density import (
    SparseSpinPairEnergyResult,
    SpinPairDensityResult,
    SpinResolvedPairDensityTransport,
)
from .low_rank import LowRankCouplingConstantTransport
from .radial_hole import (
    LocalRadialHoleTransport,
    RadialHoleBasis,
    make_radial_hole_basis,
)
from .xc_hole import NormalizedResidualHoleAttention


def _make_nonlocal_block(mode: str, hidden_dim: int, cutoff: float) -> nn.Module | None:
    if mode == "attf":
        return AtomCenteredFactorizedAttentionBlock(
            embedding_dim=hidden_dim,
            latent_dim=max(8, hidden_dim // 2),
            cutoff=cutoff,
        )
    if mode == "dense_integral":
        return NonlocalIntegralAttention(dim=hidden_dim, cutoff=cutoff)
    if mode == "dense_softmax":
        return DenseDistanceWeightedSelfAttention(dim=hidden_dim, cutoff=cutoff)
    if mode == "local":
        return None
    raise ValueError("nonlocal_mode must be 'attf', 'dense_integral', 'dense_softmax', or 'local'")


class _EnhancementBranch(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        nonlocal_block: nn.Module | None,
        num_layers: int = 2,
        max_enhancement: float = 2.273,
    ) -> None:
        super().__init__()
        self.max_enhancement = max_enhancement
        self.encoder = ResidualMLP(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            activation="silu",
        )
        self.nonlocal_block = nonlocal_block
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
        atom_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.encoder(x)
        if self.nonlocal_block is not None:
            if isinstance(self.nonlocal_block, AtomCenteredFactorizedAttentionBlock):
                if atom_positions is None:
                    raise ValueError("atom_positions are required for AtomCenteredFactorizedAttentionBlock")
                h = h + self.nonlocal_block(
                    h=h,
                    grid_positions=grid_positions,
                    atom_positions=atom_positions,
                    quadrature_weights=quadrature_weights,
                    rho=rho,
                )
            elif isinstance(self.nonlocal_block, NonlocalIntegralAttention):
                h = h + self.nonlocal_block(h, grid_positions, quadrature_weights)
            else:
                h = h + self.nonlocal_block(h, grid_positions)
        logits = self.decoder(h).squeeze(-1)
        # Bounded enhancement factor.  The bound is the local Lieb-Oxford
        # constant 2.273 rather than the arbitrary 2.0 used previously: the
        # tighter value is not an exact condition, and using the true bound
        # turns a numerical convenience into an enforced exact constraint.
        return self.max_enhancement / (1.0 + torch.exp(-logits / 2.0))


class Paper2025ADFunctionalCore(nn.Module):
    """Attention Density functional core from the 2025 paper."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        alpha_hf: float = 0.25,
        beta: float = 0.03,
        attention_cutoff: float | None = 2.3,
        kinetic_denominator: str = "stable_plus",
    ) -> None:
        super().__init__()
        self.alpha_hf = alpha_hf
        self.beta = beta
        self.kinetic_denominator = kinetic_denominator
        self.encoder = ResidualMLP(
            in_dim=4,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            activation="softplus",
        )
        self.attention = DenseDistanceWeightedSelfAttention(
            dim=hidden_dim,
            num_heads=1,
            cutoff=attention_cutoff,
            include_quadrature_weights=False,
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, 2),
        )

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
        hf_exchange_energy: torch.Tensor | float | None = None,
        dispersion_energy: torch.Tensor | float | None = None,
    ) -> XCResult:
        x = preprocess_2025_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            kinetic_denominator=self.kinetic_denominator,
        )
        h = self.encoder(x)
        h = h + self.attention(h, grid_positions)
        raw = self.decoder(h)
        h1 = torch.nn.functional.softplus(raw[..., 0])
        h2 = torch.nn.functional.softplus(raw[..., 1])
        f = density_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        eps_xc = paper2025_postprocess(h1=h1, h2=h2, rho=f.rho, zeta=f.zeta, beta=self.beta)
        return integrate_xc_energy(
            epsilon_xc=eps_xc,
            rho=f.rho,
            quadrature_weights=quadrature_weights,
            hf_exchange_energy=hf_exchange_energy,
            alpha=self.alpha_hf,
            dispersion_energy=dispersion_energy,
        )


class ConstrainedAttentionFunctionalCore(nn.Module):
    """Skala-like constrained enhancement functional with attention context.

    The scalar XC density is
    ``-Cx * (rho_up^(4/3) + rho_down^(4/3)) * F_theta``. A shared branch is
    evaluated in both spin orders and averaged to enforce spin-label symmetry.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 3,
        nonlocal_mode: str = "attf",
        attention_cutoff: float = 4.0,
        alpha_hf: float = 0.0,
        use_dispersion: bool = True,
        spin_symmetrize: bool = True,
    ) -> None:
        super().__init__()
        self.alpha_hf = alpha_hf
        self.use_dispersion = use_dispersion
        self.spin_symmetrize = spin_symmetrize
        self.branch = _EnhancementBranch(
            in_dim=7,
            hidden_dim=hidden_dim,
            nonlocal_block=_make_nonlocal_block(nonlocal_mode, hidden_dim, attention_cutoff),
            num_layers=num_layers,
        )
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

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
        f = density_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        x_ab, x_ba = preprocess_constrained_enhancement_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        factor_ab = self.branch(
            x_ab,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=f.rho,
            atom_positions=atom_positions,
        )
        if self.spin_symmetrize:
            factor_ba = self.branch(
                x_ba,
                grid_positions=grid_positions,
                quadrature_weights=quadrature_weights,
                rho=f.rho,
                atom_positions=atom_positions,
            )
            enhancement_factor = 0.5 * (factor_ab + factor_ba)
        else:
            enhancement_factor = factor_ab

        energy_density = constrained_enhancement_energy_density(
            rho_up=rho_up,
            rho_down=rho_down,
            enhancement_factor=enhancement_factor,
        )
        semilocal = torch.sum(energy_density * quadrature_weights)
        total = semilocal
        hf_tensor = None
        dispersion_energy = None
        if hf_exchange_energy is not None and self.alpha_hf != 0.0:
            hf_tensor = torch.as_tensor(
                hf_exchange_energy,
                dtype=semilocal.dtype,
                device=semilocal.device,
            )
            total = total + self.alpha_hf * hf_tensor
        if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            total = total + dispersion_energy
        epsilon_xc = energy_density / f.rho
        return XCResult(
            energy_density=energy_density,
            epsilon_xc=epsilon_xc,
            semilocal_xc_energy=semilocal,
            hf_exchange_energy=hf_tensor,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
        )


class ACHAFunctionalCore(nn.Module):
    """Adiabatic-Connection Hole Attention functional core.

    The model combines a constrained scalar enhancement backbone with a
    normalized zero-charge attention residual for the coupling-constant averaged
    exchange-correlation hole.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 3,
        nonlocal_mode: str = "attf",
        attention_cutoff: float = 4.0,
        alpha_hf: float = 0.0,
        use_dispersion: bool = True,
        spin_symmetrize: bool = True,
        hole_weight: float = 1.0,
        use_hole_residual: bool = True,
        hole_hidden_dim: int | None = None,
        hole_cutoff: float | None = None,
        hole_distance_gamma: float = 0.02,
        hole_coulomb_softening: float = 0.25,
        hole_amplitude_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.alpha_hf = alpha_hf
        self.use_dispersion = use_dispersion
        self.spin_symmetrize = spin_symmetrize
        self.hole_weight = hole_weight
        self.use_hole_residual = use_hole_residual
        self.branch = _EnhancementBranch(
            in_dim=7,
            hidden_dim=hidden_dim,
            nonlocal_block=_make_nonlocal_block(nonlocal_mode, hidden_dim, attention_cutoff),
            num_layers=num_layers,
        )
        if hole_hidden_dim is None:
            hole_hidden_dim = hidden_dim
        self.hole = (
            NormalizedResidualHoleAttention(
                in_dim=7,
                hidden_dim=hole_hidden_dim,
                num_layers=num_layers,
                distance_gamma=hole_distance_gamma,
                cutoff=hole_cutoff,
                coulomb_softening=hole_coulomb_softening,
                amplitude_scale=hole_amplitude_scale,
            )
            if use_hole_residual
            else None
        )
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

    def _enhancement_factor(
        self,
        x_ab: torch.Tensor,
        x_ba: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
        atom_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        factor_ab = self.branch(
            x_ab,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=rho,
            atom_positions=atom_positions,
        )
        if not self.spin_symmetrize:
            return factor_ab
        factor_ba = self.branch(
            x_ba,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=rho,
            atom_positions=atom_positions,
        )
        return 0.5 * (factor_ab + factor_ba)

    def _hole_energy(
        self,
        x_ab: torch.Tensor,
        x_ba: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.hole is None:
            return None
        hole_ab = self.hole(
            features=x_ab,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=rho,
            return_distributions=False,
        ).energy
        if not self.spin_symmetrize:
            return hole_ab
        hole_ba = self.hole(
            features=x_ba,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=rho,
            return_distributions=False,
        ).energy
        return 0.5 * (hole_ab + hole_ba)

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
        f = density_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        x_ab, x_ba = preprocess_constrained_enhancement_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        enhancement_factor = self._enhancement_factor(
            x_ab=x_ab,
            x_ba=x_ba,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=f.rho,
            atom_positions=atom_positions,
        )
        energy_density = constrained_enhancement_energy_density(
            rho_up=rho_up,
            rho_down=rho_down,
            enhancement_factor=enhancement_factor,
        )
        ce_energy = torch.sum(energy_density * quadrature_weights)
        hole_energy = self._hole_energy(
            x_ab=x_ab,
            x_ba=x_ba,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=f.rho,
        )
        weighted_hole_energy = None
        xc_energy = ce_energy
        if hole_energy is not None:
            weighted_hole_energy = self.hole_weight * hole_energy
            xc_energy = xc_energy + weighted_hole_energy

        total = xc_energy
        hf_tensor = None
        dispersion_energy = None
        if hf_exchange_energy is not None and self.alpha_hf != 0.0:
            hf_tensor = torch.as_tensor(
                hf_exchange_energy,
                dtype=xc_energy.dtype,
                device=xc_energy.device,
            )
            total = total + self.alpha_hf * hf_tensor
        if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            total = total + dispersion_energy
        return XCResult(
            energy_density=energy_density,
            epsilon_xc=energy_density / f.rho,
            semilocal_xc_energy=ce_energy,
            hf_exchange_energy=hf_tensor,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
            hole_residual_energy=weighted_hole_energy,
        )


class ACHAXCHoleFunctionalCore(nn.Module):
    """ACHA-XC v2 pair-density/hole-first functional core.

    The learned object is a positive spin-resolved coupling-constant-averaged
    pair density with exact discrete pair-density marginals. The XC hole and
    energy are derived from that pair density instead of being predicted as a
    free local energy density.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 3,
        sinkhorn_iterations: int = 120,
        range_separation_omega: float = 0.3,
        coulomb_softening: float = 0.25,
        pair_distance_gamma: float = 0.02,
        pair_logit_amplitude: float = 0.5,
        cusp_radius: float = 0.5,
        uniform_gate_scale: float = 4.0,
        use_opposite_spin_ueg_prior: bool = True,
        pair_cutoff: float | None = None,
        max_pair_neighbors: int | None = None,
        use_sparse_pair_transport: bool = False,
        sparse_pair_chunk_size: int = 512,
        use_uniform_limit_correction: bool = True,
        use_dispersion: bool = True,
    ) -> None:
        super().__init__()
        if use_sparse_pair_transport and pair_cutoff is None and max_pair_neighbors is None:
            raise ValueError(
                "sparse pair transport requires pair_cutoff or max_pair_neighbors"
            )
        if sparse_pair_chunk_size <= 0:
            raise ValueError("sparse_pair_chunk_size must be positive")
        self.use_uniform_limit_correction = use_uniform_limit_correction
        self.use_dispersion = use_dispersion
        self.use_sparse_pair_transport = use_sparse_pair_transport
        self.sparse_pair_chunk_size = sparse_pair_chunk_size
        self.pair_transport = SpinResolvedPairDensityTransport(
            in_dim=7,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            sinkhorn_iterations=sinkhorn_iterations,
            range_separation_omega=range_separation_omega,
            coulomb_softening=coulomb_softening,
            distance_gamma=pair_distance_gamma,
            logit_amplitude=pair_logit_amplitude,
            cusp_radius=cusp_radius,
            uniform_gate_scale=uniform_gate_scale,
            use_opposite_spin_ueg_prior=use_opposite_spin_ueg_prior,
            pair_cutoff=pair_cutoff,
            max_pair_neighbors=max_pair_neighbors,
        )
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

    def pair_density(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
    ) -> SpinPairDensityResult:
        features_up, features_down = preprocess_constrained_enhancement_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        return self.pair_transport(
            features_up=features_up,
            features_down=features_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
        )

    def sparse_pair_energy(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        grid_positions: torch.Tensor,
        quadrature_weights: torch.Tensor,
    ) -> SparseSpinPairEnergyResult:
        features_up, features_down = preprocess_constrained_enhancement_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        return self.pair_transport.forward_sparse_energy(
            features_up=features_up,
            features_down=features_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            chunk_size=self.sparse_pair_chunk_size,
        )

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
        if self.use_sparse_pair_transport:
            sparse_result = self.sparse_pair_energy(
                rho_up=rho_up,
                rho_down=rho_down,
                grad_rho_up=grad_rho_up,
                grad_rho_down=grad_rho_down,
                tau_up=tau_up,
                tau_down=tau_down,
                grid_positions=grid_positions,
                quadrature_weights=quadrature_weights,
            )
            total = sparse_result.pair_xc_energy
            semilocal = total
            if self.use_uniform_limit_correction:
                lda_xc_density = spin_lda_xc_energy_density(rho_up, rho_down)
                lda_total = torch.sum(lda_xc_density * quadrature_weights)
                correction_weight = sparse_result.uniform_limit_weight * (
                    1.0 - sparse_result.one_electron_weight
                )
                total = total + correction_weight * (lda_total - total)
                semilocal = lda_total
            dispersion_energy = None
            if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
                dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
                total = total + dispersion_energy
            # The screened backend returns a scalar energy only.  Previously a
            # uniform smear `E/sum(w)` was reported here, which is not an energy
            # density anywhere -- it is nonzero in vacuum and would mislead any
            # consumer that integrates or plots it.
            return XCResult(
                energy_density=None,
                epsilon_xc=None,
                semilocal_xc_energy=semilocal,
                hf_exchange_energy=None,
                dispersion_energy=dispersion_energy,
                total_xc_energy=total,
                hole_residual_energy=sparse_result.residual_pair_xc_energy,
            )

        pair_result = self.pair_density(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
        )
        energy_density = pair_result.grid_xc_energy_density
        total = pair_result.pair_xc_energy
        semilocal = torch.sum(energy_density * quadrature_weights)
        if self.use_uniform_limit_correction:
            lda_xc_density = spin_lda_xc_energy_density(rho_up, rho_down)
            correction_weight = pair_result.uniform_limit_weight * (1.0 - pair_result.one_electron_weight)
            energy_density = energy_density + correction_weight * (lda_xc_density - energy_density)
            total = torch.sum(energy_density * quadrature_weights)
            semilocal = torch.sum(lda_xc_density * quadrature_weights)
        dispersion_energy = None
        if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            total = total + dispersion_energy
        rho = torch.clamp(rho_up + rho_down, min=torch.finfo(rho_up.dtype).eps)
        return XCResult(
            energy_density=energy_density,
            epsilon_xc=energy_density / rho,
            semilocal_xc_energy=semilocal,
            hf_exchange_energy=None,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
            hole_residual_energy=pair_result.residual_pair_xc_energy,
        )


class ACHALowRankFunctionalCore(nn.Module):
    r"""ACHA-XC v3: coupling-constant low-rank pair transport.  **Legacy.**

    The model returns ``E_pair - E_H`` as its XC energy.  When a physical
    Hartree energy is supplied by an electronic-structure host, that same
    Hartree definition is used in the subtraction, which makes the one-electron
    self-interaction cancel against the host's own Coulomb matrix exactly.  That
    property is genuinely elegant and is why the class is retained.

    It is nevertheless **not** the recommended model, and must not be used for
    production benchmarking.  Three defects are structural, not trainable:

    #. **Size inconsistency.**  The Sinkhorn row target
       ``m_{i sigma}(N_{sigma'} - delta)`` uses the *global* electron count, so
       an electron on fragment ``A`` is forced to pair with electrons on a
       distant fragment ``B``.  Measured on two fragments at 50/500/5000 bohr:
       ``+629/+644/+646`` kcal/mol, saturating rather than decaying.
    #. **No uniform-gas limit, for any parameter value.**  For a uniform density
       every feature is identical at every grid point, so ``Phi_i`` is the same
       vector everywhere, the kernel is exactly rank one, Sinkhorn returns the
       uncorrelated product and ``E_xc = -E_H/N`` -- the Fermi-Amaldi value --
       independent of ``theta``.  Measured at ``r_s = 1.24``: ``-1.873`` Ha
       against the LSDA ``-3.394`` Ha, identical across random seeds.
    #. **Hartree quadrature cancellation.**  ``E_pair`` and ``E_H`` are both
       ``O(10-100)`` Ha and are differenced to obtain an ``O(1)`` Ha ``E_xc``.
       A Becke grid cannot deliver that: for H2O the grid Hartree energy is off
       by ``-7.7`` kcal/mol even on an unpruned level-4 grid (105k points), and
       by ``+40`` to ``+5949`` kcal/mol with PySCF's default pruning.

    Use :class:`ACHARadialHoleFunctional` (v4) instead: it satisfies all three
    conditions exactly and costs ``O(N K)`` rather than ``O(N^2)``.
    """

    uses_external_hartree = True

    def __init__(
        self,
        hidden_dim: int = 128,
        rank: int = 24,
        num_layers: int = 2,
        n_coupling_nodes: int = 3,
        sinkhorn_iterations: int = 300,
        marginal_tolerance: float = 2.0e-6,
        integer_spin_tolerance: float = 1.0e-2,
        coulomb_chunk_size: int = 512,
        use_dispersion: bool = False,
    ) -> None:
        super().__init__()
        self.use_dispersion = use_dispersion
        self.transport = LowRankCouplingConstantTransport(
            in_dim=7,
            hidden_dim=hidden_dim,
            rank=rank,
            num_layers=num_layers,
            n_coupling_nodes=n_coupling_nodes,
            sinkhorn_iterations=sinkhorn_iterations,
            marginal_tolerance=marginal_tolerance,
            integer_spin_tolerance=integer_spin_tolerance,
            coulomb_chunk_size=coulomb_chunk_size,
        )
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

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
        hartree_energy: torch.Tensor | float | None = None,
    ) -> XCResult:
        del hf_exchange_energy
        features_up, features_down = preprocess_constrained_enhancement_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        result = self.transport(
            features_up=features_up,
            features_down=features_down,
            rho_up=rho_up,
            rho_down=rho_down,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            atom_positions=atom_positions,
        )
        if hartree_energy is None:
            hartree = result.hartree_energy
        else:
            hartree = torch.as_tensor(
                hartree_energy,
                dtype=result.pair_interaction_energy.dtype,
                device=result.pair_interaction_energy.device,
            )
        total = result.pair_interaction_energy - hartree
        dispersion_energy = None
        if self.dispersion is not None and atom_positions is not None and atomic_numbers is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            total = total + dispersion_energy
        # v3 has no pointwise energy density: its energy is a grid-pair
        # contraction.  Reporting a uniform smear would be actively misleading.
        return XCResult(
            energy_density=None,
            epsilon_xc=None,
            semilocal_xc_energy=total,
            hf_exchange_energy=None,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
            pair_interaction_energy=result.pair_interaction_energy,
            hartree_energy=hartree,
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
        nonlocal_mode: str = "attf",
        attention_cutoff: float = 4.0,
        n_coupling_nodes: int = 3,
        gate_scale: float = 4.0,
        max_log_scale: float = 0.5,
        deviation_scale: float = 0.35,
        basis: RadialHoleBasis | None = None,
        enforce_lieb_oxford: bool = True,
        exchange_only: bool = False,
        use_dispersion: bool = True,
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
            hf_exchange_energy=None,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
            hole_residual_energy=result.xc_energy - result.baseline_xc_energy,
        )


class Paper2026B3LYPAttFFunctionalCore(nn.Module):
    """2026 B3LYP-enhancement functional with attention-based nonlocal context."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        coefficients: B3LYPCoefficients | None = None,
        nonlocal_mode: str = "attf",
        attention_cutoff: float = 4.0,
        use_dispersion: bool = True,
    ) -> None:
        super().__init__()
        self.coefficients = coefficients or B3LYPCoefficients()
        self.use_dispersion = use_dispersion
        exchange_block_up = self._make_nonlocal_block(nonlocal_mode, hidden_dim, attention_cutoff)
        exchange_block_down = self._make_nonlocal_block(nonlocal_mode, hidden_dim, attention_cutoff)
        corr_block = self._make_nonlocal_block(nonlocal_mode, hidden_dim, attention_cutoff)
        self.exchange_up = _EnhancementBranch(3, hidden_dim, exchange_block_up, num_layers=num_layers)
        self.exchange_down = _EnhancementBranch(3, hidden_dim, exchange_block_down, num_layers=num_layers)
        self.correlation = _EnhancementBranch(4, hidden_dim, corr_block, num_layers=num_layers)
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

    @staticmethod
    def _make_nonlocal_block(mode: str, hidden_dim: int, cutoff: float) -> nn.Module | None:
        return _make_nonlocal_block(mode, hidden_dim, cutoff)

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
        atom_positions: torch.Tensor,
        atomic_numbers: torch.Tensor | None,
        slater_x_up: torch.Tensor,
        slater_x_down: torch.Tensor,
        b88_x_up: torch.Tensor,
        b88_x_down: torch.Tensor,
        vwn_c: torch.Tensor,
        lyp_c: torch.Tensor,
        hf_exchange_energy: torch.Tensor | float | None = None,
    ) -> XCResult:
        f = density_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        x_exchange = preprocess_2026_exchange_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        x_corr = preprocess_2026_correlation_features(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
        )
        fx_up = self.exchange_up(
            x_exchange[..., 0, :],
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=f.rho,
            atom_positions=atom_positions,
        )
        fx_down = self.exchange_down(
            x_exchange[..., 1, :],
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=f.rho,
            atom_positions=atom_positions,
        )
        fc = self.correlation(
            x_corr,
            grid_positions=grid_positions,
            quadrature_weights=quadrature_weights,
            rho=f.rho,
            atom_positions=atom_positions,
        )
        energy_density = enhanced_b3lyp_energy_density(
            exchange_factor_up=fx_up,
            exchange_factor_down=fx_down,
            correlation_factor=fc,
            slater_x_up=slater_x_up,
            slater_x_down=slater_x_down,
            b88_x_up=b88_x_up,
            b88_x_down=b88_x_down,
            vwn_c=vwn_c,
            lyp_c=lyp_c,
            coefficients=self.coefficients,
        )
        semilocal = torch.sum(energy_density * quadrature_weights)
        dispersion_energy = None
        total = semilocal
        hf_tensor = None
        if hf_exchange_energy is not None:
            hf_tensor = torch.as_tensor(
                hf_exchange_energy,
                dtype=semilocal.dtype,
                device=semilocal.device,
            )
            total = total + self.coefficients.hf_alpha * hf_tensor
        if self.dispersion is not None and atomic_numbers is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            total = total + dispersion_energy
        return XCResult(
            energy_density=energy_density,
            epsilon_xc=None,
            semilocal_xc_energy=semilocal,
            hf_exchange_energy=hf_tensor,
            dispersion_energy=dispersion_energy,
            total_xc_energy=total,
        )
