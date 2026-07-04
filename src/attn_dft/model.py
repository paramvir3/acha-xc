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
)
from .features import (
    density_features,
    preprocess_constrained_enhancement_features,
    preprocess_2025_features,
    preprocess_2026_correlation_features,
    preprocess_2026_exchange_features,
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
    ) -> None:
        super().__init__()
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
        return 2.0 / (1.0 + torch.exp(-logits / 2.0))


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
