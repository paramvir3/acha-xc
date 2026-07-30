"""Density feature preprocessing from the attached attention-DFT papers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import DEFAULT_EPS


@dataclass(frozen=True)
class DensityFeatures:
    """Shared semilocal quantities derived from spin densities."""

    rho: torch.Tensor
    zeta: torch.Tensor
    gamma_uu: torch.Tensor
    gamma_dd: torch.Tensor
    gamma_ud: torch.Tensor
    grad_norm: torch.Tensor
    tau_total: torch.Tensor


def _pow_positive(x: torch.Tensor, exponent: float, eps: float) -> torch.Tensor:
    return torch.clamp(x, min=eps).pow(exponent)


def _safe_log(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=eps))


def density_features(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> DensityFeatures:
    """Compute spin density invariants used by both papers.

    Shapes:
        rho_up, rho_down, tau_up, tau_down: ``[..., N]`` or ``[N]``
        grad_rho_up, grad_rho_down: matching ``[..., N, 3]`` or ``[N, 3]``
    """

    rho = torch.clamp(rho_up + rho_down, min=eps)
    # Standard convention zeta = (n_up - n_down)/n.  The 2025/2026 sources
    # print the opposite sign; every consumer here uses functions even in
    # zeta, so the two agree numerically, but a single convention is kept so
    # that any future odd-in-zeta term is correct by default.  This now
    # matches `energy.lda_correlation_per_particle_pz81` and
    # `radial_hole.semilocal_invariants`.
    zeta = torch.clamp((rho_up - rho_down) / rho, min=-1.0 + eps, max=1.0 - eps)
    gamma_uu = (grad_rho_up * grad_rho_up).sum(dim=-1)
    gamma_dd = (grad_rho_down * grad_rho_down).sum(dim=-1)
    gamma_ud = (grad_rho_up * grad_rho_down).sum(dim=-1)
    grad_total = grad_rho_up + grad_rho_down
    grad_norm = torch.linalg.norm(grad_total, dim=-1)
    tau_total = torch.clamp(tau_up + tau_down, min=eps)
    return DensityFeatures(
        rho=rho,
        zeta=zeta,
        gamma_uu=gamma_uu,
        gamma_dd=gamma_dd,
        gamma_ud=gamma_ud,
        grad_norm=grad_norm,
        tau_total=tau_total,
    )


def preprocess_2025_features(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
    kinetic_denominator: str = "stable_plus",
) -> torch.Tensor:
    """Return the 2025 paper input vector ``x(r)``.

    The 2025 appendix prints a minus in the kinetic denominator. That form is
    singular at zero spin polarization and is not spin-swap invariant. The
    default uses the 2026 plus denominator, while ``published_minus`` keeps the
    literal printed expression and raises if it would make the log undefined.
    """

    f = density_features(
        rho_up=rho_up,
        rho_down=rho_down,
        grad_rho_up=grad_rho_up,
        grad_rho_down=grad_rho_down,
        tau_up=tau_up,
        tau_down=tau_down,
        eps=eps,
    )
    one_plus = torch.clamp(1.0 + f.zeta, min=eps)
    one_minus = torch.clamp(1.0 - f.zeta, min=eps)
    spin_scaling_43 = 0.5 * (one_plus.pow(4.0 / 3.0) + one_minus.pow(4.0 / 3.0))
    reduced_gradient = f.grad_norm / (_pow_positive(f.rho, 4.0 / 3.0, eps) + eps)

    if kinetic_denominator == "stable_plus":
        ds = one_plus.pow(5.0 / 3.0) + one_minus.pow(5.0 / 3.0)
    elif kinetic_denominator == "published_minus":
        ds = one_plus.pow(5.0 / 3.0) - one_minus.pow(5.0 / 3.0)
        denom_probe = _pow_positive(f.rho, 5.0 / 3.0, eps) * ds
        if torch.any(denom_probe <= eps):
            raise ValueError(
                "The published-minus 2025 kinetic denominator is non-positive "
                "for this density. Use kinetic_denominator='stable_plus' for "
                "SCF-safe preprocessing."
            )
    else:
        raise ValueError("kinetic_denominator must be 'stable_plus' or 'published_minus'")

    kinetic_ratio = f.tau_total / (_pow_positive(f.rho, 5.0 / 3.0, eps) * ds + eps)

    return torch.stack(
        [
            _safe_log(_pow_positive(f.rho, 1.0 / 3.0, eps), eps),
            _safe_log(spin_scaling_43, eps),
            _safe_log(reduced_gradient, eps),
            _safe_log(kinetic_ratio, eps),
        ],
        dim=-1,
    )


def preprocess_2026_exchange_features(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Return per-spin exchange inputs from Appendix A, Eqs. A3-A5.

    Output shape is ``[..., N, 2, 3]``. The spin axis order is up, down.
    """

    rho = torch.stack([rho_up, rho_down], dim=-1)
    gamma = torch.stack(
        [
            (grad_rho_up * grad_rho_up).sum(dim=-1),
            (grad_rho_down * grad_rho_down).sum(dim=-1),
        ],
        dim=-1,
    )
    tau = torch.stack([tau_up, tau_down], dim=-1)
    x1 = _safe_log(_pow_positive(rho, 1.0 / 3.0, eps), eps)
    x2 = _safe_log(torch.sqrt(torch.clamp(gamma, min=0.0)) + eps, eps)
    x3 = _safe_log(tau + eps, eps)
    return torch.stack([x1, x2, x3], dim=-1)


def preprocess_2026_correlation_features(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Return spin-averaged correlation inputs from Appendix A, Eqs. A6-A11."""

    f = density_features(
        rho_up=rho_up,
        rho_down=rho_down,
        grad_rho_up=grad_rho_up,
        grad_rho_down=grad_rho_down,
        tau_up=tau_up,
        tau_down=tau_down,
        eps=eps,
    )
    one_plus = torch.clamp(1.0 + f.zeta, min=eps)
    one_minus = torch.clamp(1.0 - f.zeta, min=eps)
    total_gamma = torch.clamp(f.gamma_uu + f.gamma_dd + 2.0 * f.gamma_ud, min=0.0)
    rho_one_third_eps = _pow_positive(f.rho, 1.0 / 3.0, eps) + eps
    s = torch.sqrt(total_gamma) / rho_one_third_eps.pow(4)
    spin_scaling = 0.5 * (one_plus.pow(4.0 / 3.0) + one_minus.pow(4.0 / 3.0))
    ds = one_plus.pow(5.0 / 3.0) + one_minus.pow(5.0 / 3.0)
    t = (f.tau_total + eps) / (rho_one_third_eps.pow(5) * (ds + eps))

    return torch.stack(
        [
            _safe_log(_pow_positive(f.rho, 1.0 / 3.0, eps), eps),
            _safe_log(s + eps, eps),
            _safe_log(spin_scaling, eps),
            _safe_log(t + eps, eps),
        ],
        dim=-1,
    )


def preprocess_constrained_enhancement_features(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Skala-style log meta-GGA inputs in both spin orders.

    The feature order is
    ``rho_up, rho_down, gamma_uu, gamma_dd, tau_up, tau_down, gamma_total``.
    The second return value applies the up/down spin permutation. Averaging a
    shared network over both orders enforces spin-label invariance of the scalar
    XC energy.
    """

    gamma_uu = (grad_rho_up * grad_rho_up).sum(dim=-1)
    gamma_dd = (grad_rho_down * grad_rho_down).sum(dim=-1)
    grad_total = grad_rho_up + grad_rho_down
    gamma_total = (grad_total * grad_total).sum(dim=-1)
    raw = torch.stack(
        [
            rho_up,
            rho_down,
            gamma_uu,
            gamma_dd,
            tau_up,
            tau_down,
            gamma_total,
        ],
        dim=-1,
    )
    features_ab = torch.log(torch.abs(raw) + eps)
    permutation = torch.tensor([1, 0, 3, 2, 5, 4, 6], dtype=torch.long, device=raw.device)
    features_ba = features_ab.index_select(dim=-1, index=permutation)
    return features_ab, features_ba
