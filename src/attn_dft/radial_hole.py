r"""ACHA-XC v4: local coupling-constant-averaged XC hole in relative coordinates.

Why this replaces grid-pair transport
-------------------------------------
The v2/v3 models represent the pair density on the *grid-pair* index ``(i,j)``.
That choice forces three defects that no amount of training can remove:

* the Sinkhorn marginal ``sum_j Gamma_{i sigma, j sigma'} = m_{i sigma}
  (N_{sigma'} - delta)`` uses the **global** electron count, so two fragments at
  infinite separation share pair mass and the functional is not size consistent;
* the pair energy is contracted against ``1/|r_i-r_j|`` on a Becke grid and a
  Hartree energy of the same magnitude is subtracted, so chemical accuracy is
  destroyed by quadrature error;
* the transport costs ``O(N_grid^2)``.

This module represents the same physical object -- the coupling-constant
averaged exchange-correlation hole -- in **relative coordinates**,

.. math::

    \bar h^{\sigma\sigma'}(\mathbf r, u), \qquad u = |\mathbf r' - \mathbf r|,

spherically averaged in ``u``.  Every exact condition then becomes a *pointwise
linear constraint* on a small coefficient vector, and the ``u`` integral is done
analytically.  The result is ``O(N_grid K)`` with ``K ~ 12``, is manifestly size
consistent, needs no pair quadrature, and reduces **exactly** to LSDA when the
inhomogeneity gate vanishes.

Representation
--------------
With a per-point, per-source-spin length scale :math:`\lambda_\sigma(\mathbf r)`
and :math:`x = u/\lambda_\sigma`,

.. math::

    \bar h^{\sigma\sigma}(\mathbf r,u)
      &= \frac{1}{\lambda_\sigma^3}\sum_k C_k^{\sigma\sigma}(\mathbf r) B_k(x), \\
    \bar h^{\sigma\sigma'}(\mathbf r,u)
      &= \frac{\chi_{\sigma'}(\mathbf r)}{\lambda_\sigma^3}
         \sum_k C_k^{\sigma\sigma'}(\mathbf r) B_k(x),
         \qquad \sigma'\neq\sigma,\ \ \chi_{\sigma'}=n_{\sigma'}/n .

Every basis function carries unit charge,
:math:`4\pi\int_0^\infty x^2B_k(x)dx=1`, with moments

.. math::
    \mu_k = 4\pi\!\int_0^\infty\! xB_k\,dx,\quad b_k=B_k(0),\quad b'_k=B'_k(0).

Exact conditions as linear constraints
--------------------------------------
=================================  ==========================================
condition                          constraint on ``C``
=================================  ==========================================
same-spin hole charge ``-1``       ``sum_k C_k = -1``
same-spin Pauli on-top             ``sum_k C_k b_k = -\ell^3/(6\pi^2)``
opposite-spin hole charge ``0``    ``sum_k C_k = 0``
opposite-spin cusp ratio           ``sum_k C_k[b'_k-\kappa\lambda b_k]
                                    = \kappa n \lambda^4``
=================================  ==========================================

The same-spin rows contain **no density** -- with
:math:`\lambda_\sigma=\ell/k_{F\sigma}` one has
:math:`n_\sigma\lambda_\sigma^3=\ell^3/(6\pi^2)`.  Hence if the same-spin
coefficients depend only on scaling-invariant descriptors, the same-spin channel
obeys :math:`E_x[n_\gamma]=\gamma E_x[n]` **exactly**.

Energy
------
.. math::

    E_{\rm xc}
      = \tfrac12\sum_\sigma\int d\mathbf r\,\frac{n_\sigma}{\lambda_\sigma}
        \Big[\sum_k C_k^{\sigma\sigma}\mu_k
           + \chi_{\bar\sigma}\sum_k C_k^{\sigma\bar\sigma}\mu_k\Big].

No pair quadrature, no softened Coulomb kernel, no Hartree subtraction.

Guarantees, for every parameter value
-------------------------------------
#. hole charge, Pauli on-top and cusp ratio hold pointwise and exactly;
#. ``G(s,alpha)=0``  =>  ``E_xc = E_xc^{LSDA}`` exactly (uniform-gas limit);
#. size consistency, because nothing depends on a global electron count;
#. the local Lieb-Oxford bound ``e_xc >= 2.273 e_x^{LDA}`` when enabled;
#. exact spin-label symmetry, from a shared network evaluated in both spin
   orders.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from .constants import DEFAULT_EPS, PI

# Fermi-hole shape in the scaled variable x = k_F u:
#
#   f(x) = 3 j_1(x)/x = 3(sin x - x cos x)/x^3,   s_F(x) = f(x)^2/(6 pi^2)
#
# With  int_0^inf j_l(x)^2 dx = pi/(2(2l+1))  and  int_0^inf j_l(x)^2/x dx =
# 1/(2 l(l+1)):
#     4 pi int x^2 s_F dx = 4 pi * 9 * (pi/6) / (6 pi^2) = 1        (unit charge)
#     4 pi int x   s_F dx = 4 pi * 9 * (1/4) / (6 pi^2)  = 3/(2 pi)
#             s_F(0)      = 1/(6 pi^2)
#            s_F'(0)      = 0,   since f(x)^2 = 1 - x^2/5 + O(x^4)
FERMI_ENERGY_MOMENT = 3.0 / (2.0 * PI)
FERMI_ON_TOP = 1.0 / (6.0 * PI**2)

#: Local Lieb-Oxford constant, ``e_xc(r) >= F_max e_x^{LDA}(n(r))``.
LIEB_OXFORD_FACTOR = 2.273

_CHANNELS = ("uu", "dd", "ud", "du")


def gauss_legendre_coupling_constants(
    n_nodes: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Gauss-Legendre quadrature nodes and weights on ``[0, 1]``.

    Used for the adiabatic-connection average
    ``\bar P = \int_0^1 P_\lambda d\lambda \approx \sum_q w_q P_{\lambda_q}``
    and, here, for the coupling-averaged cusp target of
    :func:`coupling_averaged_cusp_ratio`.
    """

    if n_nodes == 1:
        nodes = torch.tensor([0.5], dtype=dtype, device=device)
        weights = torch.tensor([1.0], dtype=dtype, device=device)
    elif n_nodes == 2:
        nodes = torch.tensor(
            [0.2113248654051871, 0.7886751345948129], dtype=dtype, device=device
        )
        weights = torch.tensor([0.5, 0.5], dtype=dtype, device=device)
    elif n_nodes == 3:
        nodes = torch.tensor(
            [0.1127016653792583, 0.5, 0.8872983346207417], dtype=dtype, device=device
        )
        weights = torch.tensor(
            [0.2777777777777778, 0.4444444444444444, 0.2777777777777778],
            dtype=dtype,
            device=device,
        )
    elif n_nodes == 4:
        nodes = torch.tensor(
            [0.0694318442029737, 0.3300094782075719, 0.6699905217924281, 0.9305681557970262],
            dtype=dtype,
            device=device,
        )
        weights = torch.tensor(
            [0.1739274225687269, 0.3260725774312731, 0.3260725774312731, 0.1739274225687269],
            dtype=dtype,
            device=device,
        )
    else:
        raise ValueError("n_nodes must be one of 1, 2, 3, or 4")
    return nodes, weights


def fermi_hole_shape_factor(x: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Return ``f(x) = 3 j_1(x)/x`` with a stable small-``x`` series."""

    x2 = x.pow(2)
    small = x.abs() < 1.0e-3
    series = 1.0 - x2 / 10.0 + x2.pow(2) / 280.0
    regular = 3.0 * (torch.sin(x) - x * torch.cos(x)) / torch.clamp(x.pow(3), min=eps)
    return torch.where(small, series, regular)


@dataclass(frozen=True)
class RadialHoleBasis:
    """Unit-charge radial basis with analytic energy, on-top and cusp moments."""

    energy_moment: torch.Tensor
    on_top: torch.Tensor
    on_top_slope: torch.Tensor
    kinds: tuple[str, ...]
    exponents: torch.Tensor

    @property
    def size(self) -> int:
        return int(self.energy_moment.shape[0])

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate every basis function on ``x``; shape ``x.shape + (K,)``."""

        columns = []
        for kind, beta in zip(self.kinds, self.exponents):
            beta = beta.to(dtype=x.dtype, device=x.device)
            if kind == "fermi":
                columns.append(fermi_hole_shape_factor(x).pow(2) / (6.0 * PI**2))
            elif kind == "gaussian":
                columns.append((beta / PI).pow(1.5) * torch.exp(-beta * x.pow(2)))
            elif kind == "shell_gaussian":
                norm = 2.0 * beta.pow(2.5) / (3.0 * PI**1.5)
                columns.append(norm * x.pow(2) * torch.exp(-beta * x.pow(2)))
            elif kind == "slater":
                columns.append(beta.pow(3) / (8.0 * PI) * torch.exp(-beta * x))
            else:  # pragma: no cover - guarded by the constructor
                raise ValueError(f"unknown basis kind {kind!r}")
        return torch.stack(columns, dim=-1)


def make_radial_hole_basis(
    n_gaussian: int = 4,
    n_shell: int = 4,
    n_slater: int = 3,
    gaussian_range: tuple[float, float] = (0.15, 12.0),
    shell_range: tuple[float, float] = (0.15, 8.0),
    slater_range: tuple[float, float] = (0.6, 6.0),
    dtype: torch.dtype | None = None,
) -> RadialHoleBasis:
    r"""Build the default unit-charge radial basis.

    ``fermi``
        :math:`s_F(x)=f(x)^2/(6\pi^2)`; :math:`\mu=3/(2\pi)`,
        :math:`B(0)=1/(6\pi^2)`, :math:`B'(0)=0`.  Coefficient ``-1`` with
        :math:`\lambda=1/k_{F\sigma}` reproduces spin-Slater exchange exactly.
    ``gaussian``
        :math:`\gamma_\beta=(\beta/\pi)^{3/2}e^{-\beta x^2}`;
        :math:`\mu=2\sqrt{\beta/\pi}`, :math:`B(0)=(\beta/\pi)^{3/2}`,
        :math:`B'(0)=0`.  Carries on-top weight (opposite-spin Coulomb hole).
    ``shell_gaussian``
        :math:`\eta_\beta=\frac{2\beta^{5/2}}{3\pi^{3/2}}x^2e^{-\beta x^2}`;
        :math:`\mu=\frac{4}{3\sqrt\pi}\sqrt\beta`, :math:`B(0)=B'(0)=0`.
        Reshapes the hole without touching the Pauli on-top value.
    ``slater``
        :math:`\xi_\beta=\frac{\beta^3}{8\pi}e^{-\beta x}`;
        :math:`\mu=\beta/2`, :math:`B(0)=\beta^3/(8\pi)`,
        :math:`B'(0)=-\beta^4/(8\pi)`.  The only family with a cusp at the
        origin, so it carries the electron-electron cusp condition.
    """

    if min(n_gaussian, n_shell, n_slater) < 1:
        raise ValueError("each basis family needs at least one exponent")
    if dtype is None:
        dtype = torch.get_default_dtype()

    def geometric(bounds: tuple[float, float], count: int) -> torch.Tensor:
        low, high = bounds
        if low <= 0.0 or high <= low:
            raise ValueError("basis exponent range must satisfy 0 < low < high")
        if count == 1:
            return torch.tensor([math.sqrt(low * high)], dtype=dtype)
        return torch.exp(torch.linspace(math.log(low), math.log(high), count, dtype=dtype))

    kinds: list[str] = ["fermi"]
    exponents: list[torch.Tensor] = [torch.zeros((), dtype=dtype)]
    energy: list[torch.Tensor] = [torch.tensor(FERMI_ENERGY_MOMENT, dtype=dtype)]
    on_top: list[torch.Tensor] = [torch.tensor(FERMI_ON_TOP, dtype=dtype)]
    slope: list[torch.Tensor] = [torch.zeros((), dtype=dtype)]

    for beta in geometric(gaussian_range, n_gaussian):
        kinds.append("gaussian")
        exponents.append(beta)
        energy.append(2.0 * torch.sqrt(beta / PI))
        on_top.append((beta / PI).pow(1.5))
        slope.append(torch.zeros((), dtype=dtype))
    for beta in geometric(shell_range, n_shell):
        kinds.append("shell_gaussian")
        exponents.append(beta)
        energy.append(4.0 / (3.0 * math.sqrt(PI)) * torch.sqrt(beta))
        on_top.append(torch.zeros((), dtype=dtype))
        slope.append(torch.zeros((), dtype=dtype))
    for beta in geometric(slater_range, n_slater):
        kinds.append("slater")
        exponents.append(beta)
        energy.append(0.5 * beta)
        on_top.append(beta.pow(3) / (8.0 * PI))
        slope.append(-beta.pow(4) / (8.0 * PI))

    return RadialHoleBasis(
        energy_moment=torch.stack(energy),
        on_top=torch.stack(on_top),
        on_top_slope=torch.stack(slope),
        kinds=tuple(kinds),
        exponents=torch.stack(exponents),
    )


# ----------------------------------------------------------------------
# exact affine / null-space projections
# ----------------------------------------------------------------------
def _gram_solve(constraint: torch.Tensor, residual: torch.Tensor, ridge: float) -> torch.Tensor:
    gram = constraint @ constraint.transpose(-1, -2)
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    return torch.linalg.solve(gram + ridge * eye, residual.unsqueeze(-1)).squeeze(-1)


def project_onto_affine_constraints(
    coefficients: torch.Tensor,
    constraint: torch.Tensor,
    target: torch.Tensor,
    ridge: float = 1.0e-12,
) -> torch.Tensor:
    r"""Minimum-norm correction enforcing ``A C = t`` exactly.

    ``C = C_raw + A^T (A A^T)^{-1}(t - A C_raw)``.  Closed form, differentiable,
    and ``O(N R^2 K)`` with ``R = 2`` constraints here.
    """

    if constraint.shape[-1] != coefficients.shape[-1]:
        raise ValueError("constraint and coefficients must share the basis size")
    if target.shape != constraint.shape[:-1]:
        raise ValueError("target must have shape [..., n_constraints]")
    residual = target - torch.einsum("...rk,...k->...r", constraint, coefficients)
    multiplier = _gram_solve(constraint, residual, ridge)
    return coefficients + torch.einsum("...rk,...r->...k", constraint, multiplier)


def project_onto_constraint_null_space(
    vectors: torch.Tensor,
    constraint: torch.Tensor,
    ridge: float = 1.0e-12,
) -> torch.Tensor:
    r"""``Pi_0 v = v - A^T(AA^T)^{-1}Av`` so that ``A(Pi_0 v) = 0`` exactly.

    Adding ``Pi_0 v`` to a constraint-satisfying vector preserves every
    constraint, which is how the neural deviation is prevented from ever
    breaking a sum rule.
    """

    projected = torch.einsum("...rk,...k->...r", constraint, vectors)
    multiplier = _gram_solve(constraint, projected, ridge)
    return vectors - torch.einsum("...rk,...r->...k", constraint, multiplier)


# ----------------------------------------------------------------------
# dimensionless descriptors
# ----------------------------------------------------------------------
def semilocal_invariants(
    rho_up: torch.Tensor,
    rho_down: torch.Tensor,
    grad_rho_up: torch.Tensor,
    grad_rho_down: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> dict[str, torch.Tensor]:
    r"""Dimensionless meta-GGA invariants.

    Under the exchange scaling ``n_gamma(r) = gamma^3 n(gamma r)`` the reduced
    gradient ``s``, the iso-orbital indicator ``alpha`` and the polarization
    ``zeta`` are invariant, while ``r_s -> r_s/gamma``.  Consumers that must
    respect exact uniform coordinate scaling of exchange therefore use
    ``(s, alpha, zeta)`` only; ``r_s`` is reserved for correlation.

    The polarization uses the standard convention ``zeta = (n_up - n_down)/n``.
    """

    rho = torch.clamp(rho_up + rho_down, min=eps)
    rho_up_c = torch.clamp(rho_up, min=eps)
    rho_down_c = torch.clamp(rho_down, min=eps)
    zeta = torch.clamp((rho_up - rho_down) / rho, min=-1.0 + eps, max=1.0 - eps)
    grad_norm = torch.linalg.norm(grad_rho_up + grad_rho_down, dim=-1)
    kf = torch.clamp((3.0 * PI**2 * rho).pow(1.0 / 3.0), min=eps)
    tau_total = torch.clamp(tau_up + tau_down, min=eps)
    tau_weizsacker = grad_norm.pow(2) / (8.0 * rho)
    tau_uniform = (
        0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * (rho_up_c.pow(5.0 / 3.0) + rho_down_c.pow(5.0 / 3.0))
    )
    kf_up = torch.clamp((6.0 * PI**2 * rho_up_c).pow(1.0 / 3.0), min=eps)
    kf_down = torch.clamp((6.0 * PI**2 * rho_down_c).pow(1.0 / 3.0), min=eps)
    return {
        "rho": rho,
        "rho_up": rho_up_c,
        "rho_down": rho_down_c,
        "zeta": zeta,
        "rs": (3.0 / (4.0 * PI * rho)).pow(1.0 / 3.0),
        "s": grad_norm / (2.0 * kf * rho),
        "alpha": torch.clamp(
            (tau_total - tau_weizsacker) / torch.clamp(tau_uniform, min=eps), min=0.0
        ),
        "kf_up": kf_up,
        "kf_down": kf_down,
        "s_up": torch.linalg.norm(grad_rho_up, dim=-1) / (2.0 * kf_up * rho_up_c),
        "s_down": torch.linalg.norm(grad_rho_down, dim=-1) / (2.0 * kf_down * rho_down_c),
    }


def inhomogeneity_gate(invariants: dict[str, torch.Tensor], scale: float = 4.0) -> torch.Tensor:
    r"""``G = 1 - exp[-c(s^2+(alpha-1)^2)]``; exactly zero for the UEG.

    ``G`` is dimensionless and scaling invariant, so gating any neural deviation
    by ``G`` removes it from the uniform-gas limit without disturbing the
    exchange scaling relation.
    """

    measure = invariants["s"].pow(2) + (invariants["alpha"] - 1.0).pow(2)
    return torch.clamp(1.0 - torch.exp(-scale * measure), min=0.0, max=1.0)


def bounded_scaling_features(invariants: dict[str, torch.Tensor], swap: bool = False) -> torch.Tensor:
    r"""Scaling-*invariant* bounded descriptors, shape ``[..., 5]``.

    Every entry lies in ``[-1,1]``, so the first network layer is well
    conditioned without any dataset-dependent standardization.  ``swap``
    returns the spin-exchanged vector, which is what makes the shared-network
    average exactly spin-label symmetric.
    """

    s2 = invariants["s"].pow(2)
    alpha = invariants["alpha"]
    su2 = invariants["s_up"].pow(2)
    sd2 = invariants["s_down"].pow(2)
    first, second = (sd2, su2) if swap else (su2, sd2)
    zeta = -invariants["zeta"] if swap else invariants["zeta"]
    return torch.stack(
        [
            s2 / (1.0 + s2),
            (1.0 - alpha) / (1.0 + alpha),
            zeta,
            first / (1.0 + first),
            second / (1.0 + second),
        ],
        dim=-1,
    )


def bounded_correlation_features(
    invariants: dict[str, torch.Tensor], swap: bool = False
) -> torch.Tensor:
    r"""Scaling features plus the bounded density scale ``r_s/(1+r_s)``.

    Correlation must break uniform scaling -- that is physics, not a defect --
    so the density scale enters here and only here.
    """

    rs = invariants["rs"]
    return torch.cat(
        [bounded_scaling_features(invariants, swap=swap), (rs / (1.0 + rs)).unsqueeze(-1)],
        dim=-1,
    )


def coupling_averaged_cusp_ratio(
    invariants: dict[str, torch.Tensor],
    lambda_nodes: torch.Tensor,
    lambda_weights: torch.Tensor,
) -> torch.Tensor:
    r"""``kappa = [sum_q w_q lambda_q g_q(0)]/[sum_q w_q g_q(0)]``.

    Kato's cusp condition holds at every coupling strength,
    ``dg_lambda/du|_0 = lambda g_lambda(0)``, so the coupling-*averaged* pair
    factor obeys ``d\bar g/du|_0 = sum_q w_q lambda_q g_{lambda_q}(0)``, which is
    **not** ``\bar g(0)``.  Imposing the ratio ``kappa`` instead of an absolute
    slope keeps the constraint linear in ``C`` while leaving the on-top value
    ``\bar g(0)`` free to be learned -- the on-top pair density is the single
    most important correlation degree of freedom and must not be frozen to a
    no-data prior.

    ``g_lambda(0) = 1 - lambda(1-g_*)`` with ``g_* = 1/(1+r_s)`` is the same
    analytic, QMC-free prior used elsewhere in this package.
    """

    rs = invariants["rs"]
    g_star = torch.reciprocal(1.0 + rs)
    view = (-1,) + (1,) * rs.ndim
    lam = lambda_nodes.to(dtype=rs.dtype, device=rs.device).view(view)
    weight = lambda_weights.to(dtype=rs.dtype, device=rs.device).view(view)
    g0 = 1.0 - lam * (1.0 - g_star.unsqueeze(0))
    numerator = torch.sum(weight * lam * g0, dim=0)
    denominator = torch.clamp(torch.sum(weight * g0, dim=0), min=DEFAULT_EPS)
    return numerator / denominator


def smooth_lieb_oxford_bound(
    energy_density: torch.Tensor,
    rho: torch.Tensor,
    factor: float = LIEB_OXFORD_FACTOR,
    onset: float = 1.8,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    r"""Local Lieb-Oxford bound enforced with a ``C^1`` cap.

    With ``e_x^{LDA}(n) = -\frac34(3/\pi)^{1/3}n^{4/3} < 0`` and
    ``F = e_xc/e_x^{LDA}``, the local bound is ``F <= factor``.  The map is the
    identity for ``F <= onset`` and ``onset + span*tanh((F-onset)/span)``
    otherwise; it is ``C^1`` at the join because ``tanh'(0)=1``.
    """

    if not 0.0 < onset < factor:
        raise ValueError("require 0 < onset < factor for the Lieb-Oxford cap")
    lda = -0.75 * (3.0 / PI) ** (1.0 / 3.0) * torch.clamp(rho, min=eps).pow(4.0 / 3.0)
    enhancement = energy_density / torch.clamp(lda.abs(), min=eps) * torch.sign(lda)
    span = factor - onset
    capped = onset + span * torch.tanh((enhancement - onset) / span)
    return torch.where(enhancement <= onset, enhancement, capped) * lda


@dataclass(frozen=True)
class RadialHoleResult:
    """Outputs and constraint diagnostics of the local radial-hole functional."""

    xc_energy: torch.Tensor
    xc_energy_density: torch.Tensor
    baseline_xc_energy: torch.Tensor
    coefficients: torch.Tensor
    hole_scale: torch.Tensor
    inhomogeneity_gate: torch.Tensor
    hole_charge: torch.Tensor
    same_spin_on_top: torch.Tensor
    opposite_spin_pair_factor: torch.Tensor
    cusp_residual: torch.Tensor


class LocalRadialHoleTransport(nn.Module):
    r"""Constraint-exact local XC hole with attention-driven shape coefficients.

    Four spin channels ``(up,up)``, ``(down,down)``, ``(up,down)``,
    ``(down,up)`` each carry a coefficient vector in the radial basis.  A shared
    network is evaluated on both spin orderings, so ``uu <-> dd`` and
    ``ud <-> du`` under a spin-label swap and the energy is exactly invariant.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 3,
        basis: RadialHoleBasis | None = None,
        gate_scale: float = 4.0,
        max_log_scale: float = 0.5,
        deviation_scale: float = 0.35,
        n_coupling_nodes: int = 3,
        nonlocal_block: nn.Module | None = None,
        enforce_lieb_oxford: bool = True,
        exchange_only: bool = False,
        eps: float = DEFAULT_EPS,
    ) -> None:
        super().__init__()
        from .attention import ResidualMLP  # local import avoids an import cycle

        if max_log_scale < 0.0 or deviation_scale < 0.0:
            raise ValueError("bounding scales must be non-negative")
        basis = basis if basis is not None else make_radial_hole_basis()
        # Register the basis in the module's own floating dtype.  Hard-coding
        # float64 here leaves a module whose parameters are float32 and whose
        # buffers are float64, which fails on the first contraction; and
        # nn.Module.float()/.double() then cannot repair it consistently.
        parameter_dtype = torch.get_default_dtype()
        basis = RadialHoleBasis(
            energy_moment=basis.energy_moment.to(parameter_dtype),
            on_top=basis.on_top.to(parameter_dtype),
            on_top_slope=basis.on_top_slope.to(parameter_dtype),
            kinds=basis.kinds,
            exponents=basis.exponents.to(parameter_dtype),
        )
        self.gate_scale = gate_scale
        self.max_log_scale = max_log_scale
        self.deviation_scale = deviation_scale
        self.enforce_lieb_oxford = enforce_lieb_oxford
        self.exchange_only = exchange_only
        self.eps = eps
        self.n_basis = basis.size
        self.kinds = basis.kinds
        self.register_buffer("basis_energy_moment", basis.energy_moment)
        self.register_buffer("basis_on_top", basis.on_top)
        self.register_buffer("basis_on_top_slope", basis.on_top_slope)
        self.register_buffer("basis_exponents", basis.exponents)
        nodes, weights = gauss_legendre_coupling_constants(
            n_coupling_nodes, dtype=parameter_dtype
        )
        self.register_buffer("lambda_nodes", nodes)
        self.register_buffer("lambda_weights", weights)

        # Scaling-invariant branch: drives the hole scale and the same-spin
        # (exchange-dominant) shape, so exact uniform scaling survives.
        self.scaling_encoder = ResidualMLP(
            in_dim=5, hidden_dim=hidden_dim, out_dim=hidden_dim,
            num_layers=num_layers, activation="silu",
        )
        # Correlation branch: may see r_s.
        self.correlation_encoder = ResidualMLP(
            in_dim=6, hidden_dim=hidden_dim, out_dim=hidden_dim,
            num_layers=num_layers, activation="silu",
        )
        self.nonlocal_block = nonlocal_block
        self.same_spin_head = nn.Linear(hidden_dim, self.n_basis)
        self.same_spin_correlation_head = nn.Linear(hidden_dim, self.n_basis)
        self.opposite_spin_head = nn.Linear(hidden_dim, self.n_basis)
        self.scale_head = nn.Linear(hidden_dim, 1)
        for head in (
            self.same_spin_head,
            self.same_spin_correlation_head,
            self.opposite_spin_head,
            self.scale_head,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------
    # constraints
    # ------------------------------------------------------------------
    def _same_spin_constraints(self, log_scale_cube: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Charge ``sum_k C_k = -1`` and Pauli on-top ``sum_k C_k b_k =
        -\ell^3/(6\pi^2)``.

        Both rows and both targets are density free: with
        ``lambda_sigma = \ell/k_{F\sigma}`` one has ``n_sigma lambda^3 =
        \ell^3/(6 pi^2)``.  This is exactly why the same-spin channel can be made
        scaling exact.
        """

        ones = torch.ones_like(self.basis_on_top)
        rows = torch.stack([ones, self.basis_on_top], dim=0)
        constraint = rows.expand(*log_scale_cube.shape, 2, self.n_basis)
        target = torch.stack(
            [-torch.ones_like(log_scale_cube), -log_scale_cube / (6.0 * PI**2)],
            dim=-1,
        )
        return constraint, target

    def _opposite_spin_constraints(
        self, rho: torch.Tensor, lam: torch.Tensor, kappa: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Charge ``sum_k C_k = 0`` and the linearized cusp ratio.

        With ``\bar h^{\sigma\sigma'} = (\chi_{\sigma'}/\lambda^3)\sum C_k B_k``
        the pair factor is ``\bar g = 1 + \sum C_k B_k/(n\lambda^3)`` -- the
        partner density cancels -- so
        ``d\bar g/du|_0 = \kappa \bar g(0)`` becomes
        ``sum_k C_k[b'_k - \kappa\lambda b_k] = \kappa n \lambda^4``.
        """

        ones = torch.ones_like(self.basis_on_top).expand(*rho.shape, self.n_basis)
        cusp_row = self.basis_on_top_slope - (kappa * lam).unsqueeze(-1) * self.basis_on_top
        constraint = torch.stack([ones, cusp_row], dim=-2)
        target = torch.stack([torch.zeros_like(rho), kappa * rho * lam.pow(4)], dim=-1)
        return constraint, target

    # ------------------------------------------------------------------
    # energy
    # ------------------------------------------------------------------
    def _energy_density(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        chi_up: torch.Tensor,
        chi_down: torch.Tensor,
        lam_up: torch.Tensor,
        lam_down: torch.Tensor,
        channels: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        r"""``e_xc = 1/2 sum_sigma (n_sigma/lambda_sigma)[C^{ss}.mu +
        chi_sbar C^{s sbar}.mu]``."""

        moment = self.basis_energy_moment
        contract = lambda vector: torch.einsum("...k,k->...", vector, moment)  # noqa: E731
        up = (rho_up / lam_up) * (contract(channels["uu"]) + chi_down * contract(channels["ud"]))
        down = (rho_down / lam_down) * (
            contract(channels["dd"]) + chi_up * contract(channels["du"])
        )
        return 0.5 * (up + down)

    # ------------------------------------------------------------------
    # LSDA-exact anchor
    # ------------------------------------------------------------------
    def _lsda_anchored_prior(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        chi_up: torch.Tensor,
        chi_down: torch.Tensor,
        lam_up: torch.Tensor,
        lam_down: torch.Tensor,
        constraints: dict[str, tuple[torch.Tensor, torch.Tensor]],
        target_energy_density: torch.Tensor,
        active: tuple[str, ...],
    ) -> dict[str, torch.Tensor]:
        r"""Constraint-exact coefficients whose energy density is exactly LSDA.

        Step 1  seed the same-spin channels with the exact Fermi hole
                (coefficient ``-1`` on the ``fermi`` element) and the
                opposite-spin channels with zero;
        Step 2  project onto the constraint set -- a no-op for the same-spin
                channels when ``\ell = 1``;
        Step 3  add one *null-space* direction with a closed-form amplitude that
                makes the energy density equal
                ``e_x^{Slater} + n\,\varepsilon_c^{PZ81}`` pointwise.

        Because the direction lies in the null space, every constraint survives
        step 3 exactly.  The consequence is the architectural guarantee
        ``G = 0  ==>  E = E_LSDA``.
        """

        shape = rho_up.shape
        dtype, device = rho_up.dtype, rho_up.device
        fermi_seed = torch.zeros(*shape, self.n_basis, dtype=dtype, device=device)
        fermi_seed[..., 0] = -1.0
        zero_seed = torch.zeros(*shape, self.n_basis, dtype=dtype, device=device)
        seeds = {"uu": fermi_seed, "dd": fermi_seed, "ud": zero_seed, "du": zero_seed}
        projected = {
            channel: (
                project_onto_affine_constraints(
                    seeds[channel], constraints[channel][0], constraints[channel][1]
                )
                if channel in active
                else zero_seed
            )
            for channel in _CHANNELS
        }

        # A correlation-shaped null-space direction: short-range depletion
        # compensated at longer range, orthogonalized against every constraint.
        direction_seed = torch.zeros(self.n_basis, dtype=dtype, device=device)
        gaussians = [i for i, kind in enumerate(self.kinds) if kind == "gaussian"]
        shells = [i for i, kind in enumerate(self.kinds) if kind == "shell_gaussian"]
        direction_seed[gaussians[-1]] = -1.0
        direction_seed[shells[0]] = 1.0
        direction_seed = direction_seed.expand(*shape, self.n_basis)
        directions = {
            channel: (
                project_onto_constraint_null_space(direction_seed, constraints[channel][0])
                if channel in active
                else zero_seed
            )
            for channel in _CHANNELS
        }

        args = (rho_up, rho_down, chi_up, chi_down, lam_up, lam_down)
        baseline = self._energy_density(*args, projected)
        sensitivity = self._energy_density(*args, directions)
        usable = sensitivity.abs() > 1.0e-12
        safe = torch.where(usable, sensitivity, torch.ones_like(sensitivity))
        amplitude = torch.where(
            usable, (target_energy_density - baseline) / safe, torch.zeros_like(sensitivity)
        )
        return {
            channel: projected[channel] + amplitude.unsqueeze(-1) * directions[channel]
            for channel in _CHANNELS
        }

    # ------------------------------------------------------------------
    def forward(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        quadrature_weights: torch.Tensor,
        grid_positions: torch.Tensor | None = None,
        atom_positions: torch.Tensor | None = None,
    ) -> RadialHoleResult:
        from .energy import spin_lda_exchange_energy_density, spin_lda_xc_energy_density

        if rho_up.shape != rho_down.shape:
            raise ValueError("spin densities must have matching shape")
        if quadrature_weights.shape != rho_up.shape:
            raise ValueError("quadrature_weights must match the density grid")
        if torch.any(rho_up < 0.0) or torch.any(rho_down < 0.0):
            raise ValueError("spin densities must be non-negative")

        invariants = semilocal_invariants(
            rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down, eps=self.eps
        )
        gate = inhomogeneity_gate(invariants, scale=self.gate_scale)

        h_scale, h_corr = {}, {}
        for order, swap in (("up", False), ("down", True)):
            h_scale[order] = self.scaling_encoder(bounded_scaling_features(invariants, swap))
            h_corr[order] = self.correlation_encoder(
                bounded_correlation_features(invariants, swap)
            )
        if self.nonlocal_block is not None:
            if grid_positions is None or atom_positions is None:
                raise ValueError("the nonlocal block requires grid_positions and atom_positions")
            damping = self.nonlocal_block.dimensionless_damping(invariants)
            for order in ("up", "down"):
                context = self.nonlocal_block(
                    h=h_corr[order],
                    grid_positions=grid_positions,
                    atom_positions=atom_positions,
                    quadrature_weights=quadrature_weights,
                    damping=damping,
                )
                h_corr[order] = h_corr[order] + context
                h_scale[order] = h_scale[order] + context

        # Hole scale lambda_sigma = exp(G * bounded)/k_F sigma.  The gate makes
        # it exactly 1/k_F sigma in the uniform limit, for every parameter.
        scale = {
            order: torch.exp(
                gate * self.max_log_scale * torch.tanh(self.scale_head(h_scale[order]).squeeze(-1))
            )
            for order in ("up", "down")
        }
        lam_up = scale["up"] / invariants["kf_up"]
        lam_down = scale["down"] / invariants["kf_down"]
        rho = invariants["rho"]
        chi_up = invariants["rho_up"] / rho
        chi_down = invariants["rho_down"] / rho
        kappa = coupling_averaged_cusp_ratio(invariants, self.lambda_nodes, self.lambda_weights)

        constraints = {
            "uu": self._same_spin_constraints(scale["up"].pow(3)),
            "dd": self._same_spin_constraints(scale["down"].pow(3)),
            "ud": self._opposite_spin_constraints(rho, lam_up, kappa),
            "du": self._opposite_spin_constraints(rho, lam_down, kappa),
        }

        # In the exchange-only limit (lambda -> 0 of the adiabatic connection)
        # there is no opposite-spin hole and no cusp, and the anchor must be
        # Slater exchange rather than LSDA: PZ81 correlation is not covariant
        # under n_gamma(r) = gamma^3 n(gamma r).  Restricting to the two
        # same-spin channels -- whose constraint rows and targets contain no
        # density at all -- is what makes E_x[n_gamma] = gamma E_x[n] exact.
        if self.exchange_only:
            active = ("uu", "dd")
            anchor = spin_lda_exchange_energy_density(rho_up, rho_down, eps=self.eps)
        else:
            active = _CHANNELS
            anchor = spin_lda_xc_energy_density(rho_up, rho_down, eps=self.eps)
        prior = self._lsda_anchored_prior(
            rho_up, rho_down, chi_up, chi_down, lam_up, lam_down, constraints, anchor, active
        )
        args = (rho_up, rho_down, chi_up, chi_down, lam_up, lam_down)
        baseline_density = self._energy_density(*args, prior)

        gated = gate.unsqueeze(-1)
        bound = lambda head, h: self.deviation_scale * torch.tanh(head(h))  # noqa: E731
        channels = {}
        for channel, order in (("uu", "up"), ("dd", "down")):
            raw = bound(self.same_spin_head, h_scale[order])
            if not self.exchange_only:
                raw = raw + bound(self.same_spin_correlation_head, h_corr[order])
            channels[channel] = prior[channel] + gated * project_onto_constraint_null_space(
                raw, constraints[channel][0]
            )
        for channel, order in (("ud", "up"), ("du", "down")):
            if channel not in active:
                channels[channel] = prior[channel]
                continue
            raw = bound(self.opposite_spin_head, h_corr[order])
            channels[channel] = prior[channel] + gated * project_onto_constraint_null_space(
                raw, constraints[channel][0]
            )

        energy_density = self._energy_density(*args, channels)
        if self.enforce_lieb_oxford:
            energy_density = smooth_lieb_oxford_bound(energy_density, rho, eps=self.eps)
        xc_energy = torch.sum(energy_density * quadrature_weights)

        coefficients = torch.stack([channels[c] for c in _CHANNELS], dim=-2)
        contract = lambda vector, moment: torch.einsum("...k,k->...", vector, moment)  # noqa: E731
        same_on_top = torch.stack(
            [
                contract(channels["uu"], self.basis_on_top) / lam_up.pow(3),
                contract(channels["dd"], self.basis_on_top) / lam_down.pow(3),
            ],
            dim=-1,
        )
        pair_factor = 1.0 + contract(channels["ud"], self.basis_on_top) / (rho * lam_up.pow(3))
        slope = contract(channels["ud"], self.basis_on_top_slope) / (rho * lam_up.pow(4))
        return RadialHoleResult(
            xc_energy=xc_energy,
            xc_energy_density=energy_density,
            baseline_xc_energy=torch.sum(baseline_density * quadrature_weights),
            coefficients=coefficients,
            hole_scale=torch.stack([lam_up, lam_down], dim=-1),
            inhomogeneity_gate=gate,
            hole_charge=coefficients.sum(dim=-1),
            same_spin_on_top=same_on_top,
            opposite_spin_pair_factor=pair_factor,
            cusp_residual=slope - kappa * pair_factor,
        )
