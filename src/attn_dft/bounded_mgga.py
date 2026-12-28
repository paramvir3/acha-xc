r"""The production functional: r2SCAN with bounded, learned deviations.

Architecture ``"bounded-mgga"``.  Every parameter starts at zero deviation, so
the untrained functional *is* r2SCAN (:mod:`attn_dft.r2scan`), and training
moves it only inside boxes whose walls are exact conditions.

**Indicator.**  The learned terms do not read :math:`\alpha` but

.. math::

    \tilde\alpha=\frac{\tau-\tau_W}{\tau_{\rm unif}+\eta\,\tau_W}
        =\frac{\alpha}{1+\eta\,\tau_W/\tau_{\rm unif}},\qquad \eta=0.3,

per spin in exchange and for the total density in correlation.  This is the form of
r2SCAN's :math:`\bar\alpha`, which has :math:`\eta=10^{-3}`.  Like :math:`\alpha` it
is zero for a single orbital and one for the uniform gas.

The reason is the potential.  :math:`v_\tau^\sigma=\partial e_{\rm xc}/\partial\tau_\sigma`
adds to the kinetic energy operator, :math:`-\frac12\nabla\cdot(1+v_\tau^\sigma)\nabla`,
and where :math:`1+v_\tau^\sigma<0` the orbital energies have no lower bound.
Since :math:`\partial\alpha/\partial\tau=1/\tau_{\rm unif}\propto n^{-5/3}`, a
learned term that reads :math:`\alpha` makes :math:`v_\tau` grow without limit in
a tail.  With :math:`\tilde\alpha` it vanishes there: the learned dependence of
:math:`F_\sigma` on :math:`\tilde\alpha_\sigma` contributes at most
:math:`(0.62/\sqrt\eta)\,|\partial F_\sigma/\partial\tilde\alpha_\sigma|\,
n_\sigma/|\nabla n_\sigma|` to :math:`|v_\tau^\sigma|`, at any density.  A larger
:math:`\eta` lowers that further, but it also moves :math:`\tilde\alpha` towards zero at
large :math:`s`, where :math:`w(\tilde\alpha)` below switches the learned exchange off:
fitted to atomic exchange, :math:`\eta=1` leaves twice the error of 0.3.

**Exchange**, per spin channel, as an enhancement over polarized Slater exchange
:math:`e_x=\sum_\sigma e_x^S(n_\sigma)F_\sigma`:

.. math::

    F_\sigma=C_{\rm LO}\!\left(\frac{F^{\rm r2}_\sigma}
        {1+(1-F^{\rm r2}_\sigma/U)\,(e^{-\delta_\sigma}-1)}\right),\qquad
    \delta_\sigma=G_x\,w(\tilde\alpha_\sigma)\,
        \mathrm{net}_x(s_\sigma,\tilde\alpha_\sigma).

This is :math:`U\sigma(\ell+\delta)` with :math:`\ell=\mathrm{logit}(F^{\rm r2}/U)`,
written so that :math:`\delta=0` returns :math:`F^{\rm r2}` to the last bit.

* :math:`0<F\le U(s_\sigma)`.  The lower wall is :math:`h_x\le0`.  The upper
  wall :func:`bathtub_upper_bound` is the most negative hole that is
  normalized, never deeper than the spherically averaged spin density, and
  built on the density's own exponential tangent at the reference point.  It
  meets the on-top value, the zero on-top slope and the curvature with equality.
* :math:`C_{\rm LO}` is the identity up to :math:`F=1.429` and caps
  :math:`F\le1.758`: the Lieb--Oxford bound (Chan--Handy constant) for the
  one-channel density :math:`n_\sigma`, which implies it for the total
  (:mod:`attn_dft.radial_hole`, ``smooth_lieb_oxford_bound``).  r2SCAN never
  exceeds 1.174, so the cap never touches the anchor.
* :math:`G_x=1-e^{-c(s_\sigma^4+(\tilde\alpha_\sigma-1)^2)}` vanishes to fourth
  order in the gradient for a slowly varying density
  (:math:`\tilde\alpha_\sigma-1=O(\nabla^2)`), so the uniform gas and the
  gradient coefficient :math:`\mu=10/81` hold for any parameters.
* :math:`w(\tilde\alpha)=\tilde\alpha^2/(\tilde\alpha^2+a^2)` vanishes for a single
  orbital (:math:`\tilde\alpha_\sigma=0`), where :math:`F` is r2SCAN's
  :math:`h_x^0g_x(s)`.  This keeps the one-electron exchange of r2SCAN and the
  tightened two-electron bound :math:`F_x\le1.174` for every parameter.
* Exchange sees :math:`(s_\sigma,\tilde\alpha_\sigma)` only: spin scaling and
  uniform coordinate scaling are exact.

**Correlation**, multiplicative about r2SCAN:

.. math::

    e_c=e_c^{\rm r2}\exp\!\Bigl(D\,\frac{G_c}{1+(s/s_t)^4}\tanh\mathrm{net}_c\Bigr),

with :math:`G_c` the same fourth-order gate on the total-density :math:`s` and
:math:`\tilde\alpha`.  The denominator returns r2SCAN's correlation in a tail.
Outside the core of an alkali-like atom r2SCAN's own :math:`v_\tau` is negative
and can approach :math:`-1`, so a learned factor above one there could make the
kinetic operator negative.  For every parameter value the form gives :math:`e_c\le0`;
:math:`E_c=0` for one electron (:math:`e_c^{\rm r2}=0` there); PW92 for the
uniform gas; the gradient coefficient :math:`\beta`; a finite high-density limit
and linear low-density scaling, since the factor stays in
:math:`[e^{-D},e^D]`.  ``net_c`` reads ten features invariant under the spin
swap, so it runs once per point.  Inputs that belong to one spin are weighted by
its share of :math:`\tau_{\rm unif}`,
:math:`p_\sigma=n_\sigma^{5/3}/(n_\uparrow^{5/3}+n_\downarrow^{5/3})`, so the
potential they give a spin vanishes with the density of that spin.

**Floor.**  The learned part of correlation may not take :math:`e_{\rm xc}`
below :math:`w_\infty`, the strictly correlated limit
(:func:`attn_dft.sce.sce_energy_density`):
:math:`e_{\rm xc}\ge\min(w_\infty,\,e_x+e_c^{\rm r2})`.  The bound is not
imposed on r2SCAN itself, which crosses it at low density.

**Averaged density matrix** (``averaged_density_matrix=True``, off by default).  Both
networks then also read the density matrix averaged over the length of the exchange hole
(:mod:`attn_dft.averaged_density_matrix`), as

.. math::

    q_\sigma=\tanh\bigl(6\,(Q_\sigma-Q_{\rm unif})\bigr),\qquad
    Q_\sigma=\gamma^{\rm av}_\sigma/n_\sigma ,

``net_x`` that of its spin and ``net_c`` the sum :math:`\sum_\sigma p_\sigma q_\sigma`.
:math:`Q_\sigma` is invariant under uniform scaling and depends on one spin, and it enters
only inside the networks, behind the same gates and walls: everything above stays true for
every parameter value.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .averaged_density_matrix import UNIFORM_RATIO
from .constants import PI
from .energy import XCResult, vacuum_floor
from .r2scan import (
    POLARIZED_SLATER,
    correlation_per_particle,
    exchange_enhancement,
    regularized_alpha,
)
from .radial_hole import LIEB_OXFORD_FACTOR, nonnegative, semilocal_invariants
from .sce import WIGNER_PER_ELECTRON

#: Per-spin Lieb--Oxford cap on :math:`F_\sigma` and the start of its bend:
#: :math:`2.215\cdot2^{-1/3}` and :math:`1.8\cdot2^{-1/3}` against polarized Slater.
LIEB_OXFORD_PER_SPIN = LIEB_OXFORD_FACTOR * 2.0 ** (-1.0 / 3.0)
LIEB_OXFORD_PER_SPIN_ONSET = 1.8 * 2.0 ** (-1.0 / 3.0)

#: :func:`bathtub_upper_bound` as a ratio of cubics in :math:`t=s^2/(1+s^2)`,
#: from ``scripts/derive_bathtub_bound.py``: a least-squares fit scaled up by
#: its largest deficit, so it lies 1e-6 to ``BATHTUB_TOLERANCE`` above the
#: exact bound for :math:`s\le4`.
BATHTUB_NUMERATOR = (
    1.29943386351987, -1.0220807775266039, -0.823894315015063, 0.5913632005520305,
)
BATHTUB_DENOMINATOR = (
    1.0, -1.1721989911622928, -0.2291676993284515, 0.4087651930291095,
)
BATHTUB_TOLERANCE = 2.3e-4

#: :math:`\eta` in :math:`\tilde\alpha=(\tau-\tau_W)/(\tau_{\rm unif}+\eta\tau_W)`, the
#: indicator the learned terms read.
DAMPING = 0.3
#: Width :math:`a` of the single-orbital switch
#: :math:`w=\tilde\alpha^2/(\tilde\alpha^2+a^2)`.
SINGLE_ORBITAL_WIDTH = 0.3
#: Soft bound on the exchange logit shift, far outside any useful value; it only
#: keeps :math:`e^{-\delta}` finite in float32.
EXCHANGE_LOGIT_BOUND = 20.0
#: Fraction of the room above :math:`w_\infty` the learned correlation uses
#: unchanged before the floor bends it.
FLOOR_ONSET = 0.8

#: Reduced gradients are clamped here before they enter a bounded map or a gate.
#: :math:`s^2/(1+s^2)` is then 1 to working precision, and :math:`s^2` cannot
#: overflow float32 (it would above :math:`1.8\times10^{19}`).
S_CLAMP = 1.0e6
#: The same for :math:`\tilde\alpha_\sigma` in :math:`w`, which is 1 to working
#: precision far below this.  Where a sparse density has no gradient,
#: :math:`\tilde\alpha_\sigma` can exceed :math:`10^{19}`, whose square is infinite in
#: float32.
ALPHA_CLAMP = 1.0e15
#: Reduced gradient at which the learned part of correlation has faded to half,
#: as :math:`1/(1+(s/s_t)^4)`.  At most 0.9 mEh of r2SCAN's correlation energy of
#: any Stage 1 species lies beyond it.
CORRELATION_FADE = 4.0

#: Slope of the map from :math:`Q_\sigma-Q_{\rm unif}` to the input of the networks.  In
#: molecules :math:`Q_\sigma` spreads by about 0.05.
AVERAGE_SLOPE = 6.0

_SLATER_PER_KF = POLARIZED_SLATER / (6.0 * PI**2) ** (1.0 / 3.0)


def bathtub_upper_bound(s_sigma: torch.Tensor) -> torch.Tensor:
    r"""Upper wall :math:`U(s_\sigma)` of the per-spin exchange enhancement.

    With the spherically averaged spin density modelled by its exponential
    tangent, :math:`\bar n_\sigma(u)=n_\sigma\sinh(bu)/(bu)`,
    :math:`b=|\nabla n_\sigma|/n_\sigma=2k_{F\sigma}s_\sigma`, the deepest hole
    allowed by :math:`h_x\ge-\bar n_\sigma` and normalization fills
    :math:`\bar n_\sigma` out to a radius :math:`R`.  In units of
    :math:`k_{F\sigma}`, with :math:`a=2s_\sigma` and :math:`X=k_{F\sigma}R`,

    .. math::

        \frac{X\cosh aX-\sinh(aX)/a}{a^2}=\frac{3\pi}{2},\qquad
        U=\frac49\,\frac{\cosh aX-1}{a^2},

    so :math:`U(0)=\tfrac29(9\pi/2)^{2/3}=1.2993`, the uniform-gas bathtub,
    :math:`U(1)=1.610` and :math:`U(2)=2.060`.  The rational form here is
    within :data:`BATHTUB_TOLERANCE` of the exact root for :math:`s\le4` and
    never below it there.  Beyond, it rises monotonically to 6.06 at
    :math:`s\to\infty` while the exact root grows like :math:`s/\ln s`; the
    Lieb--Oxford cap (1.758) is the binding wall there.  Written in :math:`t`
    it cannot overflow in float32, however large :math:`s` becomes in a tail.
    """

    s2 = s_sigma.clamp(max=S_CLAMP).pow(2)
    return _bathtub_of_t(s2 / (1.0 + s2))


def _bathtub_of_t(t: torch.Tensor) -> torch.Tensor:
    numerator = torch.full_like(t, BATHTUB_NUMERATOR[-1])
    for c in reversed(BATHTUB_NUMERATOR[:-1]):
        numerator = numerator * t + c
    denominator = torch.full_like(t, BATHTUB_DENOMINATOR[-1])
    for c in reversed(BATHTUB_DENOMINATOR[:-1]):
        denominator = denominator * t + c
    return numerator / denominator


def _upper_cap(value: torch.Tensor, onset: float, maximum: float) -> torch.Tensor:
    r"""Identity up to ``onset``, then :math:`C^2`-joined ``tanh`` approach to ``maximum``.

    Returns ``value`` itself when nothing reaches the onset, the usual case, so
    the cap then costs one comparison.
    """

    if not bool((value > onset).any()):
        return value
    span = maximum - onset
    bent = onset + span * torch.tanh((value - onset) / span)
    return torch.where(value > onset, bent, value)


def _scalar_network(in_dim: int, hidden_dim: int, num_layers: int) -> nn.Sequential:
    """``tanh`` perceptron with one output, whose last layer starts at zero.

    ``tanh`` rather than SiLU: as smooth, and 25 % cheaper per point with its
    derivative, which is most of this model's cost.
    """

    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
    for _ in range(max(num_layers - 1, 0)):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
    head = nn.Linear(hidden_dim, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def _mobius(x: torch.Tensor) -> torch.Tensor:
    """:math:`(1-x)/(1+x)`: maps :math:`\\alpha\\in[0,\\infty)` onto :math:`(-1,1]`."""

    return (1.0 - x) / (1.0 + x)


def average_feature(gamma: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    r""":math:`q_\sigma` from :math:`\gamma^{\rm av}_\sigma` and :math:`n_\sigma`; zero in vacuum."""

    occupied = rho > vacuum_floor(rho.dtype)
    ratio = gamma / torch.where(occupied, rho, torch.ones_like(rho))
    shift = torch.where(occupied, ratio - UNIFORM_RATIO, torch.zeros_like(ratio))
    return torch.tanh(AVERAGE_SLOPE * shift)


@dataclass(frozen=True)
class BoundedMetaGGAResult:
    """Energy and its parts.  Energy densities are per unit volume, ``[N]``."""

    xc_energy: torch.Tensor
    xc_energy_density: torch.Tensor
    exchange_energy_density: torch.Tensor
    correlation_energy_density: torch.Tensor
    #: r2SCAN's exchange and correlation on the same density: the anchors.
    anchor_exchange_energy_density: torch.Tensor
    anchor_correlation_energy_density: torch.Tensor
    #: ``[2, N]`` per-spin exchange enhancement, up then down.
    exchange_enhancement: torch.Tensor
    dispersion_energy: torch.Tensor | None = None
    #: Read by the Stage 1 loss; this model has no positivity line search.
    feasible_step: torch.Tensor | None = None

    @property
    def total_xc_energy(self) -> torch.Tensor:
        """Alias of :attr:`xc_energy`, the name the training and SCF code read."""

        return self.xc_energy


class BoundedMetaGGA(nn.Module):
    r"""r2SCAN-anchored meta-GGA with bounded learned deviations (module docstring).

    ``deviation_scale`` is :math:`D`, the bound on :math:`|\ln(e_c/e_c^{\rm r2})|`.
    ``gate_scale`` is :math:`c` in both gates.
    """

    #: Raised when parameters change their meaning but not their shapes; PyTorch
    #: writes it into every state dict.  Version 1 read :math:`\alpha` undamped and
    #: the spin-resolved inputs of ``net_c`` unweighted; once trained, it collapsed
    #: self-consistently for Li and Be\ :sup:`+`.
    _version = 2

    def __init__(
        self,
        hidden_dim: int = 16,
        num_layers: int = 2,
        gate_scale: float = 4.0,
        deviation_scale: float = 1.0,
        enforce_lieb_oxford: bool = True,
        enforce_sce_floor: bool = True,
        averaged_density_matrix: bool = False,
    ) -> None:
        super().__init__()
        if deviation_scale <= 0.0:
            raise ValueError("deviation_scale must be positive")
        self.gate_scale = float(gate_scale)
        self.deviation_scale = float(deviation_scale)
        self.enforce_lieb_oxford = bool(enforce_lieb_oxford)
        self.enforce_sce_floor = bool(enforce_sce_floor)
        #: Whether the networks read ``gamma_up`` and ``gamma_down``.
        self.averaged_density_matrix = bool(averaged_density_matrix)
        extra = int(self.averaged_density_matrix)
        self.exchange_network = _scalar_network(2 + extra, hidden_dim, num_layers)
        self.correlation_network = _scalar_network(10 + extra, hidden_dim, num_layers)
        self.dispersion = None

    @property
    def pointwise(self) -> bool:
        """The energy is a sum of independent grid-point terms."""

        return True

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get("version", self._version)
        if version != self._version:
            error_msgs.append(
                f"these parameters were trained for version {version} of bounded-mgga, whose "
                f"inputs differ from those of version {self._version}; run Stage 1 again "
                "(scripts/pretrain_exact_conditions.py)"
            )
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _gate(self, s2: torch.Tensor, damped_alpha: torch.Tensor) -> torch.Tensor:
        return -torch.expm1(-self.gate_scale * (s2 * s2 + (damped_alpha - 1.0) ** 2))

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
        atomic_numbers: torch.Tensor | None = None,
        v_hartree: torch.Tensor | None = None,
        gamma_up: torch.Tensor | None = None,
        gamma_down: torch.Tensor | None = None,
    ) -> BoundedMetaGGAResult:
        if self.averaged_density_matrix and (gamma_up is None or gamma_down is None):
            raise ValueError("this functional reads the averaged density matrix: "
                             "gamma_up and gamma_down are needed")
        # A density contracted from a noisy density matrix can be slightly negative
        # in a tail.  Left in, it makes the other spin's 2 n_sigma / n exceed 2,
        # where r2SCAN is nan.  Like libxc, evaluate at zero and keep the derivative.
        rho_up, rho_down = nonnegative(rho_up), nonnegative(rho_down)
        inv = semilocal_invariants(rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down)
        floor = vacuum_floor(rho_up.dtype)

        # ---- exchange, both spins in one pass ------------------------------
        s_spin = torch.stack((inv["s_up"], inv["s_down"]))
        alpha_spin = torch.stack((inv["alpha_up"], inv["alpha_down"]))
        kf_spin = torch.stack((inv["kf_up"], inv["kf_down"]))
        density_spin = torch.stack((rho_up, rho_down))
        density_spin = torch.where(density_spin > floor, density_spin, torch.zeros_like(density_spin))
        # e_x^S(n_sigma) = C n_sigma^{4/3}, through the invariants' cube root
        slater = _SLATER_PER_KF * density_spin * kf_spin

        anchor_enhancement = exchange_enhancement(s_spin, alpha_spin)
        s2_spin = s_spin.clamp(max=S_CLAMP).pow(2)
        mapped_s_spin = s2_spin / (1.0 + s2_spin)
        damped_spin = regularized_alpha(alpha_spin, (5.0 / 3.0) * s2_spin, eta=DAMPING)
        mapped_alpha_spin = _mobius(damped_spin)
        entries = [mapped_s_spin, mapped_alpha_spin]
        if self.averaged_density_matrix:
            average_spin = average_feature(
                torch.stack((gamma_up, gamma_down)), torch.stack((rho_up, rho_down))
            )
            entries.append(average_spin)
        raw = self.exchange_network(torch.stack(entries, dim=-1))
        damped2 = damped_spin.clamp(max=ALPHA_CLAMP).pow(2)
        single_orbital = damped2 / (damped2 + SINGLE_ORBITAL_WIDTH**2)
        shift = self._gate(s2_spin, damped_spin) * single_orbital * raw.squeeze(-1)
        shift = EXCHANGE_LOGIT_BOUND * torch.tanh(shift / EXCHANGE_LOGIT_BOUND)
        headroom = 1.0 - anchor_enhancement / _bathtub_of_t(mapped_s_spin)
        enhancement = anchor_enhancement / (1.0 + headroom * torch.expm1(-shift))
        if self.enforce_lieb_oxford:
            enhancement = _upper_cap(enhancement, LIEB_OXFORD_PER_SPIN_ONSET, LIEB_OXFORD_PER_SPIN)
        exchange = (slater * enhancement).sum(dim=0)
        anchor_exchange = (slater * anchor_enhancement).sum(dim=0)

        # ---- correlation, one spin-symmetric pass --------------------------
        zeta, s, alpha, rs = inv["zeta"], inv["s"], inv["alpha"], inv["rs"]
        density = rho_up + rho_down
        occupied = density > floor
        density = torch.where(occupied, density, torch.zeros_like(density))
        # 1 +- zeta as 2 n_sigma / n from the unmasked spin densities (both may
        # lie below the vacuum floor while their sum does not); in vacuum, 1.
        spin_fractions = tuple(
            torch.where(occupied, 2.0 * part / inv["rho"], 1.0 + sign * zeta)
            for part, sign in ((rho_up, 1.0), (rho_down, -1.0))
        )
        anchor_correlation = density * correlation_per_particle(
            rs, zeta, s, alpha, spin_fractions=spin_fractions
        )

        s2 = s.clamp(max=S_CLAMP).pow(2)
        damped = regularized_alpha(alpha, (5.0 / 3.0) * s2 / inv["d_s"], eta=DAMPING)
        # Share of each spin in tau_unif, which is proportional to n_sigma k_F^2.
        # Unweighted, a spin with few electrons would steer the correlation of
        # them all, and its potential would diverge as its density vanishes.
        uniform = torch.stack((inv["rho_up"], inv["rho_down"])) * kf_spin * kf_spin
        share = uniform / uniform.sum(dim=0)
        s_up, s_down = share * mapped_s_spin
        alpha_up, alpha_down = share * mapped_alpha_spin
        features = [
            zeta * zeta,
            s2 / (1.0 + s2),
            _mobius(damped),
            rs / (1.0 + rs),
            s_up + s_down,
            zeta * (s_up - s_down),
            (s_up - s_down).pow(2),
            alpha_up + alpha_down,
            zeta * (alpha_up - alpha_down),
            (alpha_up - alpha_down).pow(2),
        ]
        if self.averaged_density_matrix:
            features.append((share * average_spin).sum(dim=0))
        log_factor = (
            self.deviation_scale
            * self._gate(s2, damped) / (1.0 + s2 * s2 / CORRELATION_FADE**4)
            * torch.tanh(self.correlation_network(torch.stack(features, dim=-1)).squeeze(-1))
        )
        extra = anchor_correlation * torch.expm1(log_factor)
        if self.enforce_sce_floor:
            # How far below the anchor the learned part may take e_xc: down to
            # w_infty = -0.89593 n / r_s, which vanishes in vacuum with n.
            strong_coupling = -WIGNER_PER_ELECTRON * density / rs
            room = torch.relu(exchange + anchor_correlation - strong_coupling)
            deficit = torch.relu(-extra)
            # Below finfo.tiny**0.75 the room is treated as none: 1/room would
            # overflow in float32, and autograd would form 0 * inf = nan.
            usable = room > torch.finfo(room.dtype).tiny ** 0.75
            safe_room = torch.where(usable, room, torch.ones_like(room))
            # where there is no room, any deficit is over the onset
            ratio = torch.where(usable, deficit / safe_room, 2.0 * (deficit > 0.0).to(room.dtype))
            if bool((ratio > FLOOR_ONSET).any()):
                used = torch.where(usable, _upper_cap(ratio, FLOOR_ONSET, 1.0) * room,
                                   torch.zeros_like(room))
                extra = torch.where(extra < 0.0, -used, extra)
        correlation = anchor_correlation + extra

        energy_density = exchange + correlation
        return BoundedMetaGGAResult(
            xc_energy=torch.sum(energy_density * quadrature_weights),
            xc_energy_density=energy_density,
            exchange_energy_density=exchange,
            correlation_energy_density=correlation,
            anchor_exchange_energy_density=anchor_exchange,
            anchor_correlation_energy_density=anchor_correlation,
            exchange_enhancement=enhancement,
        )

    def energy(self, **kwargs) -> XCResult:
        """Return the standard :class:`~attn_dft.energy.XCResult` wrapper."""

        result = self.forward(**kwargs)
        rho = torch.clamp(
            kwargs["rho_up"] + kwargs["rho_down"], min=torch.finfo(kwargs["rho_up"].dtype).eps
        )
        return XCResult(
            energy_density=result.xc_energy_density,
            epsilon_xc=result.xc_energy_density / rho,
            semilocal_xc_energy=result.xc_energy,
            dispersion_energy=None,
            total_xc_energy=result.xc_energy,
        )
