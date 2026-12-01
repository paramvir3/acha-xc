r"""ACHA-AC: adiabatic-connection interpolation between two exact endpoints.

The construction
----------------
Along the adiabatic connection, :math:`W_\lambda` is monotonically decreasing,
and both of its endpoints are computable:

.. math::

    W_0 = E_x^{\rm exact}\ \ (\text{Fock exchange}),
    \qquad
    W_\infty = V_{ee}^{\rm SCE}-U\ \ (\text{strictly correlated electrons}).

We parameterize the *shape* of the connection with the correct large-coupling
asymptotics :math:`W_\lambda-W_\infty\sim\lambda^{-1/2}`,

.. math::

    w_\lambda(\mathbf r) = w_\infty + (w_0-w_\infty)\,\varphi(\lambda),
    \qquad \varphi(\lambda)=\frac{1}{\sqrt{1+a\lambda}},

and integrate analytically over the physical range :math:`\lambda\in[0,1]`:

.. math::

    \Phi(a)=\int_0^1\frac{d\lambda}{\sqrt{1+a\lambda}}
           =\frac{2}{a}\left(\sqrt{1+a}-1\right)
           =\frac{2}{1+\sqrt{1+a}} .

The last equality follows from
:math:`2(y-1)/(y^2-1)=2/(y+1)` with :math:`y=\sqrt{1+a}`, and it inverts in
closed form,

.. math::  a = \left(\frac{2}{\Phi}-1\right)^2-1 ,

so :math:`\Phi` and the connection shape parameter :math:`a` carry the same
information.  Since :math:`a>0\Leftrightarrow\Phi\in(0,1)` we work directly with
:math:`\Phi`, which is numerically better behaved.  The functional is then

.. math::

    \boxed{\;e_{\rm xc}(\mathbf r)
      = w_\infty^{\rm eff}(\mathbf r)
      + \left[w_0(\mathbf r)-w_\infty^{\rm eff}(\mathbf r)\right]\Phi(\mathbf r)\;}

and **the entire machine-learning task is to predict one bounded scalar field**
:math:`\Phi\in(0,1)`.

What is exact, and why
----------------------
``E_x >= E_xc >= W_infty``
    Immediate from :math:`\Phi\in(0,1)`, pointwise.  For the integrals these
    are the rigorous adiabatic-connection bounds; imposed pointwise, with the
    point-charge-plus model for :math:`w_\infty`, they are a modelling choice
    (no monotonicity theorem is known for a local integrand).  With the Wigner
    calibration the lower one carries the conjectured optimal Lieb--Oxford
    constant, so it is stronger than the proven bound and rests on that
    conjecture.

**one-electron exactness**
    For :math:`N=1` there is nothing to correlate, so
    :math:`V_{ee}^{\rm SCE}=0` and :math:`W_\infty=-U=-E_{\rm H}`; and Fock
    exchange gives :math:`W_0=-E_{\rm H}` as well.  *Both endpoints coincide*,
    so :math:`e_{\rm xc}=-E_{\rm H}` for **any** :math:`\Phi`.  The local
    point-charge model of :math:`w_\infty` does not know about :math:`N` and
    would break this, so it is switched off in one-electron regions by the
    indicator :math:`\theta_1` below.  This is the condition a hole local in the
    interelectronic distance cannot satisfy at all.

**uniform-gas limit**
    :math:`\Phi` is anchored at the value that reproduces LSDA and deviates from
    it only through the inhomogeneity gate :math:`G(s,\alpha)`, which vanishes
    if and only if the density is uniform.

**size consistency**, **spin-label symmetry**
    Every ingredient is a local function of :math:`\mathbf r`; the network is
    evaluated on both spin orderings and averaged.

**correct asymptotic potential**
    Inherited from :math:`w_0`: exact exchange gives :math:`v_x\to-1/r`, which
    no semilocal functional does.

The price is that :math:`w_0` is orbital-dependent, so this is a
hybrid-cost functional rather than a semilocal one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .constants import DEFAULT_EPS, PI
from .energy import XCResult, spin_lda_exchange_energy_density, spin_lda_xc_energy_density
from .radial_hole import (
    bounded_scaling_features,
    inhomogeneity_gate,
    semilocal_invariants,
)
from .hartree import self_interaction_energy_density, single_orbital_indicator
from .lambda_curve import LambdaCurveTransformer
from .sce import (
    correlation_strength,
    interpolation_shape_from_endpoints,
    sce_energy_density,
    sce_zero_point_energy_density,
)


def phi_from_shape(a: torch.Tensor) -> torch.Tensor:
    r"""``Phi(a) = 2/(1+sqrt(1+a))``, the ``lambda``-integral of the AC shape."""

    return 2.0 / (1.0 + torch.sqrt(1.0 + torch.clamp(a, min=0.0)))


def shape_from_phi(phi: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    r"""``a(Phi) = (2/Phi - 1)^2 - 1``, the exact inverse of :func:`phi_from_shape`."""

    safe = torch.clamp(phi, min=eps, max=1.0 - eps)
    return (2.0 / safe - 1.0).pow(2) - 1.0


def one_electron_indicator(
    invariants: dict[str, torch.Tensor],
    alpha_width: float = 0.30,
    polarization_width: float = 0.30,
) -> torch.Tensor:
    r"""Smooth indicator of a one-electron region, in ``[0, 1]``.

    A one-electron region is characterized by *two* simultaneous facts: the
    kinetic energy density is von Weizsaecker, :math:`\alpha=0`, so a single
    orbital is occupied; and the spin polarization is complete,
    :math:`|\zeta|=1`, so that orbital holds one electron rather than two.

    .. math::

        \theta_1=\exp\!\left[-\left(\frac{\alpha}{a_1}\right)^2\right]
                 \exp\!\left[-\left(\frac{1-\zeta^2}{b_1}\right)^2\right]

    Both factors are needed.  A two-electron singlet also has :math:`\alpha=0`
    but :math:`\zeta=0`, and there the endpoints do *not* coincide -- a
    two-electron system has real correlation.  A spin-polarized many-electron
    region has :math:`|\zeta|=1` but :math:`\alpha\neq0`.
    """

    alpha = invariants["alpha"]
    zeta = invariants["zeta"]
    # 1 - zeta^2 rather than 1 - |zeta|: both vanish only at |zeta| = 1, but
    # |zeta| has a cusp at zeta = 0, where every closed shell sits, and it put
    # a 4e-4 relative jump into v_xc there.
    return torch.exp(-(alpha / alpha_width).pow(2)) * torch.exp(
        -((1.0 - zeta.pow(2)) / polarization_width).pow(2)
    )


@dataclass(frozen=True)
class ACInterpolationResult:
    """Outputs and diagnostics of the adiabatic-connection interpolation."""

    xc_energy: torch.Tensor
    xc_energy_density: torch.Tensor
    phi: torch.Tensor
    shape_parameter: torch.Tensor
    exchange_energy_density: torch.Tensor
    sce_energy_density: torch.Tensor
    effective_sce_energy_density: torch.Tensor
    one_electron_indicator: torch.Tensor
    inhomogeneity_gate: torch.Tensor
    correlation_strength: torch.Tensor
    lower_bound_residual: torch.Tensor
    upper_bound_residual: torch.Tensor
    #: The learned pairwise dispersion energy when the term is enabled, else
    #: ``None``.  It is included in ``xc_energy`` and absent from
    #: ``xc_energy_density``, which is the semilocal part alone.
    dispersion_energy: torch.Tensor | None = None
    #: Positivity line-search step of the exchange sub-model, ``[N]`` in
    #: ``[0, 1]``, or ``None`` where there is no such sub-model.  Exposed under
    #: the name :class:`~attn_dft.energy.XCResult` uses, because the Stage 1
    #: feasibility penalty reads it from whatever the model returns; without it
    #: Stage 1 raised ``AttributeError`` for the adiabatic-connection functional.
    feasible_step: torch.Tensor | None = None

    @property
    def total_xc_energy(self) -> torch.Tensor:
        """Alias for :attr:`xc_energy`.

        ``attn_dft.training.molecule_total_energy`` reads ``total_xc_energy``
        from whatever the model returns, which is the name
        :class:`~attn_dft.energy.XCResult` uses.  Exposing it here lets the
        adiabatic-connection functionals be trained by the existing loop with
        no special casing.
        """

        return self.xc_energy

class ACInterpolationFunctional(nn.Module):
    r"""Learn one bounded scalar field between two exactly known endpoints.

    ``forward`` needs the exact-exchange energy density ``w0`` in addition to
    the usual meta-GGA variables; build it with
    :func:`attn_dft.exx.exchange_energy_density_from_pyscf`.
    """

    uses_external_hartree = False
    requires_exchange_energy_density = True

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 3,
        nonlocal_mode: str = "local",
        attention_cutoff: float = 4.0,
        gate_scale: float = 4.0,
        deviation_scale: float = 4.0,
        sce_calibration: str = "wigner",
        alpha_width: float = 0.30,
        polarization_width: float = 0.30,
        use_dispersion: bool = False,
        eps: float = DEFAULT_EPS,
    ) -> None:
        super().__init__()
        from .attention import AtomCenteredFactorizedAttentionBlock, ResidualMLP
        from .dispersion import LearnedDampedDispersion

        if nonlocal_mode not in {"attf", "local"}:
            raise ValueError("nonlocal_mode must be 'attf' or 'local'")
        self.gate_scale = gate_scale
        self.deviation_scale = deviation_scale
        self.sce_calibration = sce_calibration
        self.alpha_width = alpha_width
        self.polarization_width = polarization_width
        self.eps = eps
        # descriptors: 5 scaling-invariant + r_s + the strong-correlation
        # coordinate eta of Eq. (idea 3)
        self.encoder = ResidualMLP(
            in_dim=7, hidden_dim=hidden_dim, out_dim=hidden_dim,
            num_layers=num_layers, activation="silu",
        )
        self.nonlocal_block = (
            AtomCenteredFactorizedAttentionBlock(
                embedding_dim=hidden_dim,
                latent_dim=max(8, hidden_dim // 2),
                cutoff=attention_cutoff,
            )
            if nonlocal_mode == "attf"
            else None
        )
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

    def _descriptors(
        self,
        invariants: dict[str, torch.Tensor],
        eta: torch.Tensor,
        swap: bool,
    ) -> torch.Tensor:
        rs = invariants["rs"]
        return torch.cat(
            [
                bounded_scaling_features(invariants, swap=swap),
                (rs / (1.0 + rs)).unsqueeze(-1),
                eta.unsqueeze(-1),
            ],
            dim=-1,
        )

    def forward(
        self,
        rho_up: torch.Tensor,
        rho_down: torch.Tensor,
        grad_rho_up: torch.Tensor,
        grad_rho_down: torch.Tensor,
        tau_up: torch.Tensor,
        tau_down: torch.Tensor,
        quadrature_weights: torch.Tensor,
        exchange_energy_density: torch.Tensor,
        grid_positions: torch.Tensor | None = None,
        atom_positions: torch.Tensor | None = None,
        atomic_numbers: torch.Tensor | None = None,
    ) -> ACInterpolationResult:
        if exchange_energy_density.shape != rho_up.shape:
            raise ValueError("exchange_energy_density must match the density grid")
        invariants = semilocal_invariants(
            rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down
        )
        rho = rho_up + rho_down
        w0 = exchange_energy_density
        w_inf = sce_energy_density(rho, calibration=self.sce_calibration)

        # In a one-electron region the two endpoints coincide exactly at -E_H.
        # The local SCE model does not know the electron number, so it is faded
        # out there; this is what preserves the exact one-electron limit.
        theta = one_electron_indicator(
            invariants, self.alpha_width, self.polarization_width
        )
        w_inf_eff = w0 + (1.0 - theta) * (w_inf - w0)
        # The adiabatic-connection inequality W_infty <= E_xc <= W_0 holds for
        # the *integrals*.  Its pointwise analogue is not guaranteed, because
        # the point-charge model of w_infty is a local approximation that can
        # exceed the exact-exchange energy density in some regions (measured:
        # by 7e-5 Eh/bohr^3 in He).  Where that happens the span w0 - w_inf_eff
        # would change sign and Phi in (0,1) would no longer place e_xc between
        # the endpoints.  Clamping the lower endpoint to w0 says "no
        # strong-correlation lowering is available here", which is the
        # conservative reading of a model that has locally failed, and it makes
        # both bounds hold pointwise as well as globally.
        w_inf_eff = torch.minimum(w_inf_eff, w0)

        eta = correlation_strength(w0, rho, calibration=self.sce_calibration)
        gate = inhomogeneity_gate(invariants, scale=self.gate_scale)

        # Anchor: the value of Phi that reproduces LSDA exactly.  The span
        # w0 - w_inf_eff vanishes in one-electron regions, where any Phi gives
        # the same (exact) answer, so the division is guarded and the anchor is
        # irrelevant there.
        span = w0 - w_inf_eff
        lsda = spin_lda_xc_energy_density(rho_up, rho_down)
        # span >= 0 by construction.  The test is span > 0, not an absolute
        # threshold: span ~ n^{4/3}, and a fixed 1e-12 is reached below
        # n ~ 1e-9, which made the anchor depend on the density scale.
        safe_span = torch.where(span > 0.0, span, torch.ones_like(span))
        anchor = torch.where(
            span > 0.0,
            (lsda - w_inf_eff) / safe_span,
            torch.full_like(span, 0.5),
        ).clamp(1.0e-6, 1.0 - 1.0e-6)

        h = None
        for swap in (False, True):
            features = self._descriptors(invariants, eta, swap)
            encoded = self.encoder(features)
            h = encoded if h is None else h + encoded
        h = 0.5 * h
        if self.nonlocal_block is not None:
            if grid_positions is None or atom_positions is None:
                raise ValueError("the nonlocal block requires grid_positions and atom_positions")
            h = h + self.nonlocal_block(
                h=h,
                grid_positions=grid_positions,
                atom_positions=atom_positions,
                quadrature_weights=quadrature_weights,
                damping=self.nonlocal_block.dimensionless_damping(invariants),
            )

        # Phi = sigmoid(logit(anchor) + G * bounded deviation).  Working on the
        # logit keeps Phi strictly inside (0,1) for every parameter value, so
        # both adiabatic-connection bounds hold identically; and G = 0 returns
        # the anchor, hence LSDA, exactly.
        deviation = self.deviation_scale * torch.tanh(self.head(h).squeeze(-1))
        logit = torch.log(anchor) - torch.log1p(-anchor)
        phi = torch.sigmoid(logit + gate * deviation)

        energy_density = w_inf_eff + span * phi
        xc_energy = torch.sum(energy_density * quadrature_weights)
        dispersion_energy = None
        if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            xc_energy = xc_energy + dispersion_energy
        return ACInterpolationResult(
            xc_energy=xc_energy,
            xc_energy_density=energy_density,
            phi=phi,
            shape_parameter=shape_from_phi(phi),
            exchange_energy_density=w0,
            sce_energy_density=w_inf,
            effective_sce_energy_density=w_inf_eff,
            one_electron_indicator=theta,
            inhomogeneity_gate=gate,
            correlation_strength=eta,
            lower_bound_residual=energy_density - w_inf_eff,
            upper_bound_residual=w0 - energy_density,
            dispersion_energy=dispersion_energy,
        )

    def energy(self, **kwargs) -> XCResult:
        """Return the standard :class:`~attn_dft.energy.XCResult` wrapper."""

        result = self.forward(**kwargs)
        rho = torch.clamp(
            kwargs["rho_up"] + kwargs["rho_down"], min=torch.finfo(kwargs["rho_up"].dtype).eps
        )
        dispersion = result.dispersion_energy
        return XCResult(
            energy_density=result.xc_energy_density,
            epsilon_xc=result.xc_energy_density / rho,
            semilocal_xc_energy=(
                result.xc_energy if dispersion is None else result.xc_energy - dispersion
            ),
            dispersion_energy=dispersion,
            total_xc_energy=result.xc_energy,
        )


class SemilocalACFunctional(nn.Module):
    r"""Adiabatic-connection interpolation with a **semilocal** upper endpoint.

    Identical in structure to :class:`ACInterpolationFunctional`, but the
    :math:`\lambda\to0` endpoint is the model's own constraint-exact exchange
    energy density rather than Fock exchange.  The whole functional is therefore
    :math:`O(N_g)` and needs no orbitals beyond the meta-GGA variables.

    .. math::

        e_{\rm xc} = w_\infty^{\rm eff}
        + \left[w_0^{\rm sl} - w_\infty^{\rm eff}\right]\Phi,
        \qquad \Phi=\frac{2}{1+\sqrt{1+a}}\in(0,1)

    with :math:`w_0^{\rm sl}` produced by
    :class:`~attn_dft.radial_hole.LocalRadialHoleTransport` in exchange-only
    mode -- a normalized, positive, Pauli-correct hole whose energy is exactly
    Slater for the uniform gas and exactly :math:`-5Z/16` for every hydrogenic
    one-electron density -- and :math:`w_\infty` the strong-coupling limit of
    :mod:`attn_dft.sce`.

    What survives the loss of exact exchange
    ----------------------------------------
    ``one-electron exactness``
        :math:`\theta_1\to1` collapses the two endpoints onto :math:`w_0^{\rm
        sl}`, which is already exact there.  So :math:`e_{\rm xc}=w_0^{\rm sl}`
        for *any* :math:`\Phi` -- the condition is doubly protected, by the
        endpoint collapse and by the gating of the network.
    ``uniform-gas limit``
        :math:`\Phi` is anchored at the value reproducing LSDA and departs from
        it only through :math:`G(s,\alpha)`.
    ``lower bound`` :math:`e_{\rm xc}\ge w_\infty^{\rm eff}`
        Holds by construction for any :math:`w_0`, since :math:`\Phi\in(0,1)`.
        It is a *model* bound, not a theorem: the monotonicity of
        :math:`W_\lambda` is proven for the integrated curve only, and
        :math:`w_\infty` is the point-charge-plus model, not the exact
        strong-coupling energy density.  With the Wigner calibration its
        coefficient is the conjectured optimal Lieb--Oxford constant, so it is
        stronger than the proven Lieb--Oxford bound and rests on that
        conjecture.
    ``size consistency``, ``spin symmetry``, ``exchange uniform scaling``
        All inherited from the exchange sub-model, which is local and built from
        scaling-invariant descriptors.

    What is lost, and why it is unavoidable
    ---------------------------------------
    The upper bound :math:`e_{\rm xc}\le w_0` is no longer the *theorem*
    :math:`E_{\rm xc}\le E_x^{\rm exact}`; it is exact wherever the model
    exchange is exact -- the uniform gas and one-electron densities -- and a
    controlled approximation in between.

    More importantly, **fractional-charge linearity cannot be recovered**.  The
    exact requirement for a scaled one-electron density is
    :math:`E_{\rm xc}[fn]=-f^2U[n]`, whereas any functional of :math:`n^{4/3}`
    gives :math:`f^{4/3}`.  Since :math:`U[fn]=f^2U[n]` is a *nonlocal*
    quantity, no semilocal form can track it; this is exactly why the
    exact-exchange version of this functional satisfies the condition to
    :math:`10^{-11}` and this one does not.  The residual delocalization error
    is reported by the tests rather than hidden.
    """

    uses_external_hartree = False
    requires_exchange_energy_density = False
    #: ``molecule_total_energy`` forwards ``v_hartree`` only to models that
    #: advertise this, so a dataset carrying the potential stays compatible
    #: with models that cannot use it.
    #: Set per instance from ``use_hartree_endpoint``; the training loop only
    #: forwards ``v_hartree`` to models that advertise it.
    accepts_hartree_potential = False

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 3,
        nonlocal_mode: str = "local",
        attention_cutoff: float = 4.0,
        gate_scale: float = 4.0,
        deviation_scale: float = 4.0,
        exchange_deviation_scale: float = 0.15,
        sce_calibration: str = "wigner",
        alpha_width: float = 0.30,
        polarization_width: float = 0.30,
        sic_alpha_width: float = 0.10,
        sic_polarization_width: float = 0.10,
        use_hartree_endpoint: bool = False,
        use_dispersion: bool = False,
        lambda_nodes: int = 0,
        lambda_head: str = "transformer",
        feature_map: str = "mobius",
        eps: float = DEFAULT_EPS,
    ) -> None:
        super().__init__()
        from .attention import AtomCenteredFactorizedAttentionBlock, ResidualMLP
        from .dispersion import LearnedDampedDispersion
        from .lambda_curve import LAMBDA_HEADS
        from .nonlocal_density import DensityAttentionBlock
        from .radial_hole import LocalRadialHoleTransport, make_radial_hole_basis

        if nonlocal_mode not in {"attf", "density", "local"}:
            raise ValueError("nonlocal_mode must be 'attf', 'density' or 'local'")
        if not 0.0 < sic_alpha_width <= alpha_width:
            raise ValueError("sic_alpha_width must lie in (0, alpha_width]")
        self.gate_scale = gate_scale
        self.deviation_scale = deviation_scale
        self.sce_calibration = sce_calibration
        self.alpha_width = alpha_width
        self.polarization_width = polarization_width
        # A *sharper* indicator gates the self-interaction endpoint.
        #
        # theta_1 with width 0.30 is 1.5e-5 at a uniform density -- negligible
        # against a quantity of the same size as e_x, which is why the blend of
        # Sec. "One-electron exactness" can use it.  It is NOT negligible here:
        # -n v_H/2 is a Hartree-sized energy density, larger than e_x by roughly
        # the number of electrons in the region, so a 1.5e-5 leak is amplified.
        # Narrowing the widths to 0.10 makes the indicator 4.5e-44 at alpha = 1,
        # which is zero in double precision.
        self.sic_alpha_width = sic_alpha_width
        self.sic_polarization_width = sic_polarization_width
        # OFF by default.  The endpoint -(1/2) sum_sigma n_sigma v_H[n_sigma]
        # assumes the same-spin hole is -n_sigma(r'), which integrates to
        # -N_sigma.  The exact hole integrates to -1, so the expression
        # overcounts by exactly the number of electrons in the spin channel:
        # sevenfold in a nitrogen atom.  It is valid only for systems that are
        # GLOBALLY one- or two-electron, and no semilocal indicator can detect
        # that, because alpha -> 0 in the core of every atom.  Enable it
        # deliberately for H, He, H2 and fractional occupations of them; leave
        # it off otherwise, where the bounded one-electron calibration of
        # ONE_ELECTRON_ENHANCEMENT carries the same limit correctly.
        self.use_hartree_endpoint = use_hartree_endpoint
        self.accepts_hartree_potential = use_hartree_endpoint
        self.eps = eps
        self.nonlocal_mode = nonlocal_mode
        if feature_map not in {"mobius", "log"}:
            raise ValueError('feature_map must be "mobius" or "log"')
        self.feature_map = feature_map

        # Upper endpoint: the constraint-exact semilocal exchange hole.
        self.exchange = LocalRadialHoleTransport(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            basis=make_radial_hole_basis(),
            gate_scale=gate_scale,
            deviation_scale=exchange_deviation_scale,
            # No nonlocal block on the exchange sub-model: it runs in
            # exchange-only mode, where the correlation branch -- the only
            # consumer of the nonlocal message -- is inactive.  Attaching one
            # would compute a message and discard it.  The interpolation field
            # below carries the nonlocal context instead, which is also where it
            # belongs physically: w_0 is a semilocal exchange model, and it is
            # Phi that must know about the environment.
            nonlocal_block=None,
            exchange_only=True,
            feature_map=feature_map,
            # The Lieb-Oxford cap stays ON.  An earlier version disabled it on
            # the grounds that "the AC bounds below are stronger", which is
            # wrong: w_inf_eff <= e_xc <= w_0 is stated *relative to* w_0 and
            # says nothing about w_0 itself.  With the cap off, randomized
            # parameters drove w_0 positive at 213 of 300 grid points and the
            # total E_xc to +3.8 Eh -- while every AC residual stayed
            # non-negative, because the bounds were being satisfied around an
            # unphysical endpoint.
            enforce_lieb_oxford=True,
            # The strong-coupling floor is a bound on e_xc, not on exchange, so
            # it does not apply to this sub-model; the interpolation below
            # imposes it on the total.  (Passing True here was inert -- the
            # exchange-only branch skips it -- and only misled the reader.)
            enforce_sce_bound=False,
        )
        # The interpolation field.
        # 8 inputs: 5 bounded scaling features, r_s/(1+r_s), eta, and the
        # three-point (ISI) interpolation shape of Eq. a = ((w0-w_inf)/w'_inf)^2.
        self.encoder = ResidualMLP(
            in_dim=8, hidden_dim=hidden_dim, out_dim=hidden_dim,
            num_layers=num_layers, activation="silu",
        )
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Idea 5.  With lambda_nodes > 0 the scalar head is replaced by a
        # transformer over the coupling constant: it predicts the whole curve
        # W_lambda on a Gauss-Legendre grid, with both exact endpoints supplied
        # as frozen *input* tokens.  Monotonicity and both bounds then hold by
        # construction rather than by clipping.  See attn_dft.lambda_curve.
        # lambda_head="mlp" is the control: identical output parametrization
        # with the token attention replaced by an MLP on (h, eta).  See
        # attn_dft.lambda_curve.LambdaCurveMLP for why that is the right control.
        if lambda_head not in LAMBDA_HEADS:
            raise ValueError(f"lambda_head must be one of {sorted(LAMBDA_HEADS)}")
        self.lambda_head = lambda_head
        self.lambda_curve = (
            LAMBDA_HEADS[lambda_head](embedding_dim=hidden_dim, n_nodes=lambda_nodes)
            if lambda_nodes > 0
            else None
        )
        # "density" is local softmax attention over the electrons near each
        # point, weighted by the electron count of each grid cell, so E_xc
        # remains a pure functional of n -- see attn_dft.nonlocal_density.
        # Both it and "attf" are exactly translation and rotation invariant
        # and size consistent; "attf" is several times cheaper on a CPU.
        if nonlocal_mode == "attf":
            self.nonlocal_block = AtomCenteredFactorizedAttentionBlock(
                embedding_dim=hidden_dim,
                latent_dim=max(8, hidden_dim // 2),
                cutoff=attention_cutoff,
            )
        elif nonlocal_mode == "density":
            self.nonlocal_block = DensityAttentionBlock(
                embedding_dim=hidden_dim,
                cutoff=attention_cutoff,
            )
        else:
            self.nonlocal_block = None
        # sigmoid(0)*2 - 1 = 0, so the anchor starts as the pure uniform-gas
        # value and the untrained functional reduces to LSDA exactly
        self.isi_mixing = nn.Parameter(torch.zeros(()))
        # The coupling-averaged on-top pair factor as a second candidate anchor.
        #
        # Phi and <g(0)> = int_0^1 g_lambda(0) dlambda are the same kind of
        # object: dimensionless, in (0,1), tending to 1 when the electrons are
        # uncorrelated and to 0 under strong correlation.  For the analytic
        # prior g_lambda(0) = 1 - lambda(1 - g_*) the integral is exact,
        #
        #     <g(0)> = 1 - (1 - g_*)/2 = (2 + r_s) / [2 (1 + r_s)],
        #
        # so on its own it is a function of r_s and adds nothing.  What makes it
        # informative is the nonlocal correction: FCI shows the exact on-top
        # collapses towards 0.01 at H2/4a0 while any function of r_s returns
        # 0.32 and rises, and that collapse is static correlation.
        self.on_top_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.on_top_head.weight)
        nn.init.zeros_(self.on_top_head.bias)
        self.on_top_mixing = nn.Parameter(torch.zeros(()))
        self.on_top_scale = 2.0
        self.dispersion = LearnedDampedDispersion() if use_dispersion else None

    @property
    def pointwise(self) -> bool:
        """Whether the energy is a sum of per-point terms, ``E = sum_i w_i e(x_i)``.

        True without a nonlocal block.  The SCF path then evaluates the grid in
        independent blocks, which bounds memory and gives the same energy and
        potential; a nonlocal model must see the whole grid at once.
        """

        return self.nonlocal_block is None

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
    ) -> ACInterpolationResult:
        use_nonlocal = self.nonlocal_block is not None and (
            self.nonlocal_mode == "density" or atom_positions is not None
        )
        # The invariants are computed once and shared with the exchange
        # sub-model, which would otherwise rebuild the same tensors.
        invariants = semilocal_invariants(
            rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down
        )
        exchange = self.exchange(
            rho_up=rho_up,
            rho_down=rho_down,
            grad_rho_up=grad_rho_up,
            grad_rho_down=grad_rho_down,
            tau_up=tau_up,
            tau_down=tau_down,
            quadrature_weights=quadrature_weights,
            invariants=invariants,
        )
        w0 = exchange.xc_energy_density
        rho = rho_up + rho_down

        # Idea 1: replace the semilocal exchange endpoint by the EXACT one
        # wherever the region holds a single electron.  For a rank-one density
        # matrix the exchange hole is exactly -n(r'), so
        #
        #     w_0(r) = -n(r) v_H(r) / 2,
        #
        # and because v_H is linear in the density this carries occupation as
        # f^2 rather than f^{4/3}.  That is precisely the exponent piecewise
        # linearity of E(N) demands, so fractional-charge linearity -- provably
        # unreachable with any functional of n^{4/3} -- becomes exact, at the
        # cost of one Poisson solve that self-consistent codes already perform.
        if v_hartree is not None and self.use_hartree_endpoint:
            # Accept either the spin-resolved potentials, [2, N], or the total
            # potential, [N].  The total form is exact only when one spin
            # channel is empty; for a closed-shell singlet it is too large by
            # exactly a factor of two, so the spin-resolved input is required
            # for two-electron exactness.
            if v_hartree.ndim == 2 and v_hartree.shape[0] == 2:
                if v_hartree.shape[1] != rho.shape[0]:
                    raise ValueError("v_hartree must match the density grid")
                v_up, v_down = v_hartree[0], v_hartree[1]
            elif v_hartree.shape == rho.shape:
                # legacy/one-electron: the whole density sits in one channel
                v_up, v_down = v_hartree, v_hartree
            else:
                raise ValueError("v_hartree must have shape [N] or [2, N]")
            # The gate is alpha alone.  alpha = 0 says the occupied orbitals are
            # all proportional -- a single spatial orbital -- which is true both
            # for one electron and for a two-electron singlet.  Demanding
            # |zeta| = 1 as well would switch the exact endpoint off for He, H2
            # and every closed-shell two-electron system, where it is equally
            # exact.
            theta_sic = single_orbital_indicator(invariants, self.sic_alpha_width)
            exact = self_interaction_energy_density(rho_up, rho_down, v_up, v_down)
            w0 = w0 + theta_sic * (exact - w0)
        w_inf = sce_energy_density(rho, calibration=self.sce_calibration)
        theta = one_electron_indicator(
            invariants, self.alpha_width, self.polarization_width
        )
        w_inf_eff = torch.minimum(w0 + (1.0 - theta) * (w_inf - w0), w0)

        eta = correlation_strength(w0, rho, calibration=self.sce_calibration)
        gate = inhomogeneity_gate(invariants, scale=self.gate_scale)

        # Idea 2: the three-point (ISI-family) shape.  The interpolation
        # w_lambda = w_inf + (w_0 - w_inf)(1 + a lambda)^{-1/2} already decays
        # with the physically correct lambda^{-1/2} tail; matching the
        # coefficient of that tail to the strong-coupling zero-point term
        # w'_inf *determines* a with no free parameter,
        #
        #     a = ((w_0 - w_inf) / w'_inf)^2 ,
        #
        # so all three exact pieces of the curve -- both endpoints and the
        # leading approach to the strong-coupling one -- are satisfied at once.
        # It enters as a DESCRIPTOR, never as an imposed value: Phi remains
        # anchored on the uniform-gas value so the LSDA limit stays exact, and
        # an inaccurate zero-point prefactor can therefore cost accuracy but
        # can never violate an exact condition.
        w_inf_prime = sce_zero_point_energy_density(rho)
        phi_isi = phi_from_shape(
            interpolation_shape_from_endpoints(w0, w_inf, w_inf_prime)
        )

        span = w0 - w_inf_eff
        # THE ANCHOR CARRIES CORRELATION, NOT THE TOTAL:
        #
        #     e_anchor = w_0 + (1 - theta_#) e_c^PW92 ,
        #     Phi_anchor = 1 + (1 - theta_#) e_c^PW92 / span .
        #
        # An earlier anchor reproduced e_xc^LSDA itself.  That lies in (0, 1)
        # only where e^LSDA < w_0, and w_0 carries the one-electron calibration
        # F_1 = 1.166 x Slater wherever alpha_sigma -> 0 -- all of He and H2 and
        # every 1s core -- so there it clamped at 1 - 1e-6.  The untrained
        # energy was min(e^LSDA, w_0); correlation was exactly zero over 43-87%
        # of the XC energy of real molecules (He: E_c = -4.8 mEh, exact -42);
        # and the head received gradients attenuated by ~1e-6.  This anchor
        # lies in (0, 1) wherever |e_c| < span, which fails only beyond
        # r_s ~ 10^2.  At the uniform gas w_0 is Slater exactly and
        # theta_# < 4e-44, so the LSDA limit is unchanged; the sharp indicator
        # theta_# switches correlation off for one electron.
        # span >= 0 by construction.  The test is span > 0, not an absolute
        # threshold: span ~ n^{4/3}, and a fixed 1e-12 is reached below
        # n ~ 1e-9, which made the anchor depend on the density scale.
        correlation = (
            spin_lda_xc_energy_density(rho_up, rho_down)
            - spin_lda_exchange_energy_density(rho_up, rho_down)
        ) * (1.0 - one_electron_indicator(invariants, 0.1, 0.1))
        safe_span = torch.where(span > 0.0, span, torch.ones_like(span))
        anchor = torch.where(
            span > 0.0,
            1.0 + correlation / safe_span,
            torch.full_like(span, 0.5),
        ).clamp(1.0e-6, 1.0 - 1.0e-6)

        # Anchor on PHYSICS where the density is inhomogeneous, on LSDA only
        # where it must be.
        #
        # Anchoring Phi on the LSDA-reproducing value everywhere pins the
        # untrained functional to LSDA no matter how good the endpoints get --
        # measured, improving w_0 by the full gradient expansion moved the
        # atomization error not at all, because the anchor simply re-solved for
        # the same answer.  The three-point value Phi_ISI is instead a
        # parameter-free prediction from three exact limits (w_0, w_inf and the
        # strong-coupling slope w'_inf), so it carries real information.
        #
        # The two are blended on the LOGIT, weighted by the inhomogeneity gate:
        # at G = 0 the uniform-gas anchor is recovered exactly, so the LSDA
        # limit survives untouched; at G = 1 the interpolation is pure ISI.
        # Working on the logit keeps the blend inside (0, 1) for free.
        logit_uniform = torch.log(anchor) - torch.log1p(-anchor)
        safe_isi = phi_isi.clamp(1.0e-6, 1.0 - 1.0e-6)
        logit_isi = torch.log(safe_isi) - torch.log1p(-safe_isi)
        # The mixing is LEARNED, not asserted, and initialized at zero.
        #
        # Hard-blending all the way to ISI was measured and is worse: 34.20 ->
        # 44.75 kcal/mol.  That is not surprising: w'_inf is the gradient-free
        # point-charge-plus estimate (Seidl, Perdew and Kurth, PRA 62, 012502
        # (2000)), whose accuracy for molecules is limited, so Phi_ISI is a
        # prediction of uncertain accuracy.  But it is genuine information the
        # LSDA anchor does not contain, and which combination is right is an
        # empirical question.
        #
        # So the blend weight is a parameter initialized to zero: the untrained
        # functional is exactly the LSDA-anchored one, and training may move
        # towards ISI if the data support it.  This is the appropriate division
        # of labour -- the exact limits are imposed, the uncertain interpolation
        # between them is learned.
        mix = torch.sigmoid(self.isi_mixing) * 2.0 - 1.0
        logit_anchor = logit_uniform + gate * mix * (logit_isi - logit_uniform)

        h = None
        for swap in (False, True):
            rs = invariants["rs"]
            features = torch.cat(
                [
                    bounded_scaling_features(
                        invariants, swap=swap, feature_map=self.feature_map
                    ),
                    (
                        torch.log1p(rs) if self.feature_map == "log" else rs / (1.0 + rs)
                    ).unsqueeze(-1),
                    eta.unsqueeze(-1),
                    phi_isi.unsqueeze(-1),
                ],
                dim=-1,
            )
            encoded = self.encoder(features)
            h = encoded if h is None else h + encoded
        h = 0.5 * h
        if use_nonlocal:
            if grid_positions is None:
                raise ValueError("a nonlocal block requires grid_positions")
            damping = self.nonlocal_block.dimensionless_damping(invariants)
            if self.nonlocal_mode == "density":
                h = h + self.nonlocal_block(
                    h=h,
                    rho=rho,
                    grid_positions=grid_positions,
                    quadrature_weights=quadrature_weights,
                    damping=damping,
                )
            else:
                h = h + self.nonlocal_block(
                    h=h,
                    grid_positions=grid_positions,
                    atom_positions=atom_positions,
                    quadrature_weights=quadrature_weights,
                    damping=damping,
                )

        # The on-top anchor, built from h so that it carries the nonlocal
        # message, bounded in (0,1) by the sigmoid and zero-initialised so the
        # untrained functional is unchanged.
        analytic_on_top = torch.reciprocal(1.0 + invariants["rs"])
        coupling_averaged = 0.5 * (1.0 + analytic_on_top)
        safe_ot = coupling_averaged.clamp(1.0e-6, 1.0 - 1.0e-6)
        logit_on_top = (
            torch.log(safe_ot) - torch.log1p(-safe_ot)
            + self.on_top_scale * torch.tanh(self.on_top_head(h).squeeze(-1))
        )
        mix_ot = torch.sigmoid(self.on_top_mixing) * 2.0 - 1.0
        logit_anchor = logit_anchor + gate * mix_ot * (logit_on_top - logit_uniform)

        # The interpolation field is gated by G *and* by (1 - theta_1): the
        # uniform gas must return LSDA and a one-electron region must return the
        # calibrated exchange, and in both cases the network must be silent.
        if self.lambda_curve is not None:
            # The transformer returns the *difference* between its own descent
            # and the analytic one, both quadratured on the same nodes, so the
            # rule's error is common to the two and cancels identically.  That
            # is what lets the uniform-gas limit stay exact in closed form: at
            # gate = 0 the correction is multiplied by zero and Phi is the
            # analytic anchor, never a quadrature of it.
            #
            # Sign: the descent is S = 1 - phi, so a curve that falls faster
            # than the anchor (positive correction) means a smaller Phi.
            correction, descent = self.lambda_curve(h, eta, shape_from_phi(anchor))
            deviation = -self.deviation_scale * correction
        else:
            descent = None
            deviation = self.deviation_scale * torch.tanh(self.head(h).squeeze(-1))
        phi = torch.sigmoid(logit_anchor + gate * (1.0 - theta) * deviation)

        energy_density = w_inf_eff + span * phi
        xc_energy = torch.sum(energy_density * quadrature_weights)
        dispersion_energy = None
        if self.dispersion is not None and atomic_numbers is not None and atom_positions is not None:
            dispersion_energy = self.dispersion(atomic_numbers, atom_positions)
            xc_energy = xc_energy + dispersion_energy
        return ACInterpolationResult(
            xc_energy=xc_energy,
            xc_energy_density=energy_density,
            phi=phi,
            shape_parameter=shape_from_phi(phi),
            exchange_energy_density=w0,
            sce_energy_density=w_inf,
            effective_sce_energy_density=w_inf_eff,
            one_electron_indicator=theta,
            inhomogeneity_gate=gate,
            correlation_strength=eta,
            lower_bound_residual=energy_density - w_inf_eff,
            upper_bound_residual=w0 - energy_density,
            dispersion_energy=dispersion_energy,
            feasible_step=exchange.feasible_step,
        )

    def energy(self, **kwargs) -> XCResult:
        """Return the standard :class:`~attn_dft.energy.XCResult` wrapper."""

        result = self.forward(**kwargs)
        rho = torch.clamp(
            kwargs["rho_up"] + kwargs["rho_down"], min=torch.finfo(kwargs["rho_up"].dtype).eps
        )
        dispersion = result.dispersion_energy
        return XCResult(
            energy_density=result.xc_energy_density,
            epsilon_xc=result.xc_energy_density / rho,
            semilocal_xc_energy=(
                result.xc_energy if dispersion is None else result.xc_energy - dispersion
            ),
            dispersion_energy=dispersion,
            total_xc_energy=result.xc_energy,
        )
