r"""Is the energy of a meta-GGA bounded against rapid oscillations of the orbitals?

A self-consistent calculation minimizes :math:`T_s[\{\psi_i\}]+E_{\rm xc}[n,\nabla n,\tau]`
and potential energies.  Add to each occupied spin orbital a small ripple of wave vector
:math:`k\,\mathbf q`,

.. math::

    \delta\psi_i(\mathbf r)=\frac{c_i}{k}\sin(k\,\mathbf q\cdot\mathbf r),\qquad
    \nabla\delta\psi_i=c_i\,\mathbf q\cos(k\,\mathbf q\cdot\mathbf r).

For large :math:`k` the density and the potential energy do not change, but
:math:`\nabla n_\sigma` and :math:`\tau_\sigma` do.  To second order the energy density
changes by :math:`\tfrac12\cos^2(k\,\mathbf q\cdot\mathbf r)\;c^{\sf T}Kc` with

.. math::

    c^{\sf T}Kc=\sum_\sigma(1+v_\tau^\sigma)|c_\sigma|^2
        +\sum_{\mu\nu}H_{\mu\nu}\,t_\mu t_\nu,\qquad
    t=\Bigl(\sum_{i\in\sigma}2\psi_ic_i,\ \sum_{i\in\sigma}c_i\,\mathbf q\cdot\nabla\psi_i
        \Bigr)_{\sigma=\uparrow,\downarrow},

where :math:`v_\tau^\sigma=\partial e_{\rm xc}/\partial\tau_\sigma` and :math:`H` holds the
second derivatives of :math:`e_{\rm xc}` with respect to
:math:`(\mathbf q\cdot\nabla n_\sigma,\tau_\sigma)`.  Without exchange and correlation
:math:`K=1`.  If :math:`K` has a negative eigenvalue somewhere, a ripple there lowers the
energy, and faster ripples are no worse.  The energy then has no minimum: a finite basis
hides that, and its energies keep falling as functions are added.  This is the
Legendre--Hadamard condition of the calculus of variations.  The familiar
:math:`1+v_\tau>0` is only the part of it for ripples that leave :math:`t` unchanged.  For
two electrons and a gradient functional it reduces to hypotheses (33) and (34) of the
existence proof by Anantharaman and Cancès, arXiv:0809.5139.

:func:`stability_margin` returns the lowest eigenvalue of :math:`K` at each point.  The
vectors :math:`2\psi_i` and :math:`\mathbf q\cdot\nabla\psi_i` over the orbitals of one spin
enter only through their scalar products,

.. math::

    G_\sigma=\begin{pmatrix}4n_\sigma&\mathbf q\cdot\nabla n_\sigma\\
        \mathbf q\cdot\nabla n_\sigma&2\tau_{\sigma,qq}\end{pmatrix}
        =L_\sigma L_\sigma^{\sf T},

so :math:`K` is the 4 × 4 matrix
:math:`{\rm diag}(1+v_\tau^\sigma)+L^{\sf T}HL`, together with :math:`1+v_\tau^\sigma` for
the directions orthogonal to both vectors.  A meta-GGA knows only the trace of the kinetic
tensor :math:`\tau_{\sigma,ab}=\frac12\sum_i\partial_a\psi_i\partial_b\psi_i`; here
:math:`\tau_\sigma-\tau_\sigma^W` is divided equally among the three directions, and
:math:`\mathbf q` is taken along and across the total gradient.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from .averaged_density_matrix import UNIFORM_RATIO
from .bounded_mgga import AVERAGE_SLOPE
from .constants import PI

#: A spin density below this has no orbitals that could ripple.
VACUUM = 1.0e-12
#: Reduced gradient given to points without one, where :math:`|\nabla n|` has no derivative.
SMALLEST_S = 1.0e-4


def uniform_tau(rho: torch.Tensor) -> torch.Tensor:
    """Kinetic energy density of a uniform gas of one spin."""

    return 0.3 * (6.0 * PI**2) ** (2.0 / 3.0) * rho.pow(5.0 / 3.0)


@contextmanager
def frozen(model: nn.Module) -> Iterator[None]:
    """No derivatives with respect to the parameters inside: half the cost."""

    trained = [p for p in model.parameters() if p.requires_grad]
    try:
        for parameter in trained:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter in trained:
            parameter.requires_grad_(True)


def shifted(
    inputs: Mapping[str, torch.Tensor], direction: torch.Tensor, change: torch.Tensor
) -> dict[str, torch.Tensor]:
    r"""The densities with :math:`\nabla n_\sigma+t_{\sigma1}\mathbf q` and :math:`\tau_\sigma+t_{\sigma2}`.

    ``change`` is ``[N, 4]``, ordered as gradient and :math:`\tau` of spin up, then down.
    """

    return {
        **inputs,
        "grad_rho_up": inputs["grad_rho_up"] + change[:, 0:1] * direction,
        "tau_up": inputs["tau_up"] + change[:, 1],
        "grad_rho_down": inputs["grad_rho_down"] + change[:, 2:3] * direction,
        "tau_down": inputs["tau_down"] + change[:, 3],
    }


def ripple_directions(inputs: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Unit vectors :math:`\mathbf q` along and across the total gradient, ``[N, 3]`` each."""

    gradient = inputs["grad_rho_up"] + inputs["grad_rho_down"]
    size = gradient.norm(dim=1, keepdim=True)
    x, z = torch.zeros_like(gradient), torch.zeros_like(gradient)
    x[:, 0], z[:, 2] = 1.0, 1.0
    along = torch.where(size > 0.0, gradient / size.clamp_min(1.0e-300), x)
    across = torch.linalg.cross(along, torch.where(along[:, 2:3].abs() < 0.9, z, x))
    return along, across / across.norm(dim=1, keepdim=True)


def ripple_matrix(
    model: nn.Module, inputs: Mapping[str, torch.Tensor], direction: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r""":math:`K` and :math:`L` (module docstring) of each point for ripples along ``direction``.

    Both ``[N, 4, 4]``.  An eigenvector :math:`z` of :math:`K` stands for the change
    :math:`t=Lz` of the gradients and kinetic energy densities.
    """

    change = torch.zeros(inputs["rho_up"].shape[0], 4, dtype=torch.float64, requires_grad=True)
    with torch.enable_grad():
        energy = model(**shifted(inputs, direction, change)).xc_energy_density.sum()
        (slope,) = torch.autograd.grad(energy, change, create_graph=True)
        curvature = torch.stack([
            torch.autograd.grad(slope[:, k].sum(), change, retain_graph=k < 3)[0] for k in range(4)
        ], dim=1)
    occupied = torch.stack([inputs["rho_up"], inputs["rho_down"]], dim=1)[:, [0, 0, 1, 1]] > VACUUM
    slope = slope.detach().masked_fill(~occupied, 0.0)
    curvature = curvature.detach().masked_fill(~(occupied[:, :, None] & occupied[:, None, :]), 0.0)
    factor = torch.zeros_like(curvature)
    for k, spin in enumerate(("up", "down")):
        rho = inputs[f"rho_{spin}"].clamp_min(VACUUM)
        gradient = inputs[f"grad_rho_{spin}"]
        pauli = (inputs[f"tau_{spin}"] - gradient.pow(2).sum(dim=1) / (8.0 * rho)).clamp_min(0.0)
        factor[:, 2 * k, 2 * k] = 2.0 * rho.sqrt()
        factor[:, 2 * k + 1, 2 * k] = (gradient * direction).sum(dim=1) / (2.0 * rho.sqrt())
        factor[:, 2 * k + 1, 2 * k + 1] = (2.0 * pauli / 3.0).sqrt()
    kinetic = 1.0 + slope[:, [1, 1, 3, 3]]
    return torch.diag_embed(kinetic) + factor.transpose(1, 2) @ curvature @ factor, factor


@dataclass(frozen=True)
class Ripples:
    r"""Ten ripples per point: four along the gradient, four across, and one per spin that
    leaves the gradients and :math:`\tau` unchanged to first order."""

    #: ``[N, 10]`` second variation per :math:`|c|^2`, the eigenvalues of :math:`K`.
    values: torch.Tensor
    #: ``[N, 10, 3]`` unit vectors :math:`\mathbf q`.
    directions: torch.Tensor
    #: ``[N, 10, 2]`` share of each spin in :math:`|c|^2`.
    shares: torch.Tensor
    #: ``[N, 10, 4]`` the change :math:`t=Lz` of gradient and :math:`\tau`, spin up then down.
    changes: torch.Tensor


def ripples(model: nn.Module, inputs: Mapping[str, torch.Tensor], chunk: int = 8192) -> Ripples:
    """The eigenvalues and eigenvectors of :math:`K` at each point (module docstring)."""

    found = []
    with frozen(model):
        for start in range(0, inputs["rho_up"].shape[0], chunk):
            part = {key: value[start : start + chunk].double() for key, value in inputs.items()}
            along, across = ripple_directions(part)
            part = _with_gradient(part, along)
            values, directions, shares, changes = [], [], [], []
            for direction in (along, across):
                matrix, factor = ripple_matrix(model, part, direction)
                value, vector = torch.linalg.eigh(matrix)
                values.append(value)
                directions.append(direction[:, None, :].expand(-1, 4, -1))
                square = vector.pow(2)
                shares.append(torch.stack([square[:, :2].sum(dim=1), square[:, 2:].sum(dim=1)], dim=2))
                changes.append((factor @ vector).transpose(1, 2))
            count = len(along)
            values.append(_kinetic_part(model, part))
            directions.append(directions[0][:, :2])
            shares.append(torch.eye(2, dtype=torch.float64).expand(count, 2, 2))
            changes.append(torch.zeros(count, 2, 4, dtype=torch.float64))
            found.append([torch.cat(q, dim=1) for q in (values, directions, shares, changes)])
    return Ripples(*(torch.cat(q) for q in zip(*found)))


def stability_margin(model: nn.Module, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    r"""Lowest eigenvalue of :math:`K` at each point; negative where ripples lower the energy.

    It is 1 without exchange and correlation.  For r2SCAN in def2-TZVPD it is above 0.4
    wherever the density of Li, O, K, Li2, LiH, Li\ :sup:`-` and H2O exceeds 1e-5.  It is
    negative only in far tails, for 0.008 electrons of a potassium atom.
    """

    return ripples(model, inputs).values.amin(dim=1)


def closed_shell_probes(count: int = 6000, seed: int = 0) -> dict[str, torch.Tensor]:
    r"""Closed-shell densities that cover the range of molecules.

    A Sobol sequence, uniform in :math:`\ln r_s` from 0.5 to 30 and in :math:`s/(1+s)`
    from 0.02 to 0.8.  :math:`\alpha/(1+\alpha)` runs from 0.001 to 0.9, quadratically
    denser towards zero, the value in the bond of a single electron pair.  At smaller
    :math:`r_s` exchange and correlation are too weak to matter: at fixed
    :math:`(s,\alpha)` their part of :math:`K` grows about in proportion to :math:`r_s`.
    A regular mesh of 3,840 points missed narrow valleys of a fitted functional.
    """

    u = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(count).double()
    mapped_s, mapped_alpha = 0.02 + 0.78 * u[:, 1], 0.001 + 0.899 * u[:, 2].pow(2)
    return _spin_densities(0.5 * 60.0 ** u[:, 0], torch.zeros_like(u[:, 0]),
                           (mapped_s, mapped_s), (mapped_alpha, mapped_alpha))


def polarized_probes(count: int = 3000, seed: int = 0) -> dict[str, torch.Tensor]:
    r"""Spin-polarized densities, like :func:`closed_shell_probes`.

    :math:`s` and :math:`\alpha` are drawn for each spin, and :math:`\zeta` uniformly from 0
    to 1.  The two gradients are parallel.
    """

    u = torch.quasirandom.SobolEngine(6, scramble=True, seed=seed).draw(count).double()
    return _spin_densities(0.5 * 60.0 ** u[:, 0], u[:, 1],
                           (0.02 + 0.78 * u[:, 2], 0.02 + 0.78 * u[:, 3]),
                           (0.001 + 0.899 * u[:, 4].pow(2), 0.001 + 0.899 * u[:, 5].pow(2)))


def _spin_densities(rs, zeta, mapped_s, mapped_alpha) -> dict[str, torch.Tensor]:
    density = 3.0 / (4.0 * PI * rs.pow(3))
    inputs = {"quadrature_weights": torch.ones_like(density)}
    for spin, sign, s, alpha in zip(("up", "down"), (1.0, -1.0), mapped_s, mapped_alpha):
        rho = (0.5 * density * (1.0 + sign * zeta)).clamp_min(1.0e-9)
        slope = 2.0 * (6.0 * PI**2 * rho).pow(1.0 / 3.0) * rho * s / (1.0 - s)
        gradient = torch.zeros(len(rho), 3, dtype=torch.float64)
        gradient[:, 0] = slope
        inputs[f"rho_{spin}"], inputs[f"grad_rho_{spin}"] = rho, gradient
        inputs[f"tau_{spin}"] = alpha / (1.0 - alpha) * uniform_tau(rho) + slope.pow(2) / (8.0 * rho)
    return inputs


def with_average(inputs: Mapping[str, torch.Tensor], seed: int = 0) -> dict[str, torch.Tensor]:
    r"""The densities with an averaged density matrix drawn at random for each point and spin.

    The input :math:`q_\sigma` of the networks is uniform between -0.95 and 0.95; closed shells
    get the same for both spins.  The average of a ripple over a fixed length vanishes as it
    gets faster, so :math:`\gamma^{\rm av}_\sigma` does not change with it and :math:`K` has no
    derivatives by it.  A functional that reads it must be stable at every value.
    """

    u = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed + 7919).draw(len(inputs["rho_up"]))
    q = 0.95 * (2.0 * u.double() - 1.0)
    if torch.equal(inputs["rho_up"], inputs["rho_down"]):
        q[:, 1] = q[:, 0]
    ratio = UNIFORM_RATIO + torch.atanh(q) / AVERAGE_SLOPE
    return {**inputs, "gamma_up": ratio[:, 0] * inputs["rho_up"],
            "gamma_down": ratio[:, 1] * inputs["rho_down"]}


def _with_gradient(
    inputs: Mapping[str, torch.Tensor], along: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The densities with at least the gradient of ``SMALLEST_S``, per spin and in total."""

    names = ("up", "down")
    floor = [SMALLEST_S * 2.0 * (6.0 * PI**2 * inputs[f"rho_{spin}"].clamp_min(0.0)).pow(1.0 / 3.0)
             * inputs[f"rho_{spin}"].clamp_min(0.0) for spin in names]
    flat = (inputs["grad_rho_up"] + inputs["grad_rho_down"]).norm(dim=1) < floor[0] + floor[1]
    changed = dict(inputs)
    for spin, least in zip(names, floor):
        gradient = inputs[f"grad_rho_{spin}"]
        missing = flat | (gradient.norm(dim=1) < least)
        changed[f"grad_rho_{spin}"] = gradient + (missing * least)[:, None] * along
    return changed


def _kinetic_part(model: nn.Module, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    r"""``[N, 2]`` :math:`1+v_\tau^\sigma`, 1 for an empty spin channel."""

    tau = [inputs[key].detach().clone().requires_grad_() for key in ("tau_up", "tau_down")]
    with torch.enable_grad():
        energy = model(**{**inputs, "tau_up": tau[0], "tau_down": tau[1]}).xc_energy_density.sum()
    occupied = torch.stack([inputs["rho_up"], inputs["rho_down"]], dim=1) > VACUUM
    return 1.0 + torch.stack(torch.autograd.grad(energy, tau), dim=1).masked_fill(~occupied, 0.0)
