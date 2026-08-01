r"""Exact conditions that require **no external data**.

Every case here is generated in-process from an analytic density with a target
derived from theory.  This matters for the stated goal of training on the same
dataset as Skala and nothing more: the chemistry labels come from MSR-ACC/TAE25,
and every additional condition below is free.

Fractional charge
-----------------
Perdew, Parr, Levy and Balduz showed that the exact total energy is *piecewise
linear* in the electron number.  For the ensemble between :math:`N=0` and
:math:`N=1`, with :math:`\Gamma=(1-f)|0\rangle\langle0|+f|1\rangle\langle1|`, the
density is :math:`n=f\,n_{1s}` and :math:`E(f)=fE(1)`.  Writing out the pieces,

.. math::

    E(f)=T_s[fn]+\int v\,fn+U[fn]+E_{\rm xc}[fn],

and using :math:`T_s[fn]=fT_s[n]` for a single orbital of occupation :math:`f`
together with :math:`U[fn]=f^2U[n]`, linearity forces

.. math::

    E_{\rm xc}[f\,n_{1s}]
    = fE_{\rm xc}[n_{1s}] + f(1-f)U[n_{1s}]
    = -f^2\,U[n_{1s}]
    = -U[f\,n_{1s}] ,

where the last two steps use the one-electron result
:math:`E_{\rm xc}[n_{1s}]=-U[n_{1s}]`.  So the condition is simply **complete
self-interaction cancellation at every fractional occupation**, and for a
hydrogenic density it reads

.. math::  E_{\rm xc}[f\,n_{1s}^{Z}] = -\tfrac{5}{16}Zf^2 .

The curvature of :math:`E(N)` -- the delocalization error that ruins barrier
heights, charge-transfer energies and band gaps -- is exactly the failure of
this relation.

Fractional spin
---------------
Partitioning a one-electron density as :math:`((1-\xi)n,\xi n)` leaves the exact
functional unchanged; the violation is static-correlation error.

Koopmans
--------
The exact functional satisfies :math:`\varepsilon_{\rm HOMO}=-\mathrm{IP}`.
Both sides can be computed from the model itself -- the eigenvalue from one
self-consistent calculation and the ionization potential from two -- so this is
a *self-consistency* condition and needs no reference data either.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .constants import PI
from .stages import AnalyticConditionCase, hydrogenic_one_electron_density


def hydrogenic_hartree_energy(atomic_number: float) -> float:
    r"""``U[n_1s^Z] = 5Z/16``, the classical self-repulsion of a 1s density."""

    return 5.0 * float(atomic_number) / 16.0


def fractional_charge_cases(
    atomic_numbers: tuple[float, ...] = (1.0, 2.0),
    occupations: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[AnalyticConditionCase, ...]:
    r"""Cases enforcing ``E_xc[f n_1s] = -f^2 U[n_1s]``.

    The density, its gradient and its kinetic energy density are all scaled
    consistently.  For a single orbital of occupation :math:`f`,
    :math:`n=f|\varphi|^2` and
    :math:`\tau=\tfrac12 f|\nabla\varphi|^2 = |\nabla n|^2/(8n)`, so
    :math:`\tau` scales linearly with :math:`f` exactly as :math:`n` does and
    the iso-orbital indicator stays :math:`\alpha=0`.
    """

    cases: list[AnalyticConditionCase] = []
    for atomic_number in atomic_numbers:
        base = hydrogenic_one_electron_density(
            atomic_number, n_radial=n_radial, dtype=dtype, device=device
        )
        hartree = hydrogenic_hartree_energy(atomic_number)
        for occupation in occupations:
            if not 0.0 < occupation <= 1.0:
                raise ValueError("occupations must lie in (0, 1]")
            inputs = dict(base)
            inputs["rho_up"] = occupation * base["rho_up"]
            inputs["grad_rho_up"] = occupation * base["grad_rho_up"]
            inputs["tau_up"] = occupation * base["tau_up"]
            cases.append(
                AnalyticConditionCase(
                    kind="fractional_charge",
                    inputs=inputs,
                    target_xc_energy=torch.tensor(
                        -(occupation**2) * hartree, dtype=dtype, device=device
                    ),
                    role="fit",
                    metadata={
                        "atomic_number": atomic_number,
                        "occupation": occupation,
                        "exact": "-f^2 U[n_1s] = -5 Z f^2/16",
                    },
                )
            )
    return tuple(cases)


def fractional_charge_curvature(
    energies: torch.Tensor,
    occupations: torch.Tensor,
) -> torch.Tensor:
    r"""Second difference of ``E(N)``, which the exact functional makes zero.

    Given total energies on an equally spaced occupation grid, returns
    ``E(f-h) - 2E(f) + E(f+h)``.  Piecewise linearity of the exact ``E(N)``
    makes every entry vanish; a convex curve is delocalization error and a
    concave one is localization error.
    """

    if energies.ndim != 1 or energies.shape != occupations.shape:
        raise ValueError("energies and occupations must be matching 1-D tensors")
    if energies.shape[0] < 3:
        raise ValueError("need at least three occupations to form a curvature")
    spacing = occupations[1:] - occupations[:-1]
    if not torch.allclose(spacing, spacing[0], atol=1.0e-10):
        raise ValueError("occupations must be equally spaced")
    return energies[:-2] - 2.0 * energies[1:-1] + energies[2:]


@dataclass(frozen=True)
class KoopmansResidual:
    """Outputs of the ``eps_HOMO = -IP`` self-consistency check."""

    homo_eigenvalue: float
    ionization_potential: float
    residual: float


def koopmans_residual(
    make_scf: Any,
    charge: int = 0,
    spin: int = 0,
) -> KoopmansResidual:
    r"""Compare ``eps_HOMO`` with ``-[E(N-1) - E(N)]`` from the model itself.

    ``make_scf`` is a callable ``(charge, spin) -> converged mean-field object``.
    The exact functional satisfies :math:`\varepsilon_{\rm HOMO}=-\mathrm{IP}`
    exactly; semilocal functionals violate it by several electron volts because
    their potential decays exponentially rather than as :math:`-1/r`.

    Both quantities come from the model, so this is a self-consistency
    condition, not a data-fitting one -- no experimental or reference
    ionization potentials are required.
    """

    neutral = make_scf(charge, spin)
    cation = make_scf(charge + 1, (spin + 1) % 2 if spin == 0 else spin - 1)
    occupied = []
    mo_energy = neutral.mo_energy
    mo_occ = neutral.mo_occ
    if isinstance(mo_energy, (list, tuple)) or getattr(mo_energy, "ndim", 1) == 2:
        for energies, occupations in zip(mo_energy, mo_occ):
            occupied.extend(
                float(e) for e, o in zip(energies, occupations) if o > 0.0
            )
    else:
        occupied.extend(float(e) for e, o in zip(mo_energy, mo_occ) if o > 0.0)
    if not occupied:
        raise ValueError("the neutral calculation has no occupied orbitals")
    homo = max(occupied)
    ionization = float(cation.e_tot) - float(neutral.e_tot)
    return KoopmansResidual(
        homo_eigenvalue=homo,
        ionization_potential=ionization,
        residual=homo + ionization,
    )


def fractional_charge_loss(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
    extra_inputs: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Least-squares loss on the fractional-charge cases."""

    extra_inputs = extra_inputs or {}
    losses = []
    for case in cases:
        if case.kind != "fractional_charge":
            continue
        energy = model(**case.inputs, **extra_inputs).total_xc_energy
        losses.append((energy - case.target_xc_energy).pow(2))
    if not losses:
        raise ValueError("no fractional-charge cases were supplied")
    return torch.stack(losses).mean()
