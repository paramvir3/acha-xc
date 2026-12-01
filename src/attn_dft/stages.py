r"""Staged objectives for constraint, frozen-density, and SCF supervision.

Stage 1 rewrite
---------------
The previous analytic stage built two cases on **eight collinear points**
spanning 2.4 bohr:

* a "one electron" case whose target was evaluated with the same grid Coulomb
  operator the model uses, so the loss was identically zero and produced no
  gradient at all;
* a "uniform gas" case that was in fact a two-electron 1-D chain fitted to a
  thermodynamic-limit LSDA number;
* both passing ``grad_rho = 0`` while ``rho`` varied over the grid, which is not
  a density.

This module replaces them with genuine three-dimensional cases carrying
analytically known targets, and separates conditions that must be **fitted**
from conditions that the v4 architecture satisfies **exactly** and should
therefore only be **verified**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
from typing import Any

import torch

from .constants import PI
from .energy import spin_lda_xc_energy_density

#: Octahedral angular quadrature: exact for spherical harmonics through l = 3.
_OCTAHEDRON = (
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
)


@dataclass(frozen=True)
class AnalyticConditionCase:
    """An analytic density case with a known exact XC energy.

    ``role`` is ``"fit"`` for conditions the architecture does not satisfy by
    construction, and ``"verify"`` for conditions it does.  Training on a
    condition that is exact by construction wastes capacity and can only inject
    noise, so those are asserted rather than optimized.
    """

    kind: str
    inputs: dict[str, torch.Tensor]
    target_xc_energy: torch.Tensor
    role: str = "fit"
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelfConsistentTargets:
    """Optional reference observables for final self-consistent fitting.

    The public TAE25 labels provide only ``energy``.  Density and force fields
    are optional because they cannot be inferred from an energy-only dataset.
    """

    energy: torch.Tensor
    density: torch.Tensor | None = None
    forces: torch.Tensor | None = None


def _radial_quadrature(
    n_radial: int,
    scale: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Gauss-Legendre radial grid under ``r = a t/(1-t)``, ``t \in (0,1)``.

    The Jacobian is ``dr = a/(1-t)^2 dt``, so the spherical volume weight of
    shell ``i`` is ``4 pi r_i^2 a/(1-t_i)^2 g_i``.  For exponential densities
    this converges geometrically in ``n_radial``.
    """

    # Gauss-Legendre nodes on (0, 1) via the Golub-Welsch tridiagonal problem.
    index = torch.arange(1, n_radial, dtype=torch.float64)
    off = index / torch.sqrt(4.0 * index.pow(2) - 1.0)
    companion = torch.diag(off, 1) + torch.diag(off, -1)
    nodes, vectors = torch.linalg.eigh(companion)
    weights = 2.0 * vectors[0, :].pow(2)
    t = (0.5 * (nodes + 1.0)).to(dtype=dtype, device=device)
    gl = (0.5 * weights).to(dtype=dtype, device=device)
    radius = scale * t / (1.0 - t)
    jacobian = scale / (1.0 - t).pow(2)
    return radius, 4.0 * PI * radius.pow(2) * jacobian * gl


def _spherical_grid(
    radius: torch.Tensor,
    shell_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine a radial grid with the octahedral angular rule."""

    directions = torch.tensor(_OCTAHEDRON, dtype=radius.dtype, device=radius.device)
    positions = (radius.view(-1, 1, 1) * directions.view(1, -1, 3)).reshape(-1, 3)
    weights = (shell_weight.view(-1, 1) / len(_OCTAHEDRON)).expand(-1, len(_OCTAHEDRON))
    return positions, weights.reshape(-1)


def hydrogenic_one_electron_density(
    atomic_number: float,
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    r"""Exact hydrogenic 1s one-electron density on a spherical quadrature.

    .. math::

        n(r) = \frac{Z^3}{\pi}e^{-2Zr},\qquad
        |\nabla n| = 2Z n,\qquad
        \tau = \tau_W = \frac{|\nabla n|^2}{8n},

    so the iso-orbital indicator is ``alpha = 0`` exactly -- the correct
    signature of a single-orbital region.  Unlike the previous stage-1 case the
    gradient and kinetic energy density are *consistent* with the density.
    """

    device = torch.device(device)
    z = float(atomic_number)
    if z <= 0.0:
        raise ValueError("atomic_number must be positive")
    radius, shell_weight = _radial_quadrature(n_radial, 1.0 / z, dtype, device)
    positions, weights = _spherical_grid(radius, shell_weight)
    r = torch.linalg.norm(positions, dim=-1)
    rho = (z**3 / PI) * torch.exp(-2.0 * z * r)
    unit = positions / torch.clamp(r.unsqueeze(-1), min=1.0e-30)
    grad = -2.0 * z * rho.unsqueeze(-1) * unit
    # tau = tau_W = |grad n|^2/(8n) exactly for a single orbital.  Evaluate
    # it in closed form rather than as a ratio: with |grad n| = 2Zn the
    # ratio is 4Z^2 n^2/(8n) = Z^2 n/2, which needs no division and is
    # therefore exactly zero wherever the tail underflows to zero.  The
    # previous guard clamped at 1e-300, which is itself zero in float32,
    # so the ratio became 0/0 = NaN on the outermost points of the grid.
    tau = 0.5 * z**2 * rho
    zero = torch.zeros_like(grad)
    return {
        "rho_up": rho,
        "rho_down": torch.zeros_like(rho),
        "grad_rho_up": grad,
        "grad_rho_down": zero,
        "tau_up": tau,
        "tau_down": torch.zeros_like(tau),
        "grid_positions": positions,
        "quadrature_weights": weights,
    }


#: Two-electron singlets fitted jointly with fractional spin: (name, zeta, E_c).
#: The density is the doubly occupied hydrogenic 1s orbital of exponent zeta
#: (the variationally optimal single exponent: 27/16 for He, 11/16 for H-), and
#: E_c the exact correlation energy of the real system (He -0.0420, H- -0.0398
#: Eh).  Correlation is insensitive to these small density differences.
TWO_ELECTRON_SINGLETS: tuple[tuple[str, float, float], ...] = (
    ("He", 27.0 / 16.0, -0.0420),
    ("H-", 11.0 / 16.0, -0.0398),
)


def two_electron_singlet_density(
    zeta: float,
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    r"""One electron of each spin in the hydrogenic 1s orbital of exponent ``zeta``.

    ``alpha_sigma = 0`` and ``zeta_spin = 0``.  The exchange energy is exact in
    closed form, ``E_x = -E_H/2 = -5 zeta/8``.
    """

    one = hydrogenic_one_electron_density(zeta, n_radial=n_radial, dtype=dtype, device=device)
    return dict(
        one,
        rho_down=one["rho_up"].clone(),
        grad_rho_down=one["grad_rho_up"].clone(),
        tau_down=one["tau_up"].clone(),
    )


#: Two-electron singlets at their Hartree-Fock densities: (name, geometry in
#: bohr, charge, E_c).  E_c is the conventional correlation energy, exact
#: nonrelativistic minus Hartree-Fock limit: He -2.903724 - (-2.861680),
#: H- -0.527751 - (-0.487930), H2 at R = 1.4011 -1.174475 - (-1.133630).
HF_SINGLETS: tuple[tuple[str, str, int, float], ...] = (
    ("He", "He 0 0 0", 0, -0.042044),
    ("H-", "H 0 0 0", -1, -0.039821),
    ("H2", "H 0 0 0; H 0 0 1.4011", 0, -0.040845),
)


@functools.lru_cache(maxsize=4)
def _hf_singlet_arrays(basis: str, grid_level: int) -> tuple:
    """RHF densities on PySCF grids, as numpy arrays (cached: a few seconds)."""

    import numpy as np
    from pyscf import dft, gto, scf

    from .pyscf_interface import pyscf_mgga_grid_inputs

    results = []
    for name, atom, charge, correlation in HF_SINGLETS:
        mol = gto.M(atom=atom, basis=basis, charge=charge, spin=0, unit="Bohr", verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1.0e-10
        mf.kernel()
        dm = mf.make_rdm1()
        hartree = 0.5 * float(np.einsum("ij,ji->", dm, mf.get_j(dm)))
        grids = dft.gen_grid.Grids(mol)
        grids.level = grid_level
        grids.build()
        inputs = pyscf_mgga_grid_inputs(mol, grids, np.stack([0.5 * dm, 0.5 * dm]))
        fields = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
                  "quadrature_weights", "grid_positions")
        arrays = {key: inputs[key].numpy() for key in fields}
        arrays["atom_positions"] = mol.atom_coords()
        # one doubly occupied spatial orbital: E_x = -E_H/2 exactly
        results.append((name, arrays, -0.5 * hartree, correlation))
    return tuple(results)


def hf_singlet_cases(
    basis: str = "aug-cc-pvqz",
    grid_level: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple["AnalyticConditionCase", ...]:
    r"""He, H- and H2 at their Hartree-Fock densities; empty without PySCF.

    For any two-electron singlet in one spatial orbital the exact exchange is
    ``E_x = -E_H/2``, so the target ``E_xc = -E_H/2 + E_c`` is exact up to the
    small difference between the HF and exact densities.  Unlike the
    hydrogenic singlets these densities are not hydrogenic, so they constrain
    the learned single-orbital exchange ``F(s)`` as well as the correlation,
    and H2 adds the bonded case.
    """

    try:
        arrays = _hf_singlet_arrays(basis, grid_level)
    except ImportError:
        return ()
    device = torch.device(device)
    cases = []
    for name, data, exchange, correlation in arrays:
        inputs = {key: torch.as_tensor(value, dtype=dtype, device=device)
                  for key, value in data.items()}
        cases.append(
            AnalyticConditionCase(
                kind="two_electron_hf",
                inputs=inputs,
                target_xc_energy=torch.tensor(exchange + correlation, dtype=dtype, device=device),
                role="fit",
                metadata={"system": f"{name} (HF)", "exchange": exchange,
                          "correlation": correlation, "basis": basis,
                          "exact": "E_x = -E_H/2 at the HF density; conventional E_c"},
            )
        )
    return tuple(cases)


def uniform_gas_cell(
    rho_up: float,
    rho_down: float,
    n_side: int = 5,
    box: float = 4.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """A genuinely uniform three-dimensional cell: ``s = 0`` and ``alpha = 1``."""

    device = torch.device(device)
    axis = torch.arange(n_side, dtype=dtype, device=device) * (box / n_side)
    positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    n_grid = positions.shape[0]
    weights = torch.full((n_grid,), (box / n_side) ** 3, dtype=dtype, device=device)
    up = torch.full((n_grid,), float(rho_up), dtype=dtype, device=device)
    down = torch.full((n_grid,), float(rho_down), dtype=dtype, device=device)
    prefactor = 0.3 * (6.0 * PI**2) ** (2.0 / 3.0)
    return {
        "rho_up": up,
        "rho_down": down,
        "grad_rho_up": torch.zeros(n_grid, 3, dtype=dtype, device=device),
        "grad_rho_down": torch.zeros(n_grid, 3, dtype=dtype, device=device),
        "tau_up": prefactor * up.pow(5.0 / 3.0),
        "tau_down": prefactor * down.pow(5.0 / 3.0),
        "grid_positions": positions,
        "quadrature_weights": weights,
    }


def make_analytic_condition_cases(
    atomic_numbers: tuple[float, ...] = (1.0, 2.0, 4.0),
    fractional_spins: tuple[float, ...] = (0.25, 0.5),
    two_electron: tuple[tuple[str, float, float], ...] = TWO_ELECTRON_SINGLETS,
    hf_singlets: bool = True,
    uniform_cells: tuple[tuple[float, float], ...] = ((0.0625, 0.0625), (0.05, 0.01)),
    n_radial: int = 48,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[AnalyticConditionCase, ...]:
    r"""Build analytic cases with exactly known XC energies.

    ``one_electron``
        Hydrogenic 1s densities.  A one-electron system has no correlation and
        its exchange cancels its self-repulsion exactly, so

        .. math:: E_{\rm xc}[n_{1s}^{Z}] = -E_{\rm H}[n_{1s}^{Z}] = -\tfrac{5}{16}Z .

        Sweeping ``Z`` simultaneously enforces the self-interaction condition
        and uniform coordinate scaling, because
        :math:`n^{Z}(\mathbf r)=Z^3n^{1}(Z\mathbf r)` and the target is linear
        in ``Z``.  Role: **fit** -- a hole that is local in ``u`` cannot satisfy
        this by construction.

    ``fractional_spin``
        The same one-electron density split as ``((1-x)n, x n)``.  The exact
        functional is independent of ``x``: this is the fractional-spin
        constancy condition whose violation *is* static-correlation error.
        Role: **fit**, against the target ``-5/16``.  (``x = 0`` is the
        one-electron case and is parameter independent, so it is not repeated.)

    ``two_electron``
        Doubly occupied hydrogenic 1s orbitals (He, H-), target
        ``-5 zeta/8 + E_c``.  Role: **fit**, jointly with fractional spin.
        Fractional-spin H and a two-electron hydrogenic singlet have identical
        semilocal variables point by point (``n_FS(r) = 2 n_1s(r + ln2/2)``,
        both with ``alpha = 0`` and ``zeta = 0``), yet fractional spin needs
        ``E_c = -65 mEh`` there and the singlets about ``-40 mEh``.  Fitted
        alone, fractional spin deepens correlation in every 1s^2 core; fitted
        jointly, the optimizer has to trade the two.

    ``two_electron_hf``
        He, H- and H2 at their Hartree-Fock densities (``hf_singlets``; needs
        PySCF, skipped without it).  See :func:`hf_singlet_cases`.

    ``uniform_gas``
        Genuinely uniform 3-D cells with ``s = 0``, ``alpha = 1``.  Role:
        **verify** -- v4 satisfies the LSDA limit by construction, so fitting it
        would only inject noise.
    """

    cases: list[AnalyticConditionCase] = []
    for z in atomic_numbers:
        inputs = hydrogenic_one_electron_density(z, n_radial=n_radial, dtype=dtype, device=device)
        cases.append(
            AnalyticConditionCase(
                kind="one_electron",
                inputs=inputs,
                target_xc_energy=torch.tensor(-5.0 * z / 16.0, dtype=dtype, device=device),
                # Verified, not fitted.  Since the same-spin prior is calibrated
                # to ONE_ELECTRON_ENHANCEMENT and everything the network drives
                # -- the hole scale as well as the shape deviation -- is gated
                # by (1 - theta_1), this energy no longer depends on the
                # parameters at all: randomizing them moves it by less than
                # 1e-6 mEh.  Its gradient is therefore zero by construction, and
                # optimizing an identity can only inject noise.
                role="verify",
                metadata={"atomic_number": z, "exact": "-5Z/16 = -E_H[n_1s]"},
            )
        )
    base = hydrogenic_one_electron_density(1.0, n_radial=n_radial, dtype=dtype, device=device)
    for fraction in fractional_spins:
        inputs = dict(base)
        total = base["rho_up"]
        inputs["rho_up"] = (1.0 - fraction) * total
        inputs["rho_down"] = fraction * total
        inputs["grad_rho_up"] = (1.0 - fraction) * base["grad_rho_up"]
        inputs["grad_rho_down"] = fraction * base["grad_rho_up"]
        inputs["tau_up"] = (1.0 - fraction) * base["tau_up"]
        inputs["tau_down"] = fraction * base["tau_up"]
        cases.append(
            AnalyticConditionCase(
                kind="fractional_spin",
                inputs=inputs,
                target_xc_energy=torch.tensor(-5.0 / 16.0, dtype=dtype, device=device),
                role="fit",
                metadata={"fraction": fraction, "exact": "independent of the spin fraction"},
            )
        )
    for name, zeta, correlation in two_electron:
        cases.append(
            AnalyticConditionCase(
                kind="two_electron",
                inputs=two_electron_singlet_density(
                    zeta, n_radial=n_radial, dtype=dtype, device=device
                ),
                target_xc_energy=torch.tensor(
                    -5.0 * zeta / 8.0 + correlation, dtype=dtype, device=device
                ),
                role="fit",
                metadata={"system": name, "zeta": zeta, "correlation": correlation,
                          "exact": "E_x = -5 zeta/8, E_c of the real system"},
            )
        )
    if hf_singlets:
        cases.extend(hf_singlet_cases(dtype=dtype, device=device))
    for up, down in uniform_cells:
        inputs = uniform_gas_cell(up, down, dtype=dtype, device=device)
        target = torch.sum(
            spin_lda_xc_energy_density(inputs["rho_up"], inputs["rho_down"])
            * inputs["quadrature_weights"]
        )
        cases.append(
            AnalyticConditionCase(
                kind="uniform_gas",
                inputs=inputs,
                target_xc_energy=target.detach(),
                role="verify",
                metadata={"rho_up": up, "rho_down": down, "exact": "LSDA (Slater + PW92)"},
            )
        )
    return tuple(cases)


def _spin_swapped(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    swapped = dict(inputs)
    swapped["rho_up"], swapped["rho_down"] = inputs["rho_down"], inputs["rho_up"]
    swapped["grad_rho_up"], swapped["grad_rho_down"] = (
        inputs["grad_rho_down"],
        inputs["grad_rho_up"],
    )
    swapped["tau_up"], swapped["tau_down"] = inputs["tau_down"], inputs["tau_up"]
    return swapped


def exact_condition_loss(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
    spin_swap_weight: float = 1.0,
    feasibility_weight: float = 0.1,
    include_verify_cases: bool = False,
    monotonicity_weight: float = 1.0,
    exchange_weight: float = 1.0,
) -> torch.Tensor:
    r"""Fit the conditions the architecture does not satisfy by construction.

    ``verify``-role cases are excluded by default; use
    :func:`verify_exact_conditions` to assert them instead.

    ``feasibility_weight`` adds ``(1 - s)^2`` on the positivity line-search step
    ``s``.  The hard projection alone is not enough for reliable optimization:
    once the raw deviation saturates its ``tanh`` the step clips towards zero,
    the effective gradient nearly vanishes and the run can stall.  Measured over
    600 epochs on the analytic cases, a learning rate of ``1e-3`` left 78 % of
    grid points with ``s < 0.05`` and the one-electron error stuck at 283 mHa,
    while ``3e-4`` and ``3e-3`` both converged to ~5 mHa.  The penalty steers
    the optimizer away from that regime; it is a *soft* term and never relaxes
    the hard constraint.

    ``monotonicity_weight`` penalizes any increase of the functional's own
    coupling-constant curve ``W_lambda`` on the two-electron cases (see
    :mod:`attn_dft.adiabatic`).  It is zero for the untrained functional;
    random parameters of size 2 broke it in 2 of 36 curves.

    ``exchange_weight`` fits the model's own exchange to the exact
    ``-E_H/2`` of the Hartree-Fock singlets, for models that expose
    ``exchange_energy_density``.  Without it the total is fitted mostly through
    correlation and the single-orbital exchange barely moves.
    """

    losses: list[torch.Tensor] = []
    for case in cases:
        if case.role != "fit" and not include_verify_cases:
            continue
        output = model(**case.inputs)
        losses.append(case.weight * (output.total_xc_energy - case.target_xc_energy).pow(2))
        if spin_swap_weight > 0.0:
            swapped = model(**_spin_swapped(case.inputs)).total_xc_energy
            losses.append(spin_swap_weight * (output.total_xc_energy - swapped).pow(2))
        exchange = getattr(output, "exchange_energy_density", None)
        if exchange_weight > 0.0 and exchange is not None and "exchange" in case.metadata \
                and case.kind == "two_electron_hf":
            model_exchange = torch.sum(exchange * case.inputs["quadrature_weights"])
            losses.append(exchange_weight * (model_exchange - case.metadata["exchange"]).pow(2))
        if feasibility_weight > 0.0 and output.feasible_step is not None:
            losses.append(feasibility_weight * (1.0 - output.feasible_step).pow(2).mean())
        # on the small hydrogenic grids only: through second derivatives on the
        # 5-10k-point HF grids it made an epoch 25x slower
        if monotonicity_weight > 0.0 and case.kind == "two_electron":
            from .adiabatic import ac_monotonicity_penalty

            losses.append(monotonicity_weight * ac_monotonicity_penalty(model, case.inputs))
    if not losses:
        raise ValueError("no fittable analytic conditions were supplied")
    return torch.stack(losses).mean()


@torch.no_grad()
def verify_exact_conditions(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
) -> dict[str, float]:
    """Return the absolute residual of every analytic condition, in Hartree.

    Conditions the architecture enforces exactly should return values at the
    level of floating-point round-off; the rest are honest training diagnostics.
    """

    residuals: dict[str, float] = {}
    counters: dict[str, int] = {}
    for case in cases:
        energy = model(**case.inputs).total_xc_energy
        index = counters.get(case.kind, 0)
        counters[case.kind] = index + 1
        residuals[f"{case.kind}[{index}]"] = float((energy - case.target_xc_energy).abs())
        swapped = model(**_spin_swapped(case.inputs)).total_xc_energy
        residuals[f"{case.kind}[{index}].spin_swap"] = float((energy - swapped).abs())
    return residuals


@torch.no_grad()
def two_electron_correlation(
    model: torch.nn.Module,
    cases: tuple[AnalyticConditionCase, ...],
) -> dict[str, float]:
    """``E_c = E_xc - E_x^model`` for each ``two_electron`` case, in Hartree.

    Needs a model whose output carries ``exchange_energy_density`` (the
    adiabatic-connection functional).  Report it before and after Stage 1: a
    fractional-spin fit that deepens two-electron correlation shows up here.
    """

    report: dict[str, float] = {}
    for case in cases:
        if case.kind not in ("two_electron", "two_electron_hf"):
            continue
        output = model(**case.inputs)
        exchange = getattr(output, "exchange_energy_density", None)
        if exchange is None:
            continue
        weights = case.inputs["quadrature_weights"]
        report[case.metadata["system"]] = float(
            output.total_xc_energy - torch.sum(exchange * weights)
        )
    return report


@torch.no_grad()
def size_consistency_error(
    model: torch.nn.Module,
    fragment_a: dict[str, torch.Tensor],
    fragment_b: dict[str, torch.Tensor],
    separation: float = 1000.0,
) -> float:
    r"""Return ``E_xc(A + B) - E_xc(A) - E_xc(B)`` at large separation.

    Any functional benchmarked on atomization energies must return zero here.
    A grid-pair transport whose marginals use the *global* electron count does
    not: an electron on ``A`` is forced to pair with electrons on ``B``, and the
    error saturates at a finite value instead of decaying.
    """

    shifted = dict(fragment_b)
    offset = torch.zeros(3, dtype=fragment_b["grid_positions"].dtype)
    offset[0] = separation
    shifted["grid_positions"] = fragment_b["grid_positions"] + offset
    if "atom_positions" in fragment_b and fragment_b["atom_positions"] is not None:
        shifted["atom_positions"] = fragment_b["atom_positions"] + offset
    combined = {}
    for key in fragment_a:
        if key == "atom_positions" and fragment_a.get(key) is None:
            combined[key] = None
            continue
        combined[key] = torch.cat([fragment_a[key], shifted[key]], dim=0)
    total = model(**combined).total_xc_energy
    return float(total - model(**fragment_a).total_xc_energy - model(**shifted).total_xc_energy)


def train_exact_condition_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cases: tuple[AnalyticConditionCase, ...],
    grad_clip: float | None = 1.0,
) -> float:
    """Run one analytic exact-condition pretraining update."""

    model.train()
    loss = exact_condition_loss(model, cases)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu())


def self_consistent_supervision_loss(
    prediction: dict[str, torch.Tensor],
    target: SelfConsistentTargets,
    *,
    density_weight: float = 1.0,
    force_weight: float = 1.0,
) -> torch.Tensor:
    """Combine energy, density, and force losses from a differentiable SCF host.

    This objective intentionally does not invent density or force labels.  A
    caller may provide energy-only SKALA/TAE25 supervision now and add the
    optional observables when a differentiable KS host or reference data is
    available.
    """

    if "energy" not in prediction:
        raise ValueError("self-consistent prediction must contain an energy tensor")
    loss = (prediction["energy"] - target.energy).pow(2)
    if target.density is not None:
        if "density" not in prediction:
            raise ValueError("density target was supplied but prediction has no density")
        loss = loss + density_weight * torch.mean((prediction["density"] - target.density).pow(2))
    if target.forces is not None:
        if "forces" not in prediction:
            raise ValueError("force target was supplied but prediction has no forces")
        loss = loss + force_weight * torch.mean((prediction["forces"] - target.forces).pow(2))
    return loss


def self_consistent_target_from_record(record: dict[str, Any]) -> SelfConsistentTargets:
    """Read optional SCF observables from a local training record."""

    if "reference_energy" not in record:
        raise ValueError("self-consistent record requires reference_energy")
    return SelfConsistentTargets(
        energy=torch.as_tensor(record["reference_energy"]),
        density=None if record.get("reference_density") is None else torch.as_tensor(record["reference_density"]),
        forces=None if record.get("reference_forces") is None else torch.as_tensor(record["reference_forces"]),
    )
