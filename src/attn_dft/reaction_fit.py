r"""Stage 2: fit reaction energies with damped Gauss--Newton steps.

With the tables of :mod:`attn_dft.reaction_tables` the energy of reaction :math:`R` is

.. math::

    \Delta E_R(\theta)=\Delta E_R^{(0)}
        +\sum_a C_{Ra}\,g_\theta(x_a)+\sum_A\nu_{RA}\,\delta E_A(\theta),\qquad
    C_{Ra}=\sum_M\nu_{RM}W_{Ma},

where :math:`\Delta E^{(0)}` holds the r2SCAN and dispersion energies, :math:`M` runs
over closed-shell molecules and :math:`A` over open-shell atoms.  :math:`C` is formed
once.  A step then evaluates the network on the mesh nodes and on a thousand points per
atom, whatever the number of reactions.

These are energies on r2SCAN's densities.  If the data set has response tables
(:mod:`attn_dft.response`), what every system :math:`S` gains by finding its own density is
added to second order,

.. math::

    \Delta E_R(\theta)\;\to\;\Delta E_R(\theta)-\sum_S\nu_{RS}\,|R_S\,g_\theta|^2 .

The fit then sees nearly the self-consistent energies.  Without this it prefers
functionals that vary rapidly with the density, whose self-consistent energies are poor.

The objective is a sum of squares,

.. math::

    L(\theta)=\frac{\sum_R\omega_R\,(\Delta E_R-\Delta E_R^{\rm ref})^2}{\sum_R\omega_R}
        +w_{\rm atoms}L_{\rm ref}(\theta)+w_mL_m(\theta)+w_rL_r(\theta)
        +\lambda\,|\theta-\theta_0|^2,\qquad
    \omega_R=\frac1{\epsilon+|\Delta E_R^{\rm ref}|},

with energies in kcal/mol, :math:`L_{\rm ref}` the Stage 1 loss on the exact exchange and
correlation energies of atoms (:func:`attn_dft.stages.reference_energy_loss`),
:math:`L_m` a wall against energies without a lower bound (:class:`StabilityTerm`),
:math:`L_r` a penalty on what the mesh does not resolve (:class:`ResolutionTerm`), and
:math:`\theta_0` the parameters at the start.  The functional has 802 parameters, so
:func:`gauss_newton_fit` solves the full normal equations at every step.  Their
Jacobian costs about as much as three gradient steps (:func:`parameter_derivatives`).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .bounded_mgga import BoundedMetaGGA
from .constants import HARTREE_TO_KCAL_PER_MOL, PI
from .descriptor_mesh import DescriptorMesh
from .response import learned_potential, unpack
from .stability import ripples, shifted, stability_margin, uniform_tau

#: :math:`\epsilon` of the reaction weights, in hartree.
ENERGY_FLOOR = 1.0e-3
#: Fraction of a step at which its second derivative is probed.
PROBE = 0.1
#: Stability margin above which :class:`StabilityTerm` vanishes.
MARGIN_LIMIT = 0.5
#: Distance from the wall beyond which a trial step ignores a point.
NEAR_WALL = 0.3
Densities = Callable[[Any], tuple[torch.Tensor, ...]]


def learned_density(result: Any) -> tuple[torch.Tensor, ...]:
    r""":math:`e_{\rm xc}^\theta-e_{\rm xc}^{\rm r2SCAN}` of a model that returns its anchors."""

    return (
        result.xc_energy_density
        - result.anchor_exchange_energy_density
        - result.anchor_correlation_energy_density,
    )


def exchange_and_correlation(result: Any) -> tuple[torch.Tensor, ...]:
    """Exchange and correlation energy densities."""

    return result.exchange_energy_density, result.correlation_energy_density


def parameter_derivatives(
    model: nn.Module,
    inputs: Mapping[str, torch.Tensor],
    densities: Densities,
    chunk: int = 4096,
) -> Iterator[tuple[slice, list[torch.Tensor], list[torch.Tensor]]]:
    r"""Energy densities of each point and their derivatives with respect to every parameter.

    A pointwise functional passes each point :math:`i` through its networks on its own.
    One backward pass of :math:`\sum_ie_i` therefore leaves, at every linear layer
    :math:`y=Wa+b`, the signal :math:`b'_i=\partial e_i/\partial y_i` of each point
    separately, and

    .. math::

        \frac{\partial e_i}{\partial W}=b'_i\,a_i^{\sf T},\qquad
        \frac{\partial e_i}{\partial b}=b'_i ,

    summed over the spin channels where a network runs once per spin.  Automatic
    differentiation would need a backward pass for every point or every reaction.

    Yields ``(points, values, derivatives)`` for consecutive chunks, with one ``[n]`` value
    and one ``[n, P]`` derivative per density; ``P`` is ordered as ``model.parameters()``.
    """

    layers = [module for module in model.modules() if isinstance(module, nn.Linear)]
    if sum(p.numel() for layer in layers for p in layer.parameters(recurse=False)) != sum(
        p.numel() for p in model.parameters()
    ) or any(layer.bias is None for layer in layers):
        raise TypeError("every parameter of the model must belong to a linear layer with a bias")
    if not getattr(model, "pointwise", False):
        raise TypeError("the model must be pointwise: its grid points may not interact")
    total = inputs["rho_up"].shape[0]
    for start in range(0, total, chunk):
        points = slice(start, min(start + chunk, total))
        tape: dict[nn.Module, tuple[torch.Tensor, torch.Tensor]] = {}

        def record(layer: nn.Module, args: tuple, output: torch.Tensor) -> None:
            tape[layer] = (args[0].detach(), output)

        handles = [layer.register_forward_hook(record) for layer in layers]
        try:
            with torch.enable_grad():
                values = densities(model(**{key: value[points] for key, value in inputs.items()}))
        finally:
            for handle in handles:
                handle.remove()
        derivatives = []
        for k, value in enumerate(values):
            signals = torch.autograd.grad(
                value.sum(), [tape[layer][1] for layer in layers],
                retain_graph=k + 1 < len(values), allow_unused=True,
            )
            blocks = []
            for layer, signal in zip(layers, signals):
                entered, output = tape[layer]
                if signal is None:
                    signal = torch.zeros_like(output)
                n = output.shape[-2]
                entered = entered.reshape(-1, n, layer.in_features)
                signal = signal.reshape(-1, n, layer.out_features)
                blocks.append(torch.einsum("sno,sni->noi", signal, entered).reshape(n, -1))
                blocks.append(signal.sum(dim=0))
            derivatives.append(torch.cat(blocks, dim=1))
        yield points, [value.detach() for value in values], derivatives


class ReactionEnergies:
    """Reaction energies of a functional, and their derivatives, from a dataset.

    ``dataset`` is what :func:`attn_dft.reaction_tables.assemble_dataset` returns.  With its
    response tables the energies are self-consistent to second order.
    """

    def __init__(self, dataset: Mapping[str, Any], molecular_gain: float = 1.0) -> None:
        #: Factor on the gains of the molecules: their tables hold a limited number of orbital
        #: rotations on a coarse mesh and miss a part.  Measure it with self-consistent
        #: calculations of some of the same molecules; the atoms' tables need none.
        self.molecular_gain = float(molecular_gain)
        self.reactions = list(dataset["reactions"])
        self.mesh = mesh = DescriptorMesh(**dataset["mesh"])
        molecules, atoms = dataset["molecules"], dataset["atoms"]
        dispersion = dataset.get("dispersion") or {}
        count = len(self.reactions)
        self.species = sorted({name for r in self.reactions for name in r["stoich"] if name in atoms})
        position = {name: k for k, name in enumerate(self.species)}

        nodes = torch.zeros(mesh.size, dtype=torch.bool)
        for name in {name for r in self.reactions for name in r["stoich"] if name in molecules}:
            nodes[molecules[name]["nodes"].long()] = True
        self.nodes = torch.nonzero(nodes).squeeze(-1)
        column = torch.cumsum(nodes, 0) - 1
        #: ``[R, nodes]`` in single precision; the rounding is 1e-7 of the learned energy
        self.contraction = torch.zeros(count, int(nodes.sum()), dtype=torch.float32)
        #: Composition of the largest molecule of each reaction: isomers, and the points of
        #: one energy curve, share it (:func:`folds`).
        self.groups = [
            max(
                (tuple(sorted(molecules[name]["composition"].items()))
                 for name in reaction["stoich"] if name in molecules),
                key=lambda formula: sum(number for _, number in formula), default=(),
            )
            for reaction in self.reactions
        ]
        #: Each reaction as text, to recognize the same data later.
        self.names = [
            " ".join(f"{c:+g} {name}" for name, c in sorted(reaction["stoich"].items()))
            for reaction in self.reactions
        ]
        self.atom_counts = torch.zeros(count, len(self.species), dtype=torch.float64)
        base = torch.zeros(count, dtype=torch.float64)
        for row, reaction in enumerate(self.reactions):
            for name, coefficient in reaction["stoich"].items():
                record = atoms[name] if name in atoms else molecules[name]
                base[row] += coefficient * (record["base_energy"] + dispersion.get(name, 0.0))
                if name in atoms:
                    self.atom_counts[row, position[name]] += coefficient
                else:
                    self.contraction[row].index_add_(
                        0, column[record["nodes"].long()],
                        float(coefficient) * record["node_weights"].float(),
                    )
        self.reference = HARTREE_TO_KCAL_PER_MOL * torch.tensor(
            [float(r["reference"]) for r in self.reactions], dtype=torch.float64
        )
        #: Errors of the untrained functional, kcal/mol.
        self.base_error = HARTREE_TO_KCAL_PER_MOL * base - self.reference
        inputs = mesh.model_inputs()
        self.node_inputs = {key: value[nodes] for key, value in inputs.items()}
        self.node_scale = HARTREE_TO_KCAL_PER_MOL / mesh.density[nodes].pow(4.0 / 3.0)
        self.atom_inputs, self.atom_index = _concatenate(
            [atoms[name]["inputs"] for name in self.species]
        )
        #: Whether the energies include what the systems gain by finding their own densities.
        self.relaxes = dataset.get("response_mesh") is not None
        if self.relaxes:
            self._read_response(DescriptorMesh(**dataset["response_mesh"]), molecules, atoms)

    def _read_response(
        self, mesh: DescriptorMesh, molecules: Mapping[str, Any], atoms: Mapping[str, Any]
    ) -> None:
        """Collect the response tables, with their nodes as positions in ``response_inputs``."""

        #: Molecules of each reaction and their coefficients.
        self.members = [[(name, float(c)) for name, c in reaction["stoich"].items() if name in molecules]
                        for reaction in self.reactions]
        used = {name: molecules[name]["response"] for members in self.members for name, _ in members}
        nodes = torch.zeros(mesh.size, dtype=torch.bool)
        for record in used.values():
            nodes[record["nodes"].long()] = True
        column = torch.cumsum(nodes, 0) - 1
        self.responses = {name: (column[record["nodes"].long()], record) for name, record in used.items()}
        self.response_inputs = {key: value[nodes] for key, value in mesh.model_inputs().items()}
        self.response_scale = 1.0 / mesh.density[nodes].pow(4.0 / 3.0)
        self.atom_responses = [
            ({key: value.double() for key, value in atoms[name]["inputs"].items()},
             unpack(atoms[name]["response"]).double())
            for name in self.species
        ]

    def __len__(self) -> int:
        return len(self.reactions)

    def errors(
        self, model: nn.Module, rows: torch.Tensor | None = None, relaxed: bool | None = None
    ) -> torch.Tensor:
        """Predicted minus reference energy of each reaction (or of ``rows``), in kcal/mol.

        ``relaxed=False`` leaves out the gain of self-consistency; by default it is
        included whenever the data set has response tables.
        """

        rows = torch.arange(len(self)) if rows is None else rows
        (at_nodes,) = learned_density(model(**self.node_inputs))
        total = self.contraction[rows].double() @ (self.node_scale * at_nodes)
        if self.species:
            (at_atoms,) = learned_density(model(**self.atom_inputs))
            energy = torch.zeros(len(self.species), dtype=torch.float64).index_add(
                0, self.atom_index, at_atoms * self.atom_inputs["quadrature_weights"]
            )
            total = total + HARTREE_TO_KCAL_PER_MOL * self.atom_counts[rows] @ energy
        if self.relaxes if relaxed is None else relaxed:
            total = total + self.gains(model, rows)
        return self.base_error[rows] + total

    def gains(self, model: nn.Module, rows: torch.Tensor | None = None) -> torch.Tensor:
        """What self-consistency changes in each reaction energy, to second order, in kcal/mol."""

        rows = torch.arange(len(self)) if rows is None else rows
        (at_nodes,) = learned_density(model(**self.response_inputs))
        enhancement = (self.response_scale * at_nodes).float()
        gains = torch.zeros(len(rows), dtype=torch.float64)
        places, values = [], []
        for position, row in enumerate(rows.tolist()):
            for name, coefficient in self.members[row]:
                columns, record = self.responses[name]
                pull = unpack(record) @ enhancement[columns]
                places.append(position)
                values.append(-self.molecular_gain * coefficient * (pull @ pull).double())
        if places:
            gains = gains.index_add(0, torch.tensor(places), torch.stack(values))
        if self.species:
            atoms = [table @ learned_potential(model, inputs, torch.is_grad_enabled()).flatten()
                     for inputs, table in self.atom_responses]
            gains = gains - self.atom_counts[rows] @ torch.stack([pull @ pull for pull in atoms])
        return HARTREE_TO_KCAL_PER_MOL * gains

    def _gains_and_jacobian(
        self, model: nn.Module, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r""":meth:`gains` and their derivatives, :math:`-2(R\,g)^{\sf T}R\,\partial g/\partial\theta`."""

        with torch.no_grad():
            (at_nodes,) = learned_density(model(**self.response_inputs))
        enhancement = (self.response_scale * at_nodes).float()
        gains = torch.zeros(len(rows), dtype=torch.float64)
        weights = torch.zeros(len(rows), len(enhancement), dtype=torch.float32)
        for position, row in enumerate(rows.tolist()):
            for name, coefficient in self.members[row]:
                columns, record = self.responses[name]
                coefficient = self.molecular_gain * coefficient
                table = unpack(record)
                pull = table @ enhancement[columns]
                gains[position] -= coefficient * float(pull @ pull)
                weights[position].index_add_(0, columns, -2.0 * coefficient * (pull @ table))
        parameters = list(model.parameters())
        jacobian = torch.zeros(len(rows), sum(p.numel() for p in parameters), dtype=torch.float64)
        for points, _, (derivative,) in parameter_derivatives(model, self.response_inputs, learned_density):
            jacobian += (weights[:, points].double() * self.response_scale[points]) @ derivative
        for species, (inputs, table) in enumerate(self.atom_responses):
            if not len(table):
                continue
            pull = table @ learned_potential(model, inputs, create_graph=True).flatten()
            gain = -(pull @ pull)
            slope = torch.cat([
                (torch.zeros_like(p) if part is None else part).flatten()
                for p, part in zip(parameters, torch.autograd.grad(gain, parameters, allow_unused=True))
            ])
            count = self.atom_counts[rows, species]
            gains += count * gain.detach()
            jacobian += count[:, None] * slope
        return HARTREE_TO_KCAL_PER_MOL * gains, HARTREE_TO_KCAL_PER_MOL * jacobian

    def errors_and_jacobian(
        self, model: nn.Module, rows: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`errors` and their ``[R, P]`` derivatives with respect to the parameters."""

        rows = torch.arange(len(self)) if rows is None else rows
        width = sum(p.numel() for p in model.parameters())
        errors = self.base_error[rows].clone()
        jacobian = torch.zeros(len(rows), width, dtype=torch.float64)
        contraction = self.contraction[rows]
        for points, (value,), (derivative,) in parameter_derivatives(
            model, self.node_inputs, learned_density
        ):
            weights = contraction[:, points].double() * self.node_scale[points]
            errors += weights @ value
            jacobian += weights @ derivative
        if self.species:
            energy = torch.zeros(len(self.species), dtype=torch.float64)
            slope = torch.zeros(len(self.species), width, dtype=torch.float64)
            for points, (value,), (derivative,) in parameter_derivatives(
                model, self.atom_inputs, learned_density
            ):
                weight = self.atom_inputs["quadrature_weights"][points]
                energy.index_add_(0, self.atom_index[points], weight * value)
                slope.index_add_(0, self.atom_index[points], weight[:, None] * derivative)
            counts = HARTREE_TO_KCAL_PER_MOL * self.atom_counts[rows]
            errors += counts @ energy
            jacobian += counts @ slope
        if self.relaxes:
            gains, slope = self._gains_and_jacobian(model, rows)
            errors += gains
            jacobian += slope
        return errors, jacobian


class ReactionTerm:
    r"""Weighted mean square error of some of the reactions.

    As residuals, :math:`\sqrt{\omega_R/\sum\omega}\,(\Delta E_R-\Delta E_R^{\rm ref})` in
    kcal/mol.
    """

    def __init__(
        self,
        energies: ReactionEnergies,
        rows: torch.Tensor | None = None,
        energy_floor: float = ENERGY_FLOOR,
        weight: float = 1.0,
    ) -> None:
        self.energies = energies
        self.rows = torch.arange(len(energies)) if rows is None else rows
        size = energies.reference[self.rows].abs() / HARTREE_TO_KCAL_PER_MOL
        omega = 1.0 / (energy_floor + size)
        self.scale = (weight * omega / omega.sum()).sqrt()

    def residuals(self, model: nn.Module) -> torch.Tensor:
        return self.scale * self.energies.errors(model, self.rows)

    def residuals_and_jacobian(self, model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        errors, jacobian = self.energies.errors_and_jacobian(model, self.rows)
        return self.scale * errors, self.scale[:, None] * jacobian


class AtomicReferenceTerm:
    r"""The Stage 1 loss as residuals: errors of :math:`E_x` and :math:`E_c` per electron.

    ``cases`` are the ``fit`` cases of :func:`attn_dft.stages.hf_atom_cases`;
    :func:`attn_dft.stages.reference_energy_loss` is the sum of the squares at
    ``weight=1``, in (mEh per electron)\ :sup:`2`.
    """

    def __init__(self, cases: Sequence[Any], weight: float = 1.0, unit: float = 1.0e-3) -> None:
        cases = [c for c in cases if c.role == "fit" and {"exchange", "correlation"} <= set(c.metadata)]
        if not cases:
            raise ValueError("no fit case carries exchange and correlation references")
        self.inputs, self.index = _concatenate([case.inputs for case in cases])
        self.reference = torch.tensor(
            [[float(case.metadata[key]) for case in cases] for key in ("exchange", "correlation")],
            dtype=torch.float64,
        )
        electrons = torch.tensor([float(c.metadata.get("electrons", 2)) for c in cases],
                                 dtype=torch.float64)
        case_weight = torch.tensor([float(c.weight) for c in cases], dtype=torch.float64)
        self.scale = (weight * case_weight / len(cases)).sqrt() / (electrons * unit)

    def residuals(self, model: nn.Module) -> torch.Tensor:
        parts = exchange_and_correlation(model(**self.inputs))
        weights = self.inputs["quadrature_weights"]
        return torch.cat([
            self.scale * (torch.zeros_like(reference).index_add(0, self.index, weights * part) - reference)
            for part, reference in zip(parts, self.reference)
        ])

    def residuals_and_jacobian(self, model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        count = self.scale.numel()
        width = sum(p.numel() for p in model.parameters())
        energy = [torch.zeros(count, dtype=torch.float64) for _ in range(2)]
        slope = [torch.zeros(count, width, dtype=torch.float64) for _ in range(2)]
        for points, values, derivatives in parameter_derivatives(
            model, self.inputs, exchange_and_correlation
        ):
            weight = self.inputs["quadrature_weights"][points]
            for k in range(2):
                energy[k].index_add_(0, self.index[points], weight * values[k])
                slope[k].index_add_(0, self.index[points], weight[:, None] * derivatives[k])
        return (
            torch.cat([self.scale * (energy[k] - self.reference[k]) for k in range(2)]),
            torch.cat([self.scale[:, None] * slope[k] for k in range(2)]),
        )


class ResolutionTerm:
    r"""A penalty on what the descriptor mesh does not resolve.

    The tables hold a functional only as far as cubic interpolation between their nodes
    reproduces it.  A fit without this term finds features narrower than the mesh, whose
    energies in the tables are wrong.  Along every axis :math:`k`, ``count`` points
    :math:`x` are drawn at random between two neighboring nodes, and with :math:`I_kg` the
    interpolation along that axis from the four nodes around the point

    .. math::

        w\,\frac1N\sum_k\sum_{i=1}^N\bigl[U\,(g_\theta-I_kg_\theta)(x_{ki})\bigr]^2 .

    Nodes are drawn in proportion to :math:`\sum_R|C_{Ra}|`, and :math:`U` is the mean of
    :math:`\sum_a|C_{Ra}|` over the reactions.  An average is therefore the square of the
    error, in kcal/mol, of a reaction whose points all err alike: more than a real one.
    """

    def __init__(
        self, energies: ReactionEnergies, weight: float = 0.1, count: int = 1500, seed: int = 0
    ) -> None:
        mesh, generator = energies.mesh, torch.Generator().manual_seed(seed)
        use = torch.zeros(len(energies.nodes), dtype=torch.float64)
        for row in energies.contraction:
            use += row.abs()
        axes = len(mesh.shape)
        chosen = energies.nodes[torch.multinomial(use, axes * count, replacement=True, generator=generator)]
        index, rest = [], chosen
        for size in reversed(mesh.shape):
            index.insert(0, rest % size)
            rest = rest // size
        #: Mesh coordinates in units of the spacing, ``[axes, points, 5]``: four nodes and a point.
        place = torch.stack(index).double()[:, :, None].repeat(1, 1, 5)
        t = torch.rand(axes * count, dtype=torch.float64, generator=generator)
        for k, size in enumerate(mesh.shape):
            own = slice(k * count, (k + 1) * count)
            first = (index[k][own] - 1).clamp(0, size - 4).double()
            place[k, own] = first[:, None] + torch.arange(5, dtype=torch.float64)
            place[k, own, 4] = first + 1.0 + t[own]
        self.inputs = mesh.inputs_at(
            (mesh.lower[:, None, None] + mesh.spacing[:, None, None] * place).reshape(axes, -1)
        )
        difference = torch.stack((
            t * (t - 1.0) * (t - 2.0) / 6.0, -(t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
            (t + 1.0) * t * (t - 2.0) / 2.0, -(t + 1.0) * t * (t - 1.0) / 6.0, torch.ones_like(t),
        ), dim=1)
        size = HARTREE_TO_KCAL_PER_MOL * float(use.sum()) / len(energies)
        density = 2.0 * self.inputs["rho_up"].reshape(-1, 5)
        self.scale = (weight / count) ** 0.5 * size * difference / density.pow(4.0 / 3.0)

    def residuals(self, model: nn.Module) -> torch.Tensor:
        (change,) = learned_density(model(**self.inputs))
        return (self.scale * change.reshape(-1, 5)).sum(dim=1)

    def residuals_and_jacobian(self, model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        values, slopes = [], []
        for points, (value,), (derivative,) in parameter_derivatives(
            model, self.inputs, learned_density, chunk=4000
        ):
            scale = self.scale.reshape(-1)[points]
            values.append((scale * value).reshape(-1, 5).sum(dim=1))
            slopes.append((scale[:, None] * derivative).reshape(-1, 5, derivative.shape[1]).sum(dim=1))
        return torch.cat(values), torch.cat(slopes)


class StabilityTerm:
    r"""A wall that keeps self-consistent energies bounded.

    :func:`attn_dft.stability.stability_margin` is negative where a rapidly oscillating
    change of the orbitals lowers the energy.  Energies on fixed densities do not show
    this, but a self-consistent calculation finds it, the more so the larger its basis.
    With :math:`\lambda_k(x)` the second variations of all ripples at a density :math:`x`
    (:func:`attn_dft.stability.ripples`) and :math:`m=\min_k\lambda_k` the margin, the term is

    .. math::

        w_mL_m=\frac{w_m}N\sum_{i=1}^N\sum_k\max\bigl(0,\,l_i-\lambda_k(x_i)\bigr)^2,\qquad
        l_i=\min\bigl(l,\,m^{\rm r2SCAN}(x_i)\bigr),

    over densities ``points`` that need not belong to any molecule.  r2SCAN, the start of
    the fit, costs nothing.  All :math:`\lambda_k` enter, not only the lowest: the sum stays
    differentiable where two of them cross, and fits with the lowest alone stalled there.

    The residuals are signed, :math:`\sqrt{w_m/N}\,(l_i-\lambda_k)`, and one-sided: the fit
    counts only positive ones.  :meth:`residuals_and_jacobian` returns those within
    :data:`NEAR_WALL` of the wall, violated or not, so that a step can avoid them before it
    crosses.  Until its next call :meth:`trial_residuals` looks at the same points only.
    """

    one_sided = True

    def __init__(
        self,
        points: Mapping[str, torch.Tensor],
        weight: float = 100.0,
        limit: float = MARGIN_LIMIT,
    ) -> None:
        self.points = {key: value.double() for key, value in points.items()}
        self.limit = stability_margin(BoundedMetaGGA().double(), self.points).clamp(max=limit)
        self.scale = (weight / self.limit.numel()) ** 0.5
        self.near = torch.arange(self.limit.numel())

    def residuals(self, model: nn.Module) -> torch.Tensor:
        found = ripples(model, self.points).values
        return self.scale * (self.limit[:, None] - found).reshape(-1)

    def trial_residuals(self, model: nn.Module) -> torch.Tensor:
        found = ripples(model, {key: value[self.near] for key, value in self.points.items()}).values
        return self.scale * (self.limit[self.near, None] - found).reshape(-1)

    def residuals_and_jacobian(self, model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        r"""The derivative of an eigenvalue is that of the energy along its ripple.

        For a fixed ripple, :math:`\lambda=\sum_\sigma|c_\sigma|^2(1+v_\tau^\sigma)
        +d^2e_{\rm xc}(x+\epsilon t)/d\epsilon^2`.  Differences in :math:`\epsilon` and
        :math:`\tau_\sigma` leave only first derivatives with respect to the parameters.
        """

        found = ripples(model, self.points)
        close = found.values < self.limit[:, None] + NEAR_WALL
        self.near = torch.nonzero(close.any(dim=1)).squeeze(-1)
        height = (self.limit[:, None] - found.values)[self.near][close[self.near]]
        width = sum(p.numel() for p in model.parameters())
        jacobian = torch.zeros(height.numel(), width, dtype=torch.float64)

        def slope(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
            return torch.cat([d for _, _, (d,) in parameter_derivatives(model, inputs, learned_density)])

        filled = 0
        for near in self.near.split(1024):
            point, which = torch.nonzero(close[near], as_tuple=True)
            rows = jacobian[filled : filled + len(point)]
            filled += len(point)
            x = {key: value[near] for key, value in self.points.items()}
            here = slope(x)
            share = found.shares[near][point, which]
            size = []
            for k, spin in enumerate(("up", "down")):
                rho = x[f"rho_{spin}"]
                tau = uniform_tau(rho)
                size += [2.0 * (6.0 * PI**2 * rho).pow(1.0 / 3.0) * rho, tau]
                step = 1.0e-4 * tau
                kinetic = (slope({**x, f"tau_{spin}": x[f"tau_{spin}"] + step}) - here) / step[:, None]
                rows += share[:, k : k + 1] * kinetic[point]
            moving = torch.nonzero(which < 8).squeeze(-1)
            x = {key: value[point[moving]] for key, value in x.items()}
            direction = found.directions[near][point, which][moving]
            change = found.changes[near][point, which][moving]
            # small against the gradient at s = 1 and the uniform gas's tau, and against alpha
            relative = (change.abs() / torch.stack(size, dim=1)[point[moving]]).amax(dim=1)
            epsilon = 3.0e-4 / relative.clamp_min(1.0e-12)
            step = epsilon[:, None] * change
            ends = slope(shifted(x, direction, step)) + slope(shifted(x, direction, -step))
            rows[moving] += (ends - 2.0 * here[point[moving]]) / epsilon.pow(2)[:, None]
        return self.scale * height, jacobian.mul_(-self.scale)


@dataclass(frozen=True)
class FitStep:
    """One accepted step: its number, the objective, and the damping it was taken with."""

    step: int
    loss: float
    damping: float


def gauss_newton_fit(
    model: nn.Module,
    terms: Sequence[Any],
    ridge: float = 1.0e-2,
    max_steps: int = 60,
    tolerance: float = 1.0e-3,
    damping: float = 1.0e-3,
    callback: Callable[[FitStep], bool | None] | None = None,
) -> list[FitStep]:
    r"""Minimize :math:`\sum_t|r_t(\theta)|^2+\lambda|\theta-\theta_0|^2` in place.

    Each ``term`` offers ``residuals(model)`` and ``residuals_and_jacobian(model)``.  With
    :math:`J` the stacked Jacobian and :math:`H=J^{\sf T}J+(\lambda+\mu)I`, a step is

    .. math::

        \Delta\theta=v+a,\qquad
        Hv=-J^{\sf T}r-\lambda(\theta-\theta_0),\qquad
        Ha=-\tfrac12J^{\sf T}\,\frac{d^2r(\theta+tv)}{dt^2}\Big|_{t=0},

    the damped Gauss--Newton step and its correction for the curvature of the model along
    it (geodesic acceleration, Transtrum and Sethna, arXiv:1201.5885).  The second
    derivative is a finite difference and costs one more evaluation of the energies.  A
    step is taken if it lowers the objective and :math:`|a|\le\frac38|v|`; otherwise the
    damping :math:`\mu` doubles.  After a step taken at the first try it falls by 10, after
    any other by 2.  In the same time, the fit of the atomization energies of 69 molecules
    to those of M06-L came to half the error of the same rule without :math:`a`.

    Of a term with ``one_sided = True`` only positive residuals count, a wall
    (:class:`StabilityTerm`).  :math:`v` then minimizes the quadratic model of the other
    terms plus :math:`\sum_i\max(0,\,r_i+J_iv)^2` over the wall, so a step turns away from
    points it has not reached yet; the points that count are found by repetition.  Such a
    term also offers ``trial_residuals(model)`` for parameters near the last Jacobian.

    ``damping`` is the first :math:`\mu` as a fraction of the mean diagonal of
    :math:`J^{\sf T}J`.  The fit stops when a step gains less than ``tolerance`` of the
    objective, or when ``callback`` returns ``True``.
    """

    parameters = list(model.parameters())
    theta = nn.utils.parameters_to_vector(parameters).detach().clone()
    if theta.dtype != torch.float64:
        raise TypeError("the normal equations need the model in float64")
    start = theta.clone()
    identity = torch.eye(theta.numel(), dtype=torch.float64)

    walls = [term for term in terms if getattr(term, "one_sided", False)]
    terms = [term for term in terms if not getattr(term, "one_sided", False)]

    def total(smooth: Sequence[torch.Tensor], wall: Sequence[torch.Tensor], vector: torch.Tensor) -> float:
        value = sum(float(r.pow(2).sum()) for r in smooth)
        value += sum(float(r.clamp_min(0.0).pow(2).sum()) for r in wall)
        return value + ridge * float((vector - start).pow(2).sum())

    def objective(vector: torch.Tensor) -> float:
        with torch.no_grad():
            nn.utils.vector_to_parameters(vector, parameters)
            return total([term.residuals(model) for term in terms],
                         [term.trial_residuals(model) for term in walls], vector)

    history: list[FitStep] = []
    mu: float | None = None
    for step in range(1, max_steps + 1):
        with torch.no_grad():
            nn.utils.vector_to_parameters(theta, parameters)
        pairs = [term.residuals_and_jacobian(model) for term in terms]
        wall = [term.residuals_and_jacobian(model) for term in walls]
        loss = total([r for r, _ in pairs], [r for r, _ in wall], theta)
        height = torch.cat([r for r, _ in wall]) if wall else theta.new_zeros(0)
        rise = torch.cat([j for _, j in wall]) if wall else theta.new_zeros(0, theta.numel())
        normal, gradient = ridge * identity, ridge * (theta - start)
        for residual, jacobian in pairs:
            normal = normal + jacobian.T @ jacobian
            gradient = gradient + jacobian.T @ residual
        scale = float(normal.diagonal().mean())
        mu = damping * scale if mu is None else mu
        accepted, tries = False, 0
        while not accepted and mu < 1.0e6 * scale:
            tries += 1
            velocity, factor = _step_before_wall(normal + mu * identity, gradient, height, rise)
            if velocity is not None:
                bend = torch.zeros_like(velocity)
                with torch.no_grad():
                    nn.utils.vector_to_parameters(theta + PROBE * velocity, parameters)
                    for term, (residual, jacobian) in zip(terms, pairs):
                        moved = (term.residuals(model) - residual) / PROBE
                        bend += (2.0 / PROBE) * jacobian.T @ (moved - jacobian @ velocity)
                bend = -0.5 * torch.cholesky_solve(bend[:, None], factor).squeeze(-1)
                if float(bend.norm()) <= 0.375 * float(velocity.norm()):
                    trial = theta + velocity + bend
                    value = objective(trial)
                    accepted = value < loss
            if not accepted:
                mu *= 2.0
        if not accepted:
            break
        gain, theta, loss = loss - value, trial, value
        history.append(FitStep(step, loss, mu))
        mu /= 10.0 if tries == 1 else 2.0
        stop = callback(history[-1]) if callback is not None else False
        if stop or gain < tolerance * loss:
            break
    with torch.no_grad():
        nn.utils.vector_to_parameters(theta, parameters)
    return history


def _step_before_wall(
    normal: torch.Tensor, gradient: torch.Tensor, height: torch.Tensor, rise: torch.Tensor,
    rounds: int = 20,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    r"""The minimum :math:`v` of :math:`v^{\sf T}Nv+2g^{\sf T}v+\sum_i\max(0,h_i+R_iv)^2`.

    Returns it with the Cholesky factor of :math:`N+R_A^{\sf T}R_A`, where :math:`A` are the
    points with :math:`h_i+R_iv>0`; ``None`` where :math:`N` is not positive definite.
    """

    active = height > 0.0
    for _ in range(rounds):
        rows = rise[active]
        factor, failed = torch.linalg.cholesky_ex(normal + rows.T @ rows)
        if int(failed):
            return None, None
        velocity = -torch.cholesky_solve((gradient + rows.T @ height[active])[:, None], factor).squeeze(-1)
        now = height + rise @ velocity > 0.0
        if torch.equal(now, active):
            break
        active = now
    return velocity, factor


@dataclass(frozen=True)
class KernelEstimate:
    """Result of :func:`kernel_estimate`; ``errors`` are left-out errors in kcal/mol."""

    errors: torch.Tensor
    length: float
    strength: float


def kernel_estimate(
    energies: ReactionEnergies,
    rows: torch.Tensor | None = None,
    parts: Sequence[torch.Tensor] | None = None,
    lengths: Sequence[float] = (0.05, 0.1, 0.2, 0.4, 0.8),
    strengths: Sequence[float] = tuple(10.0 ** (0.5 * k) for k in range(-14, 13)),
    energy_floor: float = ENERGY_FLOOR,
    chunk: int = 256,
) -> KernelEstimate:
    r"""How well a smooth closed-shell meta-GGA of any form predicts a left-out reaction.

    Instead of a network, the correction :math:`g(x)` on the mesh is a Gaussian process
    around r2SCAN, :math:`g=0`, whose covariance falls with the squared distance along each
    mesh axis,

    .. math::

        \langle g(x)g(x')\rangle=\gamma\prod_{k=1}^3
            \exp\!\Bigl(-\frac{(x_k-x'_k)^2}{2(\ell X_k)^2}\Bigr),

    with :math:`X_k` the length of axis :math:`k`.  The reaction energies are linear in
    :math:`g`, so their covariance is :math:`CKC^{\sf T}`, and the errors of predicting a
    set :math:`T` of reactions from all the others follow from one matrix inverse,

    .. math::

        e_T=\bigl([S^{-1}]_{TT}\bigr)^{-1}[S^{-1}z]_T,\qquad
        S=CKC^{\sf T}+A A^{\sf T}+\Omega^{-1},

    where :math:`z` is the error of r2SCAN, :math:`\Omega` the reaction weights and
    :math:`A` a free energy shift of each atomic species: open shells involve other values
    of the variables, so a functional can correct them separately.  The smoothness
    :math:`\ell` and strength :math:`\gamma` (in units of the noise) with the smallest
    weighted square error are returned.

    ``parts`` are the sets left out, as positions in ``rows`` (:func:`folds`); by default each
    reaction is left out alone.  To compare with a cross-validated functional, use its
    folds.  The time grows with the cube of the number of reactions.

    It ignores the exact conditions, which can only restrict :math:`g`, and says nothing
    about features beyond :math:`(r_s,s,\alpha)`: errors that remain here need a nonlocal
    functional, or more reactions.
    """

    rows = torch.arange(len(energies)) if rows is None else rows
    mesh = energies.mesh
    target = -energies.base_error[rows]
    size = energies.reference[rows].abs() / HARTREE_TO_KCAL_PER_MOL
    omega = 1.0 / (energy_floor + size)
    omega = omega / omega.mean()
    shifts = 100.0 * energies.atom_counts[rows]
    fixed = shifts @ shifts.T + torch.diag(1.0 / omega)
    best: tuple[float, KernelEstimate] | None = None
    for length in lengths:
        factors = []
        for count in mesh.shape:
            axis = torch.linspace(0.0, 1.0, count, dtype=torch.float64)
            factors.append(torch.exp(-0.5 * ((axis[:, None] - axis[None, :]) / length) ** 2))
        gram = torch.zeros(len(rows), len(rows), dtype=torch.float64)
        for start in range(0, len(rows), chunk):
            part = rows[start : start + chunk]
            table = torch.zeros(len(part), mesh.size, dtype=torch.float64)
            table[:, energies.nodes] = energies.contraction[part].double()
            table = table.reshape(len(part), *mesh.shape)
            for k, factor in enumerate(factors, 1):
                table = torch.tensordot(table, factor, dims=([k], [0])).movedim(-1, k)
            smoothed = table.reshape(len(part), -1)[:, energies.nodes]
            for other in range(0, len(rows), chunk):
                gram[start : start + chunk, other : other + chunk] = (
                    smoothed @ energies.contraction[rows[other : other + chunk]].double().T
                )
        gram = 0.5 * HARTREE_TO_KCAL_PER_MOL**2 * (gram + gram.T)
        for strength in strengths:
            inverse = torch.linalg.inv(strength * gram + fixed)
            solved = inverse @ target
            if parts is None:
                errors = -solved / inverse.diagonal()
            else:
                errors = torch.full_like(target, float("nan"))
                for part in parts:
                    errors[part] = -torch.linalg.solve(inverse[part][:, part], solved[part])
            score = float((omega * errors.pow(2)).mean())
            if best is None or score < best[0]:
                best = score, KernelEstimate(errors, length, strength)
    return best[1]


def beyond_atoms(counts: torch.Tensor, errors: torch.Tensor) -> torch.Tensor:
    """What is left of the errors when every atomic species may shift by a constant.

    ``counts`` are :attr:`ReactionEnergies.atom_counts`.  Each error is predicted by least
    squares from the others, so the constants cost nothing in comparisons.  Much of the
    error of an atomization energy is that of the free atoms.  Reactions between
    molecules do not contain it: for them, only what is left here counts.
    """

    basis, size, _ = torch.linalg.svd(counts, full_matrices=False)
    basis = basis[:, size > 1.0e-10 * size.max()] if size.numel() and size.max() > 0.0 else basis[:, :0]
    left = errors - basis @ (basis.T @ errors)
    return left / (1.0 - basis.pow(2).sum(dim=1)).clamp_min(1.0e-10)


def between_isomers(counts: torch.Tensor, errors: torch.Tensor) -> torch.Tensor:
    """Errors of the differences of all pairs of reactions with the same free atoms.

    The difference of the atomization energies of two isomers is the energy of a reaction
    between molecules.  The atoms cancel exactly, without the fit of :func:`beyond_atoms`.
    """

    same = (counts[:, None, :] == counts[None, :, :]).all(dim=2) & (counts != 0.0).any(dim=1)
    first, second = torch.nonzero(torch.triu(same, diagonal=1), as_tuple=True)
    return errors[first] - errors[second]


def error_summary(errors: torch.Tensor, atom_counts: torch.Tensor) -> str:
    """One line for a table: the usual measures, and the two without the free atoms."""

    left, pairs = beyond_atoms(atom_counts, errors), between_isomers(atom_counts, errors)
    line = (f"MAE {errors.abs().mean():.3f}  RMS {errors.pow(2).mean().sqrt():.3f}  "
            f"mean {errors.mean():+.3f}  largest {errors.abs().max():.2f}  "
            f"beyond atoms {left.abs().mean():.3f}")
    return line + (f"  isomers {pairs.abs().mean():.3f}" if len(pairs) else "")


def folds(
    count: int, parts: int, seed: int = 0, groups: Sequence[Hashable] | None = None
) -> list[torch.Tensor]:
    """``parts`` disjoint random subsets that cover ``range(count)``, for cross-validation.

    Members with the same entry in ``groups`` stay together, so that a reaction is not
    predicted from its own isomers.
    """

    if groups is None:
        groups = range(count)
    elif len(groups) != count:
        raise ValueError("one group per member is needed")
    members: dict[Hashable, list[int]] = {}
    for member, group in enumerate(groups):
        members.setdefault(group, []).append(member)
    if not 2 <= parts <= len(members):
        raise ValueError("need between two folds and one per group")
    together = list(members.values())
    order = torch.randperm(len(together), generator=torch.Generator().manual_seed(seed))
    chosen: list[list[int]] = [[] for _ in range(parts)]
    for k in order.tolist():
        min(chosen, key=len).extend(together[k])
    return [torch.tensor(sorted(part)) for part in chosen]


def _concatenate(
    systems: Sequence[Mapping[str, torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The grid variables of several systems end to end, and the system of each point."""

    names = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
             "quadrature_weights")
    if not systems:
        return {}, torch.zeros(0, dtype=torch.long)
    if "gamma_up" in systems[0]:
        names += ("gamma_up", "gamma_down")
    inputs = {name: torch.cat([s[name].double() for s in systems]) for name in names}
    sizes = torch.tensor([s["rho_up"].shape[0] for s in systems])
    return inputs, torch.repeat_interleave(torch.arange(len(systems)), sizes)
