"""Stage 2: reaction energies from tables, their Jacobian, and the Gauss-Newton fit."""

from __future__ import annotations

import unittest

import torch

from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL, PI
from attn_dft.descriptor_mesh import DEFAULT_SHAPE, DescriptorMesh
from attn_dft.reaction_fit import (
    AtomicReferenceTerm,
    ReactionEnergies,
    ReactionTerm,
    ResolutionTerm,
    StabilityTerm,
    _step_before_wall,
    between_isomers,
    beyond_atoms,
    folds,
    gauss_newton_fit,
    kernel_estimate,
    learned_density,
    parameter_derivatives,
)
from attn_dft.reaction_tables import RESPONSE_SHAPE, assemble_dataset
from attn_dft.response import learned_potential, pack, unpack
from attn_dft.stability import closed_shell_probes, polarized_probes, stability_margin
from attn_dft.stages import AnalyticConditionCase, reference_energy_loss

THIRD = 1.0 / 3.0


def random_model(seed: int, size: float = 0.3) -> BoundedMetaGGA:
    torch.manual_seed(seed)
    model = BoundedMetaGGA().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(size * torch.randn_like(parameter))
    return model


def channel(rs: torch.Tensor, s: torch.Tensor, alpha: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Density, gradient and tau of an unpolarized density with these descriptors."""

    rho = 3.0 / (4.0 * PI * rs**3)
    kf = (3.0 * PI**2 * rho) ** THIRD
    grad = 2.0 * kf * rho * s
    return rho, grad, alpha * 0.3 * kf**2 * rho + grad**2 / (8.0 * rho)


def random_points(n: int, generator: torch.Generator, polarized: bool) -> dict[str, torch.Tensor]:
    """A made-up system: ``n`` points whose descriptors drift smoothly, of two electrons."""

    draw = torch.rand(n, 6, generator=generator, dtype=torch.float64)
    centre = torch.rand(3, generator=generator, dtype=torch.float64)
    spins = []
    for k in range(2 if polarized else 1):
        rs = torch.exp(-1.5 + 3.0 * draw[:, 0] + centre[0])
        rho, grad, tau = channel(rs, 2.0 * draw[:, 1 + k] * (0.5 + centre[1]),
                                 1.5 * draw[:, 3 + k] * (0.5 + centre[2]))
        share = (0.7, 0.3)[k] if polarized else 0.5
        gradient = torch.zeros(n, 3, dtype=torch.float64)
        gradient[:, k] = share * grad
        spins.append((share * rho, gradient, share * tau))
    up, down = spins[0], spins[-1]
    weights = 0.5 * draw[:, 5]
    weights = weights * 2.0 / torch.sum(weights * (up[0] + down[0]))
    return {
        "rho_up": up[0], "rho_down": down[0], "grad_rho_up": up[1], "grad_rho_down": down[1],
        "tau_up": up[2], "tau_down": down[2], "quadrature_weights": weights,
    }


def energy(model: BoundedMetaGGA, points: dict[str, torch.Tensor]) -> torch.Tensor:
    (change,) = learned_density(model(**points))
    return torch.sum(change * points["quadrature_weights"])


def made_up_dataset(molecules: int = 24, truth: BoundedMetaGGA | None = None, seed: int = 0,
                    shape: tuple[int, int, int] = (12, 12, 12)):
    """Molecules and two atoms of random points; references from ``truth``, if given."""

    generator = torch.Generator().manual_seed(seed)
    mesh = DescriptorMesh(shape)
    atoms = {name: {"base_energy": -1.0 - k, "inputs": random_points(150, generator, True)}
             for k, name in enumerate(("X", "Y"))}
    records, points, reactions = {}, {}, []
    for k in range(molecules):
        name = f"m{k}"
        points[name] = random_points(200, generator, False)
        p = points[name]
        table = mesh.deposit(
            p["quadrature_weights"], 2.0 * p["rho_up"], 2.0 * p["grad_rho_up"].norm(dim=-1),
            2.0 * p["tau_up"],
        )
        nodes = torch.nonzero(table).squeeze(-1)
        records[name] = {
            "composition": {"X": 1, "Y": 1 + k % 3}, "base_energy": -3.5 - 2.0 * (k % 3), "charge": 0,
            "nodes": nodes.to(torch.int32), "node_weights": table[nodes].to(torch.float32),
        }
        stoich = {name: -1.0, "X": 1.0, "Y": 1.0 + k % 3}
        base = sum(c * (atoms[s] if s in atoms else records[s])["base_energy"] for s, c in stoich.items())
        reactions.append({"stoich": stoich, "reference": base, "set": "made up"})
    dataset = assemble_dataset(mesh, records, atoms, reactions)
    if truth is not None:
        with torch.no_grad():
            energies = ReactionEnergies(dataset)
            shift = energies.errors(truth) / HARTREE_TO_KCAL_PER_MOL
        for reaction, extra in zip(dataset["reactions"], shift.tolist()):
            reaction["reference"] += extra
    return dataset, points, atoms


class ParameterDerivatives(unittest.TestCase):
    def test_match_autograd_point_by_point(self) -> None:
        """Both networks, both spins, polarized points; order as model.parameters()."""

        model = random_model(0)
        points = random_points(7, torch.Generator().manual_seed(1), polarized=True)
        found = torch.cat([d[0] for _, _, d in parameter_derivatives(model, points, learned_density, 3)])
        (value,) = learned_density(model(**points))
        for i in range(7):
            grads = torch.autograd.grad(value[i], list(model.parameters()), retain_graph=True)
            expected = torch.cat([g.reshape(-1) for g in grads])
            self.assertLess(float((found[i] - expected).abs().max()),
                            1.0e-12 * (1.0 + float(expected.abs().max())))

    def test_refuses_what_it_cannot_differentiate(self) -> None:
        model = random_model(0)
        points = random_points(3, torch.Generator().manual_seed(1), polarized=True)
        model.extra = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        with self.assertRaises(TypeError):
            next(parameter_derivatives(model, points, learned_density))


class Energies(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset, self.points, self.atoms = made_up_dataset(8)
        self.energies = ReactionEnergies(self.dataset)

    def test_tables_match_the_grid_points(self) -> None:
        """On the default mesh: the coarse one of the other tests is off by up to 2 %."""

        model = random_model(3)
        dataset, points, atoms = made_up_dataset(8, shape=DEFAULT_SHAPE)
        with torch.no_grad():
            errors = ReactionEnergies(dataset).errors(model)
            atoms = {k: energy(model, v["inputs"]) for k, v in atoms.items()}
            for k, reaction in enumerate(dataset["reactions"]):
                direct = sum(
                    c * (atoms[s] if s in atoms else energy(model, points[s]))
                    for s, c in reaction["stoich"].items()
                ) * HARTREE_TO_KCAL_PER_MOL
                self.assertLess(abs(float(errors[k] / direct) - 1.0), 2.0e-3)

    def test_untrained_functional_keeps_the_base_energies(self) -> None:
        with torch.no_grad():
            errors = self.energies.errors(BoundedMetaGGA().double())
        self.assertLess(float((errors - self.energies.base_error).abs().max()), 1.0e-8)

    def test_jacobian_matches_autograd(self) -> None:
        model = random_model(4)
        rows = torch.tensor([5, 2])
        errors, jacobian = self.energies.errors_and_jacobian(model, rows)
        expected = self.energies.errors(model, rows)
        self.assertLess(float((errors - expected.detach()).abs().max()), 1.0e-9)
        for k in range(2):
            grads = torch.autograd.grad(expected[k], list(model.parameters()), retain_graph=True)
            grads = torch.cat([g.reshape(-1) for g in grads])
            self.assertLess(float((jacobian[k] - grads).abs().max()),
                            1.0e-9 * float(grads.abs().max()))

    def test_dispersion_enters_the_base_energies(self) -> None:
        with_dispersion = dict(self.dataset, dispersion={"m0": -0.01})
        shift = ReactionEnergies(with_dispersion).base_error - self.energies.base_error
        self.assertAlmostEqual(float(shift[0]), 0.01 * HARTREE_TO_KCAL_PER_MOL, places=8)
        self.assertEqual(float(shift[1:].abs().max()), 0.0)

    def test_reaction_of_unknown_system_is_refused(self) -> None:
        reactions = [{"stoich": {"nothing": 1.0}, "reference": 0.0, "set": ""}]
        with self.assertRaises(ValueError):
            assemble_dataset(DescriptorMesh((5, 5, 5)), {}, {}, reactions)


class GainOfSelfConsistency(unittest.TestCase):
    """Response tables of random numbers: the fit must use them as documented."""

    def setUp(self) -> None:
        dataset, _, atoms = made_up_dataset(6)
        generator = torch.Generator().manual_seed(9)
        self.mesh = DescriptorMesh(RESPONSE_SHAPE)
        for record in dataset["molecules"].values():
            nodes = torch.randperm(self.mesh.size, generator=generator)[:300].sort().values
            table = 0.002 * torch.randn(5, 300, generator=generator, dtype=torch.float64)
            record["response"] = {"nodes": nodes.to(torch.int32), **pack(table)}
        for rows, record in zip((4, 0), atoms.values()):
            table = 0.002 * torch.randn(rows, 150, 2, 5, generator=generator, dtype=torch.float64)
            record["response"] = pack(table)
        self.atoms = atoms
        self.dataset = assemble_dataset(DescriptorMesh((12, 12, 12)), dataset["molecules"], atoms,
                                        dataset["reactions"])
        self.energies = ReactionEnergies(self.dataset)

    def test_is_minus_the_square_of_the_table_times_the_functional(self) -> None:
        model = random_model(6)
        g = self.mesh.learned_enhancement(model).detach()
        expected = []
        for reaction in self.dataset["reactions"]:
            total = 0.0
            for name, coefficient in reaction["stoich"].items():
                if name in self.atoms:
                    record = self.atoms[name]
                    values = learned_potential(model, record["inputs"]).flatten()
                else:
                    record = self.dataset["molecules"][name]
                    values = g[record["response"]["nodes"].long()]
                pull = unpack(record["response"]).double() @ values
                total -= HARTREE_TO_KCAL_PER_MOL * coefficient * float(pull @ pull)
            expected.append(total)
        with torch.no_grad():
            found = self.energies.errors(model) - self.energies.errors(model, relaxed=False)
        torch.testing.assert_close(found, torch.tensor(expected, dtype=torch.float64), rtol=1.0e-5, atol=1.0e-6)
        self.assertGreater(float(found.abs().min()), 1.0e-3)

    def test_jacobian_matches_autograd(self) -> None:
        model, rows = random_model(6), torch.tensor([4, 1])
        errors, jacobian = self.energies.errors_and_jacobian(model, rows)
        direct = self.energies.errors(model, rows)
        torch.testing.assert_close(errors, direct.detach(), rtol=1.0e-9, atol=1.0e-7)
        for k in range(2):
            grads = torch.autograd.grad(direct[k], list(model.parameters()), retain_graph=True)
            expected = torch.cat([g.reshape(-1) for g in grads])
            self.assertLess(float((jacobian[k] - expected).abs().max()), 1.0e-5 * float(expected.abs().max()))

    def test_factor_on_the_molecules_gain(self) -> None:
        plain, scaled = ReactionEnergies(self.dataset), ReactionEnergies(self.dataset, molecular_gain=1.3)
        model = random_model(6)
        with torch.no_grad():
            whole = plain.gains(model)
            atoms = torch.stack([(table @ learned_potential(model, inputs).flatten()).pow(2).sum()
                                 for inputs, table in plain.atom_responses])
            atomic = -HARTREE_TO_KCAL_PER_MOL * plain.atom_counts @ atoms
            torch.testing.assert_close(scaled.gains(model), atomic + 1.3 * (whole - atomic))
            errors = scaled.errors(model)
        torch.testing.assert_close(scaled.errors_and_jacobian(model)[0], errors)

    def test_without_tables_nothing_changes(self) -> None:
        dataset, _, _ = made_up_dataset(6)
        plain, model = ReactionEnergies(dataset), random_model(6)
        self.assertFalse(plain.relaxes)
        with torch.no_grad():
            self.assertTrue(torch.equal(plain.errors(model), plain.errors(model, relaxed=False)))

    def test_all_systems_or_none(self) -> None:
        del next(iter(self.atoms.values()))["response"]
        with self.assertRaisesRegex(ValueError, "response"):
            assemble_dataset(self.mesh, self.dataset["molecules"], self.atoms, self.dataset["reactions"])


class AtomicReferenceResiduals(unittest.TestCase):
    def test_squares_sum_to_the_stage_1_loss(self) -> None:
        generator = torch.Generator().manual_seed(5)
        cases = tuple(
            AnalyticConditionCase(
                kind="atom_hf", inputs=random_points(60, generator, True), role=role,
                target_xc_energy=torch.tensor(-1.0),
                metadata={"exchange": -0.8, "correlation": -0.05, "electrons": 2 + k},
            )
            for k, role in enumerate(("fit", "validate", "fit"))
        )
        term, model = AtomicReferenceTerm(cases), random_model(6)
        residual, jacobian = term.residuals_and_jacobian(model)
        loss = reference_energy_loss(model, cases)
        self.assertAlmostEqual(float(residual.pow(2).sum() / loss.detach()), 1.0, places=12)
        with torch.no_grad():
            self.assertLess(float((term.residuals(model) - residual).abs().max()), 1.0e-9)
        grads = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, list(model.parameters()))])
        self.assertLess(float((2.0 * jacobian.T @ residual - grads).abs().max()),
                        1.0e-9 * float(grads.abs().max()))


class Resolution(unittest.TestCase):
    def setUp(self) -> None:
        self.energies = ReactionEnergies(made_up_dataset(6)[0])
        self.term = ResolutionTerm(self.energies, weight=2.0, count=200)

    def test_only_what_cubics_miss_costs(self) -> None:
        """r2SCAN costs nothing, a cubic in the mesh coordinates neither, a quartic does."""

        self.assertLess(float(self.term.residuals(BoundedMetaGGA().double()).detach().abs().max()), 1.0e-9)
        points, mesh = self.term.inputs, self.energies.mesh
        rho = 2.0 * points["rho_up"]
        x = mesh.coordinates(rho, 2.0 * points["grad_rho_up"].norm(dim=-1), 2.0 * points["tau_up"])
        z = (x - mesh.lower[:, None]) / mesh.spacing[:, None] / 10.0
        for power, resolved in ((3, True), (4, False)):
            change = rho.pow(4.0 / 3.0) * z.pow(power).sum(dim=0)
            cost = float((self.term.scale * change.reshape(-1, 5)).sum(dim=1).abs().max())
            size = float((self.term.scale * change.reshape(-1, 5)).abs().max())
            self.assertEqual(cost < 1.0e-9 * size, resolved)

    def test_jacobian_matches_finite_differences(self) -> None:
        model = random_model(3)
        parameters = list(model.parameters())
        theta = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        direction = torch.randn(theta.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        residual, jacobian = self.term.residuals_and_jacobian(model)
        with torch.no_grad():
            self.assertLess(float((self.term.residuals(model) - residual).abs().max()),
                            1.0e-9 * float(residual.abs().max()))
            ends = []
            for sign in (1.0, -1.0):
                torch.nn.utils.vector_to_parameters(theta + sign * 1.0e-5 * direction, parameters)
                ends.append(self.term.residuals(model))
        slope = (ends[0] - ends[1]) / 2.0e-5
        self.assertLess(float((jacobian @ direction - slope).norm() / slope.norm()), 1.0e-5)


class StabilityWall(unittest.TestCase):
    def test_r2scan_costs_nothing(self) -> None:
        for points in (closed_shell_probes(500), polarized_probes(500)):
            term = StabilityTerm(points)
            self.assertLessEqual(float(term.residuals(BoundedMetaGGA().double()).max()), 0.0)

    def test_jacobian_matches_finite_differences(self) -> None:
        model = random_model(8, size=0.4)
        parameters = list(model.parameters())
        theta = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        direction = torch.randn_like(theta)
        direction /= direction.norm()
        for points in (closed_shell_probes(400), polarized_probes(400)):
            term = StabilityTerm(points)
            everything = term.residuals(model)
            residual, jacobian = term.residuals_and_jacobian(model)
            trial = term.trial_residuals(model)
            total = everything.clamp_min(0.0).pow(2).sum()
            self.assertGreater(int((residual > 0.0).sum()), 50)
            for part in (residual, trial):
                self.assertAlmostEqual(float(part.clamp_min(0.0).pow(2).sum() / total), 1.0, places=10)
            ends = []
            for sign in (1.0, -1.0):
                torch.nn.utils.vector_to_parameters(theta + sign * 1.0e-5 * direction, parameters)
                ends.append(term.trial_residuals(model).clamp_min(0.0).pow(2).sum())
            torch.nn.utils.vector_to_parameters(theta, parameters)
            slope = float(ends[0] - ends[1]) / 2.0e-5
            found = float(2.0 * (jacobian @ direction) @ residual.clamp_min(0.0))
            self.assertAlmostEqual(found / slope, 1.0, places=3)

    def test_step_minimizes_its_model(self) -> None:
        """Zero gradient of v N v + 2 g v + sum max(0, h + R v)^2, with the wall in play."""

        generator = torch.Generator().manual_seed(0)
        draw = [torch.randn(*shape, dtype=torch.float64, generator=generator)
                for shape in ((30, 12), (12,), (200, 12), (200,))]
        normal = draw[0].T @ draw[0] + 0.1 * torch.eye(12, dtype=torch.float64)
        gradient, rise, height = 5.0 * draw[1], draw[2], draw[3] - 1.0
        velocity, _ = _step_before_wall(normal, gradient, height, rise)
        above = (height + rise @ velocity).clamp_min(0.0)
        self.assertGreater(int((above > 0.0).sum()), 5)
        self.assertLess(float((normal @ velocity + gradient + rise.T @ above).abs().max()), 1.0e-9)

    def test_a_fit_stays_stable(self) -> None:
        """References from an unstable functional: the wall holds, and the energies still fit."""

        dataset, _, _ = made_up_dataset(40, truth=random_model(21, size=0.4))
        energies, elsewhere = ReactionEnergies(dataset), closed_shell_probes(2000, seed=5)
        anchor = stability_margin(BoundedMetaGGA().double(), elsewhere).clamp(max=0.0)
        unstable = []
        for walls in ([], [StabilityTerm(closed_shell_probes(1000), weight=400.0)]):
            torch.manual_seed(0)
            model = BoundedMetaGGA().double()
            gauss_newton_fit(model, [ReactionTerm(energies), *walls], ridge=1.0e-3, max_steps=20)
            unstable.append(float((stability_margin(model, elsewhere) < anchor - 0.05).double().mean()))
            with torch.no_grad():
                self.assertLess(float(energies.errors(model).abs().mean()),
                                0.2 * float(energies.base_error.abs().mean()))
        self.assertGreater(unstable[0], 0.05)
        self.assertLess(unstable[1], 0.1 * unstable[0])


class Fit(unittest.TestCase):
    def test_recovers_reactions_of_another_functional(self) -> None:
        """References from a known functional of the same form: fitted, and predicted."""

        truth = random_model(11, size=0.2)
        dataset, _, _ = made_up_dataset(60, truth=truth)
        energies = ReactionEnergies(dataset)
        held_out = folds(len(energies), 5)[0]
        fitted = torch.tensor([k for k in range(len(energies)) if k not in set(held_out.tolist())])
        torch.manual_seed(0)
        model = BoundedMetaGGA().double()
        history = gauss_newton_fit(model, [ReactionTerm(energies, fitted)], ridge=1.0e-4,
                                   max_steps=25, tolerance=1.0e-4)
        losses = [step.loss for step in history]
        self.assertEqual(losses, sorted(losses, reverse=True))
        with torch.no_grad():
            errors = energies.errors(model)
        before, after = energies.base_error, errors
        self.assertLess(float(after[fitted].abs().mean()), 0.05 * float(before[fitted].abs().mean()))
        self.assertLess(float(after[held_out].abs().mean()), 0.2 * float(before[held_out].abs().mean()))

    def test_strong_ridge_keeps_the_start(self) -> None:
        dataset, _, _ = made_up_dataset(8, truth=random_model(12, size=0.2))
        torch.manual_seed(0)
        model = BoundedMetaGGA().double()
        start = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
        gauss_newton_fit(model, [ReactionTerm(ReactionEnergies(dataset))], ridge=1.0e9, max_steps=2)
        moved = torch.nn.utils.parameters_to_vector(model.parameters()).detach() - start
        self.assertLess(float(moved.abs().max()), 1.0e-3)

    def test_single_precision_is_refused(self) -> None:
        dataset, _, _ = made_up_dataset(2)
        with self.assertRaises(TypeError):
            gauss_newton_fit(BoundedMetaGGA().float(), [ReactionTerm(ReactionEnergies(dataset))])

    def test_folds_partition_the_reactions(self) -> None:
        parts = folds(23, 5, seed=3)
        self.assertEqual(sorted(torch.cat(parts).tolist()), list(range(23)))
        self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)

    def test_folds_keep_isomers_together(self) -> None:
        energies = ReactionEnergies(made_up_dataset(23)[0])
        self.assertEqual(len(set(energies.groups)), 3)
        parts = folds(23, 3, groups=energies.groups)
        self.assertEqual(sorted(torch.cat(parts).tolist()), list(range(23)))
        for part in parts:
            self.assertEqual(len({energies.groups[k] for k in part.tolist()}), 1)
        with self.assertRaises(ValueError):
            folds(23, 4, groups=energies.groups)


class BeyondAtomsTest(unittest.TestCase):
    def test_constants_per_element_are_removed_and_nothing_else(self) -> None:
        generator = torch.Generator().manual_seed(5)
        counts = torch.randint(0, 4, (40, 3), generator=generator).double()
        shifts = torch.tensor([3.0, -7.0, 0.5], dtype=torch.float64)
        self.assertLess(float(beyond_atoms(counts, counts @ shifts).abs().max()), 1.0e-10)
        errors = torch.randn(40, dtype=torch.float64, generator=generator)
        left = beyond_atoms(counts, errors)
        self.assertLess(float((beyond_atoms(counts, errors + counts @ shifts) - left).abs().max()), 1.0e-10)
        others = torch.arange(40) != 11
        fitted = torch.linalg.lstsq(counts[others], errors[others, None]).solution[:, 0]
        self.assertAlmostEqual(float(left[11]), float(errors[11] - counts[11] @ fitted), places=10)

    def test_pairs_of_isomers(self) -> None:
        counts = torch.tensor([[1, 2], [0, 0], [1, 2], [2, 1], [1, 2], [0, 0]], dtype=torch.float64)
        errors = torch.tensor([1.0, 5.0, 3.0, 9.0, 7.0, 6.0], dtype=torch.float64)
        # rows 0, 2 and 4; those without atoms are not differences of atomization energies
        self.assertEqual(between_isomers(counts, errors).tolist(), [-2.0, -6.0, -4.0])
        shifts = torch.tensor([3.0, -7.0], dtype=torch.float64)
        self.assertEqual(between_isomers(counts, errors + counts @ shifts).tolist(), [-2.0, -6.0, -4.0])
        self.assertEqual(len(between_isomers(counts[:, :0], errors)), 0)

    def test_reactions_without_atoms_are_unchanged(self) -> None:
        errors = torch.randn(6, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
        self.assertTrue(torch.equal(beyond_atoms(torch.zeros(6, 2, dtype=torch.float64), errors), errors))
        self.assertTrue(torch.equal(beyond_atoms(torch.zeros(6, 0, dtype=torch.float64), errors), errors))


class KernelEstimateTest(unittest.TestCase):
    def test_left_out_errors_are_those_of_refitting(self) -> None:
        """The closed form against leaving reactions out and predicting them."""

        dataset, _, _ = made_up_dataset(12, truth=random_model(13, size=0.2))
        energies = ReactionEnergies(dataset)
        settings = dict(lengths=(0.2,), strengths=(1.0e-3,))
        groups = folds(12, 3, seed=1)
        one_by_one = kernel_estimate(energies, **settings).errors
        by_groups = kernel_estimate(energies, parts=groups, **settings).errors
        size = energies.reference.abs() / HARTREE_TO_KCAL_PER_MOL
        omega = 1.0 / (1.0e-3 + size)
        omega = omega / omega.mean()
        axes = [torch.linspace(0.0, 1.0, n, dtype=torch.float64) for n in energies.mesh.shape]
        x = torch.cartesian_prod(*axes)[energies.nodes]
        kernel = torch.exp(-0.5 * (torch.cdist(x, x) / 0.2) ** 2)
        c = HARTREE_TO_KCAL_PER_MOL * energies.contraction.double()
        shifts = 100.0 * energies.atom_counts
        signal = 1.0e-3 * c @ kernel @ c.T + shifts @ shifts.T
        for found, left_out in ((one_by_one, [0]), (one_by_one, [7]), (by_groups, groups[0].tolist()),
                                (by_groups, groups[2].tolist())):
            others = [k for k in range(12) if k not in left_out]
            covariance = signal[others][:, others] + torch.diag(1.0 / omega[others])
            predicted = signal[left_out][:, others] @ torch.linalg.solve(
                covariance, -energies.base_error[others])
            remaining = predicted + energies.base_error[left_out]
            self.assertLess(float((found[left_out] - remaining).abs().max()), 1.0e-5)

    def test_finds_a_meta_gga_correction(self) -> None:
        """References from another meta-GGA: most of the error is predicted from the others."""

        dataset, _, _ = made_up_dataset(80, truth=random_model(14, size=0.2))
        energies = ReactionEnergies(dataset)
        found = kernel_estimate(energies)
        self.assertLess(float(found.errors.abs().mean()), 0.2 * float(energies.base_error.abs().mean()))


if __name__ == "__main__":
    unittest.main()
