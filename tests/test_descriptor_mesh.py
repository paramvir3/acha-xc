"""Closed-shell densities as weights on a fixed descriptor mesh."""

from __future__ import annotations

import unittest

import torch

from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.constants import PI
from attn_dft.descriptor_mesh import DescriptorMesh

THIRD = 1.0 / 3.0


def random_model(seed: int, size: float = 0.3) -> BoundedMetaGGA:
    torch.manual_seed(seed)
    model = BoundedMetaGGA().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(size * torch.randn_like(parameter))
    return model


def random_density(n: int = 4000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Points spread over the descriptors molecules reach, with some negative weights."""

    generator = torch.Generator().manual_seed(seed)
    draw = [torch.rand(n, generator=generator, dtype=torch.float64) for _ in range(4)]
    rs = torch.exp(torch.log(torch.tensor(0.05)) + draw[0] * torch.log(torch.tensor(200.0)))
    s, alpha = 4.0 * draw[1], 5.0 * draw[2] ** 2
    rho = 3.0 / (4.0 * PI * rs.double() ** 3)
    kf = (3.0 * PI**2 * rho) ** THIRD
    grad = 2.0 * kf * rho * s
    tau = alpha * 0.3 * kf**2 * rho + grad**2 / (8.0 * rho)
    # the same number of electrons per point, as on an atom-centred grid
    weights = (draw[3] - 0.03) / rho
    return {"quadrature_weights": weights, "rho": rho, "grad_norm": grad, "tau": tau}


def energy_change(model: BoundedMetaGGA, data: dict[str, torch.Tensor]) -> torch.Tensor:
    gradient = torch.zeros(data["rho"].numel(), 3, dtype=torch.float64)
    gradient[:, 2] = 0.5 * data["grad_norm"]
    out = model(
        rho_up=0.5 * data["rho"], rho_down=0.5 * data["rho"],
        grad_rho_up=gradient, grad_rho_down=gradient,
        tau_up=0.5 * data["tau"], tau_down=0.5 * data["tau"],
        quadrature_weights=data["quadrature_weights"],
    )
    change = (out.xc_energy_density - out.anchor_exchange_energy_density
              - out.anchor_correlation_energy_density)
    return torch.sum(change * data["quadrature_weights"])


class DescriptorMeshTest(unittest.TestCase):
    def setUp(self) -> None:
        self.data = random_density()
        self.mesh = DescriptorMesh()

    def _integral(self, function) -> torch.Tensor:
        x = self.mesh.coordinates(self.data["rho"], self.data["grad_norm"], self.data["tau"])
        amount = self.data["quadrature_weights"] * self.data["rho"] ** (4.0 * THIRD)
        return torch.sum(amount * function(*x))

    def _nodes(self) -> tuple[torch.Tensor, ...]:
        mesh = self.mesh
        return mesh.rs.log(), mesh.s / (1.0 + mesh.s), mesh.alpha / (1.0 + mesh.alpha)

    def test_nodes_reproduce_their_own_coordinates(self) -> None:
        """The model inputs at a node give back the node's (r_s, s, alpha)."""

        inputs = self.mesh.model_inputs()
        found = self.mesh.coordinates(
            2.0 * inputs["rho_up"], 2.0 * inputs["grad_rho_up"].norm(dim=-1), 2.0 * inputs["tau_up"]
        )
        for got, expected in zip(found, self._nodes()):
            self.assertLess(float((got - expected).abs().max()), 1.0e-9)

    def test_cubics_are_integrated_exactly(self) -> None:
        weights = self.mesh.deposit(**self.data)
        for function in (
            lambda u, p, q: torch.ones_like(u),
            lambda u, p, q: u**3 - 2.0 * p * q,
            lambda u, p, q: (u * p * q) ** 3,
        ):
            exact = self._integral(function)
            self.assertAlmostEqual(
                float(weights @ function(*self._nodes()) / exact), 1.0, places=10
            )

    def test_fourth_order_convergence(self) -> None:
        def function(u, p, q):
            return torch.sin(u) * torch.exp(-p) * torch.cos(2.0 * q)

        errors = []
        for shape in ((15, 15, 15), (29, 29, 29)):  # the spacing halves
            self.mesh = DescriptorMesh(shape)
            weights = self.mesh.deposit(**self.data)
            errors.append(abs(float(weights @ function(*self._nodes()) - self._integral(function))))
        self.assertGreater(errors[0] / errors[1], 8.0)

    def test_energy_of_a_random_functional(self) -> None:
        weights = self.mesh.deposit(**self.data)
        for seed in range(3):
            model = random_model(seed)
            with torch.no_grad():
                exact = energy_change(model, self.data)
                table = weights @ self.mesh.learned_enhancement(model)
            self.assertLess(abs(float(table / exact) - 1.0), 2.0e-3)

    def test_parameter_gradient_of_a_random_functional(self) -> None:
        model = random_model(0)
        weights = self.mesh.deposit(**self.data)
        parameters = list(model.parameters())
        exact = torch.autograd.grad(energy_change(model, self.data), parameters)
        table = torch.autograd.grad(weights @ self.mesh.learned_enhancement(model), parameters)
        exact, table = (torch.cat([g.reshape(-1) for g in grads]) for grads in (exact, table))
        self.assertLess(float((table - exact).norm() / exact.norm()), 5.0e-3)

    def test_untrained_functional_changes_nothing(self) -> None:
        with torch.no_grad():
            change = self.mesh.learned_enhancement(BoundedMetaGGA().double())
        self.assertLess(float(change.abs().max()), 1.0e-14)  # rounding of (x + c) - x - c

    def test_blocks_add_up(self) -> None:
        whole = self.mesh.deposit(**self.data)
        parts = sum(
            self.mesh.deposit(**{key: value[part] for key, value in self.data.items()})
            for part in (slice(0, 1500), slice(1500, None))
        )
        self.assertLess(float((whole - parts).abs().max()), 1.0e-12 * float(whole.abs().max()))

    def test_points_outside_the_mesh_go_to_its_faces(self) -> None:
        """Extreme points keep their share of the integral and stay finite."""

        rho = torch.tensor([1.0e6, 1.0e-10, 1.0e-20, 1.0], dtype=torch.float64)
        data = {
            "quadrature_weights": torch.ones(4, dtype=torch.float64),
            "rho": rho,
            "grad_norm": torch.tensor([0.0, 1.0, 1.0, 1.0e8], dtype=torch.float64),
            "tau": torch.tensor([1.0e12, 1.0, 1.0, 0.0], dtype=torch.float64),
        }
        weights = self.mesh.deposit(**data)
        self.assertTrue(bool(torch.isfinite(weights).all()))
        kept = rho[rho > 1.0e-12] ** (4.0 * THIRD)
        self.assertAlmostEqual(float(weights.sum() / kept.sum()), 1.0, places=12)

    def test_first_order_changes(self) -> None:
        """Changes of the density move the weights, and a potential measures the same."""

        mesh, density = DescriptorMesh(shape=(12, 14, 14)), random_density(600, 3)
        weights, fields = density["quadrature_weights"], [density[k] for k in ("rho", "grad_norm", "tau")]
        generator = torch.Generator().manual_seed(4)
        changes = [field[:, None] * (torch.rand(len(field), 3, generator=generator, dtype=torch.float64) - 0.5)
                   for field in fields]
        exact = mesh.deposit_change(weights, *fields, changes)
        step = 1.0e-6  # so small that no point crosses a cell of the piecewise cubic
        for k in range(3):
            up, down = (mesh.deposit(weights, *(f + sign * step * c[:, k] for f, c in zip(fields, changes)))
                        for sign in (1.0, -1.0))
            self.assertLess(float((exact[:, k] - (up - down) / (2.0 * step)).abs().max()),
                            1.0e-6 * float(exact[:, k].abs().max()))

        functions = torch.rand(mesh.size, 5, generator=generator, dtype=torch.float64)
        potentials = mesh.potentials(functions, *fields)
        by_potential = sum(torch.einsum("p,pg,pd->gd", weights, v, c) for v, c in zip(potentials, changes))
        torch.testing.assert_close(by_potential, functions.T @ exact, rtol=1.0e-10, atol=1.0e-12)

    def test_settings_rebuild_the_mesh(self) -> None:
        mesh = DescriptorMesh((9, 10, 11), rs_range=(0.05, 40.0), s_max=9.0, alpha_max=19.0)
        again = DescriptorMesh(**mesh.settings())
        self.assertEqual(again.shape, mesh.shape)
        for name in ("rs", "s", "alpha"):
            self.assertTrue(torch.allclose(getattr(again, name), getattr(mesh, name), rtol=1.0e-12))


if __name__ == "__main__":
    unittest.main()
