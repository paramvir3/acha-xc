"""Second-order stability of the energy against rapidly oscillating changes of the orbitals."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from attn_dft.bounded_mgga import BoundedMetaGGA
from attn_dft.constants import PI
from attn_dft.stability import closed_shell_probes, polarized_probes, ripples, stability_margin

try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except ImportError:  # pragma: no cover
    HAVE_PYSCF = False


class GradientSquared(torch.nn.Module):
    """``-slope |grad n|^2 / n^{4/3}``, an exchange-like functional with a known margin."""

    def __init__(self, slope: float) -> None:
        super().__init__()
        self.slope = slope

    def forward(self, rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down, **_):
        rho = rho_up + rho_down
        square = (grad_rho_up + grad_rho_down).pow(2).sum(dim=-1)
        return SimpleNamespace(
            xc_energy_density=-self.slope * square / rho.pow(4.0 / 3.0) + 0.0 * (tau_up + tau_down)
        )


class OfVonWeizsaecker(torch.nn.Module):
    """``h(n, k)``, a gradient functional; ``k = |grad n|^2 / 8n`` is tau of one orbital."""

    @staticmethod
    def h(rho: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
        x = kappa / rho.pow(5.0 / 3.0)
        return -rho.pow(4.0 / 3.0) * (1.0 + 0.05 * x.pow(2) / (1.0 + 0.1 * x.pow(2)))

    def forward(self, rho_up, rho_down, grad_rho_up, grad_rho_down, tau_up, tau_down, **_):
        rho = rho_up + rho_down
        kappa = (grad_rho_up + grad_rho_down).pow(2).sum(dim=-1) / (8.0 * rho)
        return SimpleNamespace(xc_energy_density=self.h(rho, kappa) + 0.0 * (tau_up + tau_down))


def random_model(seed: int, size: float) -> BoundedMetaGGA:
    torch.manual_seed(seed)
    model = BoundedMetaGGA().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(size * torch.randn_like(parameter))
    return model


def random_orbitals(seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Values and gradients of four orbitals per spin at a point.

    The first carries the density and its gradient, along x; the others vanish there and
    have equal gradients along x, y and z, the isotropic case the margin assumes.
    """

    draw = torch.rand(2, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    spins = []
    for density, slope, pauli in draw.tolist():
        density = 0.02 + 0.2 * density
        value = torch.zeros(4, dtype=torch.float64)
        gradient = torch.zeros(4, 3, dtype=torch.float64)
        value[0] = density**0.5
        gradient[0, 0] = 9.0 * slope * density ** (4.0 / 3.0) / (2.0 * density**0.5)
        gradient[1, 0] = gradient[2, 1] = gradient[3, 2] = (1.8 * pauli * density ** (5.0 / 3.0)) ** 0.5
        spins.append((value, gradient))
    return spins


def densities(spins, coefficients: torch.Tensor, direction: torch.Tensor) -> dict[str, torch.Tensor]:
    """Grid variables after ``grad psi_i -> grad psi_i + c_i q``."""

    inputs = {"quadrature_weights": torch.ones(1, dtype=torch.float64)}
    for k, (name, (value, gradient)) in enumerate(zip(("up", "down"), spins)):
        moved = gradient + coefficients[4 * k : 4 * k + 4, None] * direction
        inputs[f"rho_{name}"] = value.pow(2).sum()[None]
        inputs[f"grad_rho_{name}"] = (2.0 * value[:, None] * moved).sum(dim=0)[None]
        inputs[f"tau_{name}"] = 0.5 * moved.pow(2).sum()[None]
    return inputs


class Margin(unittest.TestCase):
    def test_matches_explicit_orbitals(self) -> None:
        """Against the full second derivative with respect to all ripple amplitudes."""

        for seed in range(6):
            model, spins = random_model(seed, 0.4), random_orbitals(seed)
            lowest = []
            for axis in range(2):
                direction = torch.zeros(3, dtype=torch.float64)
                direction[axis] = 1.0

                def energy(c: torch.Tensor) -> torch.Tensor:
                    x = densities(spins, c, direction)
                    return (x["tau_up"] + x["tau_down"] + model(**x).xc_energy_density).sum()

                zero = torch.zeros(8, dtype=torch.float64)
                hessian = torch.autograd.functional.hessian(energy, zero)
                lowest.append(float(torch.linalg.eigvalsh(hessian)[0]))
            found = stability_margin(model, densities(spins, zero, direction))
            self.assertAlmostEqual(float(found), min(lowest), places=10)

    def test_known_gradient_functional(self) -> None:
        """Along and across the gradient K is 1 - 8 slope n^{-1/3}; it changes sign with n."""

        points = closed_shell_probes(200)
        rho = points["rho_up"] + points["rho_down"]
        expected = 1.0 - 8.0 * 0.05 * rho.pow(-1.0 / 3.0)
        found = stability_margin(GradientSquared(0.05), points)
        self.assertLess(float((found - expected).abs().max()), 1.0e-10)
        self.assertTrue(bool((found < 0.0).any()) and bool((found > 0.0).any()))

    def test_two_electrons_with_a_gradient_functional(self) -> None:
        """1 + h' and 1 + h' + 2 k h'', primes for k: the published conditions.

        Hypotheses (33) and (34) of Anantharaman and Cances (arXiv:0809.5139) for a
        minimum of the energy of two electrons.  A gradient functional does not know
        whether tau belongs to one orbital, so any closed-shell density will do.
        """

        points = closed_shell_probes(400)
        rho = points["rho_up"] + points["rho_down"]
        kappa = (points["grad_rho_up"] + points["grad_rho_down"]).pow(2).sum(dim=1) / (8.0 * rho)
        kappa.requires_grad_()
        (first,) = torch.autograd.grad(OfVonWeizsaecker.h(rho, kappa).sum(), kappa, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), kappa)
        across, along = 1.0 + first.detach(), 1.0 + first.detach() + 2.0 * kappa.detach() * second
        expected = torch.minimum(across, along).clamp(max=1.0)
        found = stability_margin(OfVonWeizsaecker(), points)
        self.assertLess(float((found - expected).abs().max()), 1.0e-9)
        self.assertTrue(bool((along < across - 0.01).any()) and bool((along > across + 0.01).any()))

    def test_ripples_belong_to_their_eigenvalues(self) -> None:
        """The energy along each ripple, by differences, has the stated second derivative."""

        model, points = random_model(3, 0.3), polarized_probes(300)
        found = ripples(model, points)
        for k in range(10):
            q, t, share = found.directions[:, k], found.changes[:, k], found.shares[:, k]
            scale = [2.0 * (6.0 * PI**2 * points[f"rho_{s}"]) ** (1.0 / 3.0) * points[f"rho_{s}"]
                     for s in ("up", "down")]
            size = torch.stack([scale[0], scale[0] ** 1.25, scale[1], scale[1] ** 1.25], dim=1)
            step = 1.0e-4 / (t.abs() / size).amax(dim=1).clamp_min(1.0)
            energies = []
            for sign in (1.0, 0.0, -1.0):
                e, c = sign * step, share.sqrt()
                moved = {
                    **points,
                    "grad_rho_up": points["grad_rho_up"] + (e * t[:, 0])[:, None] * q,
                    "grad_rho_down": points["grad_rho_down"] + (e * t[:, 2])[:, None] * q,
                    # the second-order part of tau, half of the squared amplitude
                    "tau_up": points["tau_up"] + e * t[:, 1] + 0.5 * (e * c[:, 0]) ** 2,
                    "tau_down": points["tau_down"] + e * t[:, 3] + 0.5 * (e * c[:, 1]) ** 2,
                }
                with torch.no_grad():
                    energies.append(moved["tau_up"] + moved["tau_down"] + model(**moved).xc_energy_density)
            slope = (energies[0] - 2.0 * energies[1] + energies[2]) / step.pow(2)
            error = (slope - found.values[:, k]).abs() / (1.0 + found.values[:, k].abs())
            self.assertLess(float(error.median()), 1.0e-3)

    def test_empty_spin_channel(self) -> None:
        points = polarized_probes(50)
        for key in ("rho_down", "grad_rho_down", "tau_down"):
            points[key] = torch.zeros_like(points[key])
        found = stability_margin(random_model(1, 0.2), points)
        self.assertTrue(bool(torch.isfinite(found).all()))
        self.assertLessEqual(float(found.max()), 1.0)

    def test_vanishing_gradient(self) -> None:
        """At a bond midpoint: the limit of small gradients, not an undefined derivative."""

        model, points = random_model(1, 0.2), closed_shell_probes(50)
        margins = []
        for size in (0.0, 1.0e-3):
            for spin in ("up", "down"):
                rho = points[f"rho_{spin}"]
                pauli = points[f"tau_{spin}"] - points[f"grad_rho_{spin}"].pow(2).sum(dim=1) / (8.0 * rho)
                gradient = torch.zeros_like(points[f"grad_rho_{spin}"])
                gradient[:, 0] = size * 2.0 * (6.0 * PI**2 * rho) ** (1.0 / 3.0) * rho
                points[f"grad_rho_{spin}"] = gradient
                points[f"tau_{spin}"] = pauli + gradient.pow(2).sum(dim=1) / (8.0 * rho)
            margins.append(stability_margin(model, points))
        self.assertTrue(bool(torch.isfinite(margins[0]).all()))
        self.assertLess(float((margins[0] - margins[1]).abs().max()), 1.0e-2)

    def test_leaves_the_model_trainable(self) -> None:
        model = random_model(0, 0.1)
        stability_margin(model, closed_shell_probes(20))
        self.assertTrue(all(p.requires_grad and p.grad is None for p in model.parameters()))

    @unittest.skipUnless(HAVE_PYSCF, "PySCF is required")
    def test_r2scan_is_stable_on_its_own_densities(self) -> None:
        from pyscf import dft, gto

        from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

        for geometry, charge in (("Li 0 0 0; Li 0 0 2.673", 0), ("Li 0 0 0", -1),
                                 ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0)):
            mol = gto.M(atom=geometry, basis="def2-svp", charge=charge, verbose=0)
            mf = dft.RKS(mol, xc="r2scan")
            mf.grids.level = 1
            mf.kernel()
            inputs = pyscf_mgga_grid_inputs(mol, mf.grids, mf.make_rdm1())
            keys = [f"{kind}_{spin}" for kind in ("rho", "grad_rho", "tau") for spin in ("up", "down")]
            points = {key: inputs[key].double() for key in (*keys, "quadrature_weights")}
            dense = points["rho_up"] > 1.0e-5
            points = {key: value[dense] for key, value in points.items()}
            self.assertGreater(float(stability_margin(BoundedMetaGGA().double(), points).min()), 0.6)


if __name__ == "__main__":
    unittest.main()
