"""r2SCAN in PyTorch, and the bounded r2SCAN-anchored production functional.

The exact conditions are checked for random parameter draws, because the claim
is that they hold for every parameter value, not only for the untrained model.
"""

from __future__ import annotations

import copy
import math
import unittest

import torch

from attn_dft import r2scan
from attn_dft.bounded_mgga import (
    LIEB_OXFORD_PER_SPIN,
    BoundedMetaGGA,
    bathtub_upper_bound,
)
from attn_dft.checkpoints import build_model, checkpoint_payload, load_model, model_config
from attn_dft.energy import lda_correlation_per_particle_pw92
from attn_dft.radial_hole import semilocal_invariants
from attn_dft.sce import sce_energy_density
from attn_dft.stages import (
    hydrogenic_one_electron_density,
    two_electron_singlet_density,
    uniform_gas_cell,
)

try:
    from pyscf import gto
    from pyscf.dft import libxc

    from attn_dft.pyscf_interface import make_acha_uks
except ImportError:  # pragma: no cover
    libxc = None

KEYS = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down")


def random_points(n=4000, seed=0, dtype=torch.float64, empty_down=False, exact_zeros=True):
    """Random spin-resolved meta-GGA inputs with tau >= tau_W.

    ``exact_zeros`` sets s = 0 on 200 points and alpha = 0 on 200 others.
    """

    g = torch.Generator().manual_seed(seed)

    def channel():
        rho = 10 ** (torch.rand(n, generator=g, dtype=torch.float64) * 5 - 3)
        s = torch.rand(n, generator=g, dtype=torch.float64) * 3
        a = torch.rand(n, generator=g, dtype=torch.float64) * 3.5
        if exact_zeros:
            s[:200] = 0.0
            a[200:400] = 0.0
        kf = (6 * math.pi**2 * rho) ** (1 / 3)
        d = torch.randn(n, 3, generator=g, dtype=torch.float64)
        grad = d / d.norm(dim=-1, keepdim=True) * (2 * kf * rho * s)[:, None]
        tau = (2 * kf * rho * s) ** 2 / (8 * rho) + a * 0.3 * (6 * math.pi**2) ** (2 / 3) * rho ** (5 / 3)
        return rho, grad, tau

    ru, gu, tu = channel()
    rd, gd, td = channel()
    if empty_down:
        rd, gd, td = torch.zeros_like(rd), torch.zeros_like(gd), torch.zeros_like(td)
    out = dict(rho_up=ru, rho_down=rd, grad_rho_up=gu, grad_rho_down=gd, tau_up=tu, tau_down=td,
               quadrature_weights=torch.ones(n, dtype=torch.float64))
    return {k: v.to(dtype) for k, v in out.items()}


def r2scan_parts(inp):
    inv = semilocal_invariants(*(inp[k] for k in KEYS))
    ex = sum(r2scan.POLARIZED_SLATER * inp[k].clamp(min=0).pow(4 / 3)
             * r2scan.exchange_enhancement(inv[f"s_{o}"], inv[f"alpha_{o}"])
             for k, o in (("rho_up", "up"), ("rho_down", "down")))
    ec = (inp["rho_up"] + inp["rho_down"]) * r2scan.correlation_per_particle(
        inv["rs"], inv["zeta"], inv["s"], inv["alpha"])
    return ex, ec


def libxc_parts(inp, deriv=0):
    import numpy as np

    def arr(sig):
        a = np.zeros((6, inp["rho_up"].shape[0]))
        a[0] = inp[f"rho_{sig}"].numpy()
        a[1:4] = inp[f"grad_rho_{sig}"].numpy().T
        a[5] = inp[f"tau_{sig}"].numpy()
        return a

    pair = (arr("up"), arr("down"))
    n = pair[0][0] + pair[1][0]
    return [libxc.eval_xc(code, pair, spin=1, deriv=deriv) for code in
            ("MGGA_X_R2SCAN", "MGGA_C_R2SCAN")], n


def randomized(model, seed, sigma=1.0):
    m = copy.deepcopy(model)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(sigma * torch.randn_like(p))
    return m


def models(dtype=torch.float64, draws=3):
    torch.manual_seed(0)
    base = BoundedMetaGGA().to(dtype)
    return [base] + [randomized(base, seed) for seed in range(1, draws + 1)]


def tail(n, decay, alpha):
    """One spin of density ``n``, with ``|grad n| = decay * n`` and ``alpha``."""

    grad = torch.zeros(len(n), 3, dtype=n.dtype)
    grad[:, 0] = decay * n
    return n, grad, decay**2 * n / 8 + alpha * 0.3 * (6 * math.pi**2) ** (2 / 3) * n ** (5 / 3)


def potential(model, up, down, learned=False):
    """Derivatives of the energy, or of its learned part, in the order of ``KEYS``."""

    variables = [v.clone().requires_grad_(True) for pair in zip(up, down) for v in pair]
    out = model(*variables, torch.ones_like(up[0]))
    energy = out.xc_energy_density
    if learned:
        energy = energy - out.anchor_exchange_energy_density - out.anchor_correlation_energy_density
    return torch.autograd.grad(energy.sum(), variables)


@unittest.skipIf(libxc is None, "pyscf not installed")
class R2SCANMatchesLibxc(unittest.TestCase):
    def test_energy(self):
        for empty in (False, True):
            inp = random_points(empty_down=empty)
            (x, c), n = libxc_parts(inp)
            ex, ec = r2scan_parts(inp)
            # where a spin channel is empty libxc's energy per particle is off
            # by about 1e-11/n (its density threshold); compare where n >= 0.1
            keep = torch.as_tensor(n >= 0.1) if empty else torch.ones_like(ex, dtype=torch.bool)
            rtol = 1e-9 if empty else 1e-11
            torch.testing.assert_close(ex[keep], torch.as_tensor(x[0] * n)[keep], rtol=rtol, atol=1e-13)
            torch.testing.assert_close(ec[keep], torch.as_tensor(c[0] * n)[keep], rtol=1e-9, atol=1e-12)

    def test_potential(self):
        # alpha = 0 exactly is the edge libxc clamps (sigma <= 8 rho tau),
        # where its derivative is one-sided
        inp = random_points(n=2000, seed=3, exact_zeros=False)
        variables = [inp[k].clone().requires_grad_(True) for k in KEYS]
        parts = r2scan_parts(dict(zip(KEYS, variables)))
        ref, _ = libxc_parts(inp, deriv=1)
        for energy, (_, (vrho, vsigma, _, vtau), *_) in zip(parts, ref):
            grads = torch.autograd.grad(energy.sum(), variables, retain_graph=True)
            gu, gd = inp["grad_rho_up"].numpy(), inp["grad_rho_down"].numpy()
            expected = [vrho[:, 0], vrho[:, 1],
                        2 * vsigma[:, 0, None] * gu + vsigma[:, 1, None] * gd,
                        2 * vsigma[:, 2, None] * gd + vsigma[:, 1, None] * gu,
                        vtau[:, 0], vtau[:, 1]]
            for got, want in zip(grads, expected):
                want = torch.as_tensor(want)
                self.assertLess(float((got - want).abs().max() / want.abs().max()), 1e-10)


@unittest.skipIf(libxc is None, "pyscf not installed")
class UntrainedMatrixMatchesPySCF(unittest.TestCase):
    def test_one_orbital_channels(self):
        """alpha = 0 up to rounding: the derivative must not depend on its sign.

        A clamp dropped d alpha/d tau at the points where rounding made alpha
        negative.  Energies and occupied levels were right, and the virtual
        levels of He and H2 were 0.01 to 0.03 Eh too low.
        """

        from pyscf import dft, gto

        from attn_dft.pyscf_interface import evaluate_acha_xc_on_pyscf_grid

        torch.manual_seed(0)
        model = BoundedMetaGGA().double()
        for atom, spin in (("He 0 0 0", 0), ("H 0 0 0; H 0 0 0.74", 0), ("Li 0 0 0", 1)):
            mol = gto.M(atom=atom, spin=spin, basis="def2-svp", verbose=0)
            mf = dft.UKS(mol, xc="r2scan")
            mf.grids.level = 1
            mf.kernel()
            dm = mf.make_rdm1()
            _, energy, matrix = mf._numint.nr_uks(mol, mf.grids, "r2scan", dm)
            ours = evaluate_acha_xc_on_pyscf_grid(mol, mf.grids, dm, model)
            self.assertLess(abs(ours[0] - energy), 1e-9, atom)
            # libxc's r2SCAN is zero below n = 1e-11, which Li notices at 5e-9
            self.assertLess(float(abs(ours[1] - matrix).max()), 1e-7, atom)


class R2SCANLimits(unittest.TestCase):
    def test_uniform_gas_and_one_electron(self):
        rs = torch.logspace(-2, 2, 50, dtype=torch.float64)
        for zeta in (0.0, 0.4, -0.9, 1.0):
            z = torch.full_like(rs, zeta)
            got = r2scan.correlation_per_particle(rs, z, torch.zeros_like(rs), torch.ones_like(rs))
            n = 3.0 / (4.0 * math.pi * rs**3)
            want = lda_correlation_per_particle_pw92(0.5 * n * (1 + z), 0.5 * n * (1 - z))
            torch.testing.assert_close(got, want, rtol=1e-11, atol=0)
        s = torch.linspace(0, 5, 50, dtype=torch.float64)
        zero = r2scan.correlation_per_particle(torch.ones_like(s), torch.ones_like(s), s, torch.zeros_like(s))
        self.assertEqual(float(zero.abs().max()), 0.0)
        # r2SCAN's published f_x coefficients sum to 1e-12 at alpha = 1, not 0
        one = torch.ones(1, dtype=torch.float64)
        self.assertAlmostEqual(float(r2scan.exchange_enhancement(0.0 * one, one)), 1.0, delta=1e-12)

    def test_exchange_bound_and_float32(self):
        inp = random_points()
        inv = semilocal_invariants(*(inp[k] for k in KEYS))
        f = r2scan.exchange_enhancement(inv["s_up"], inv["alpha_up"])
        self.assertGreater(float(f.min()), 0.0)
        self.assertLessEqual(float(f.max()), r2scan.H0X)
        e64 = sum(r2scan_parts(inp))
        e32 = sum(r2scan_parts(random_points(dtype=torch.float32)))
        self.assertLess(float(((e32.double() - e64).abs() / e64.abs()).max()), 2e-5)


class Untrained(unittest.TestCase):
    def test_is_r2scan(self):
        model = BoundedMetaGGA().double()
        for empty in (False, True):
            inp = random_points(empty_down=empty)
            out = model(**inp)
            ex, ec = r2scan_parts(inp)
            torch.testing.assert_close(out.exchange_energy_density, ex, rtol=1e-14, atol=1e-16)
            torch.testing.assert_close(out.correlation_energy_density, ec, rtol=1e-13, atol=1e-16)

    def test_default_build_and_checkpoint(self):
        model = build_model(model_config({}))
        self.assertIsInstance(model, BoundedMetaGGA)
        model = randomized(model.double(), 4, 0.1)
        rebuilt, _ = load_model(checkpoint_payload(model, model_config({})))
        inp = random_points(n=300)
        torch.testing.assert_close(rebuilt(**inp).xc_energy, model(**inp).xc_energy)

    def test_parameters_of_version_1_are_refused(self):
        """They have the right shapes, but were trained on other inputs."""

        payload = checkpoint_payload(BoundedMetaGGA(), model_config({}))
        payload["state_dict"]._metadata[""]["version"] = 1
        with self.assertRaisesRegex(RuntimeError, "run Stage 1 again"):
            load_model(payload)


class ExactConditionsForRandomParameters(unittest.TestCase):
    def test_uniform_gas(self):
        for model in models():
            for up, down in ((0.3, 0.3), (0.5, 0.05), (2.0, 0.0), (1e-4, 3e-5)):
                inp = uniform_gas_cell(up, down)
                out = model(**inp)
                ex, ec = r2scan_parts(inp)
                torch.testing.assert_close(out.xc_energy_density, ex + ec, rtol=1e-13, atol=0)

    def test_one_and_two_electron(self):
        for model in models():
            one = hydrogenic_one_electron_density(1.0)
            out = model(**one)
            self.assertLess(float(out.correlation_energy_density.abs().max()), 1e-14)
            torch.testing.assert_close(out.exchange_energy_density, out.anchor_exchange_energy_density)
            two = two_electron_singlet_density(27 / 16)
            out = model(**two)
            torch.testing.assert_close(out.exchange_energy_density, out.anchor_exchange_energy_density)
            self.assertLessEqual(float(out.exchange_enhancement.max()), r2scan.H0X)

    def test_bounds(self):
        for model in models():
            for empty in (False, True):
                inp = random_points(empty_down=empty)
                out = model(**inp)
                inv = semilocal_invariants(*(inp[k] for k in KEYS))
                f = out.exchange_enhancement
                upper = torch.minimum(bathtub_upper_bound(torch.stack((inv["s_up"], inv["s_down"]))),
                                      torch.tensor(LIEB_OXFORD_PER_SPIN, dtype=f.dtype))
                self.assertGreater(float(f.min()), 0.0)
                self.assertTrue(bool((f <= upper).all()))
                ec, anchor = out.correlation_energy_density, out.anchor_correlation_energy_density
                self.assertLessEqual(float(ec.max()), 0.0)
                d = model.deviation_scale
                inside = (ec >= math.exp(d) * anchor * (1 + 1e-12)) & (ec <= math.exp(-d) * anchor * (1 - 1e-12))
                self.assertTrue(bool(inside[anchor < 0].all()))
                floor = torch.minimum(sce_energy_density(inp["rho_up"] + inp["rho_down"]),
                                      out.exchange_energy_density + anchor)
                self.assertTrue(bool((out.xc_energy_density >= floor - 1e-14 * floor.abs()).all()))

    def test_spin_swap(self):
        for model in models():
            inp = random_points(n=500)
            swapped = dict(inp, rho_up=inp["rho_down"], rho_down=inp["rho_up"],
                           grad_rho_up=inp["grad_rho_down"], grad_rho_down=inp["grad_rho_up"],
                           tau_up=inp["tau_down"], tau_down=inp["tau_up"])
            torch.testing.assert_close(model(**swapped).xc_energy, model(**inp).xc_energy,
                                       rtol=1e-13, atol=0)

    def test_gradient_expansion_is_untouched(self):
        # the learned exchange shift vanishes as s^4 for alpha = 1
        for model in models()[1:]:
            changes = []
            for s in (1e-2, 1e-3):
                n = torch.full((1,), 0.2, dtype=torch.float64)
                kf = (6 * math.pi**2 * n) ** (1 / 3)
                grad = torch.zeros(1, 3, dtype=torch.float64)
                grad[:, 0] = 2 * kf * n * s
                tau = grad[:, 0] ** 2 / (8 * n) + 0.3 * (6 * math.pi**2) ** (2 / 3) * n ** (5 / 3)
                out = model(rho_up=n, rho_down=n, grad_rho_up=grad, grad_rho_down=grad, tau_up=tau,
                            tau_down=tau, quadrature_weights=torch.ones(1, dtype=torch.float64))
                changes.append(float((out.exchange_energy_density - out.anchor_exchange_energy_density).abs()))
            self.assertLess(changes[1], 2e-4 * changes[0] + 1e-30)

    def test_scaling(self):
        base = hydrogenic_one_electron_density(1.0)
        two = two_electron_singlet_density(27 / 16)
        # a spin-polarized many-orbital-like density: mix alpha away from zero
        dens = dict(two, tau_up=3 * two["tau_up"], tau_down=1.5 * two["tau_down"], rho_down=0.6 * two["rho_down"],
                    grad_rho_down=0.6 * two["grad_rho_down"])

        def scaled(inp, gamma):
            return dict(inp, rho_up=gamma**3 * inp["rho_up"], rho_down=gamma**3 * inp["rho_down"],
                        grad_rho_up=gamma**4 * inp["grad_rho_up"], grad_rho_down=gamma**4 * inp["grad_rho_down"],
                        tau_up=gamma**5 * inp["tau_up"], tau_down=gamma**5 * inp["tau_down"],
                        quadrature_weights=inp["quadrature_weights"] / gamma**3)

        for model in models():
            w = dens["quadrature_weights"]
            out = model(**dens)
            ex = float((w * out.exchange_energy_density).sum())
            previous = None
            for gamma in (1.0, 10.0, 1e2, 1e3, 1e4):
                out = model(**scaled(dens, gamma))
                wg = w / gamma**3
                self.assertAlmostEqual(float((wg * out.exchange_energy_density).sum()), gamma * ex,
                                       delta=1e-11 * gamma * abs(ex))
                ec = float((wg * out.correlation_energy_density).sum())
                anchor = float((wg * out.anchor_correlation_energy_density).sum())
                self.assertTrue(math.exp(-1) * anchor >= ec >= math.exp(1) * anchor)
                if previous is not None and gamma >= 1e3:
                    self.assertLess(abs(ec - previous), 0.05 * abs(ec))
                previous = ec
            # T_c = -E_c + dE_c[n_gamma]/dgamma at gamma = 1 is non-negative
            h = 1e-4
            e = [float((w / g**3 * model(**scaled(dens, g)).correlation_energy_density).sum())
                 for g in (1 - h, 1.0, 1 + h)]
            self.assertGreaterEqual(-e[1] + (e[2] - e[0]) / (2 * h), 0.0)
        del base


class PotentialInTails(unittest.TestCase):
    """``v_tau`` adds to the kinetic energy operator, and must not make it negative.

    In the first version it grew without limit where a spin density vanishes.
    Li and Be+, whose minority spin is the 1s electron alone, then collapsed.
    """

    def test_a_vanishing_spin_density(self):
        """The other spin is a valence density, so that correlation is not small."""

        n = 10.0 ** torch.arange(-6, -25, -3, dtype=torch.float64)
        majority = tail(torch.full_like(n, 1e-3), 1.3, 0.02)
        for model in models(draws=5)[1:]:
            for alpha in (0.0, 1e-6, 0.5):
                _, v_rho, _, v_grad, _, v_tau = potential(model, majority, tail(n, 3.0, alpha), learned=True)
                self.assertLess(float(v_rho.abs().max()), 1.0)
                self.assertLess(3.0 * float(v_grad.norm(dim=-1).max()), 1.0)
                self.assertLess(9.0 * float(v_tau.abs().max()), 4.0)

    def test_learned_v_tau_vanishes_in_a_tail(self):
        n = 10.0 ** torch.arange(-6, -25, -3, dtype=torch.float64)
        for model in models(draws=5)[1:]:
            v_tau = potential(model, tail(n, 2.0, 0.5), tail(n, 2.0, 0.5), learned=True)[4].abs()
            self.assertLess(float(v_tau.max()), 0.05)
            self.assertLess(float(v_tau[2:].max()), 1e-6)

    def test_correlation_returns_to_r2scan_in_a_tail(self):
        """r2SCAN's own v_tau is far below zero outside the core of an alkali atom.

        The learned factor, here at its maximum e, would multiply it.
        """

        n = 10.0 ** torch.linspace(-1, -12, 111, dtype=torch.float64)
        anchor, largest = BoundedMetaGGA().double(), BoundedMetaGGA().double()
        with torch.no_grad():
            largest.correlation_network[-1].bias.fill_(10.0)
        lowest = [float(potential(m, tail(n, 1.2, 0.0), tail(1e-6 * n**1.5, 4.0, 0.0))[5].min())
                  for m in (anchor, largest)]
        self.assertLess(lowest[0], -0.5)
        self.assertGreater(lowest[1], lowest[0] - 0.05)

    @unittest.skipIf(libxc is None, "pyscf not installed")
    def test_li_and_be_cation_converge(self):
        for symbol, charge in (("Li", 0), ("Be", 1)):
            mol = gto.M(atom=f"{symbol} 0 0 0", charge=charge, spin=1, basis="def2-svp", verbose=0)
            for seed in (1, 2):
                model, energies = randomized(BoundedMetaGGA(), seed, 0.3), []
                for dtype in (torch.float64, torch.float32):
                    mf = make_acha_uks(mol, model.to(dtype), grid_level=1)
                    energies.append(mf.kernel())
                    self.assertTrue(mf.converged, (symbol, seed, dtype))
                self.assertLess(abs(energies[1] - energies[0]), 1e-5)


class Precision(unittest.TestCase):
    def test_float32_and_finite_potentials(self):
        for model in models(draws=2):
            for empty in (False, True):
                inp64 = random_points(empty_down=empty)
                e64 = model(**inp64).xc_energy_density
                m32 = copy.deepcopy(model).float()
                inp32 = random_points(dtype=torch.float32, empty_down=empty)
                variables = {k: inp32[k].clone().requires_grad_(True) for k in KEYS}
                out = m32(**dict(inp32, **variables))
                rel = ((out.xc_energy_density.double() - e64).abs() / e64.abs()).max()
                self.assertLess(float(rel), 1e-4)
                grads = torch.autograd.grad(out.xc_energy, list(variables.values()))
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

    def test_vacuum_and_edges_are_finite(self):
        for dtype in (torch.float64, torch.float32):
            for model in models(dtype, draws=1):
                n = torch.tensor([0.0, 1e-35, 7e-31, 0.3, 0.3], dtype=dtype)
                inp = dict(rho_up=n, rho_down=n.flip(0) * 0 + n * torch.tensor([0, 1, 1, 0, 1], dtype=dtype),
                           grad_rho_up=torch.zeros(5, 3, dtype=dtype), grad_rho_down=torch.zeros(5, 3, dtype=dtype),
                           tau_up=0.3 * (6 * math.pi**2) ** (2 / 3) * n ** (5 / 3), quadrature_weights=torch.ones(5, dtype=dtype))
                inp["tau_down"] = inp["tau_up"] * (inp["rho_down"] > 0)
                variables = {k: inp[k].clone().requires_grad_(True) for k in KEYS}
                out = model(**dict(inp, **variables))
                self.assertTrue(bool(torch.isfinite(out.xc_energy_density).all()))
                self.assertEqual(float(out.xc_energy_density[0]), 0.0)
                grads = torch.autograd.grad(out.xc_energy, list(variables.values()))
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

    def test_a_negative_spin_density_counts_as_zero(self):
        """A noisy density matrix makes a spin density slightly negative in a tail.

        The total was then smaller than the other spin density, and the potential
        was nan: Li stopped if its starting density matrix had errors of 1e-9.
        """

        pairs = [(1.12e-26, -1.05e-26), (-2.0e-18, 2.1e-18), (3.0e-12, -2.9e-12),
                 (-1.0e-9, 1.0e-6), (1.0e-6, -1.0e-9), (-1.0e-9, -2.0e-9)]
        for dtype in (torch.float64, torch.float32):
            up, down = torch.tensor(pairs, dtype=dtype).T
            x = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype)
            inp = dict(rho_up=up, rho_down=down, grad_rho_up=2.0 * up[:, None] * x,
                       grad_rho_down=2.5 * down[:, None] * x, tau_up=0.6 * up, tau_down=0.9 * down,
                       quadrature_weights=torch.ones(len(pairs), dtype=dtype))
            for model in models(dtype, draws=2):
                results = []
                for source in (inp, dict(inp, rho_up=up.clamp(min=0.0), rho_down=down.clamp(min=0.0))):
                    variables = {k: source[k].clone().requires_grad_(True) for k in KEYS}
                    out = model(**dict(source, **variables))
                    results.append((out.xc_energy_density,
                                    *torch.autograd.grad(out.xc_energy, list(variables.values()))))
                for negative, zero in zip(*results):
                    self.assertTrue(bool(torch.isfinite(negative).all()))
                    self.assertTrue(torch.equal(negative, zero))    # the derivative as well


if __name__ == "__main__":
    unittest.main()
