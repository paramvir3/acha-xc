"""Numbers quoted for the default functional, bounded-mgga, in docs/methods.tex.

1. residuals of the exact conditions, over random parameters;
2. conditions that are not imposed: T_c >= 0, fractional charge and spin;
3. the high-density limit of correlation, with the older architectures for comparison;
4. the exact (Hartree-Fock) exchange energy density against the upper wall U(s);
5. how far random and trained parameters move the functional, and the float32 error;
6. where r2SCAN itself lies below the strong-coupling floor.

With --scf it prints instead, for each model and each of 24 atoms, ions and small
molecules, the lowest v_tau at the r2SCAN density next to r2SCAN's own, the electrons
where rapid oscillations of the orbitals lower the energy (attn_dft.stability), whether
the self-consistent calculation converges, how much that lowers the energy below its value
at the r2SCAN density (kcal/mol), and its energy in float32 against float64.
One to two minutes per model.  --noise SIZE runs three random parameter sets instead,
with noise N(0, SIZE) on every weight.

Random parameters: the network initialized with seed 0, plus N(0, 1) noise on
every weight (seeds 1-10; 1-100 for T_c).  Trained models can be added with
--checkpoint.  About a minute on a laptop.

Usage: PYTHONPATH=src python experiments/check_bounded_mgga.py [--checkpoint stage1.pt ...]
           [--scf [--basis def2-svp] [--noise 0.3]]
"""

import argparse
import copy
import math

import numpy as np
import torch
from pyscf import dft, gto, scf
from scipy.optimize import brentq

from attn_dft.bounded_mgga import LIEB_OXFORD_PER_SPIN, BoundedMetaGGA, bathtub_upper_bound
from attn_dft.checkpoints import build_model, load_model
from attn_dft.constants import HARTREE_TO_KCAL_PER_MOL
from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.pyscf_interface import make_acha_uks, pyscf_mgga_grid_inputs
from attn_dft.radial_hole import semilocal_invariants
from attn_dft.sce import sce_energy_density
from attn_dft.stability import stability_margin
from attn_dft.stages import (
    hydrogenic_one_electron_density,
    two_electron_singlet_density,
    uniform_gas_cell,
)
from attn_dft.vxc import grid_functional_derivatives

torch.set_default_dtype(torch.float64)
SPINS = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down")
KEYS = SPINS + ("quadrature_weights",)
SLATER = 0.75 * (6 / math.pi) ** (1 / 3)
TAU_UNIFORM = 0.3 * (6 * math.pi**2) ** (2 / 3)
SYSTEMS = {
    "He": ("He 0 0 0", 0, 0), "H-": ("H 0 0 0", -1, 0), "H2": ("H 0 0 0; H 0 0 0.7414", 0, 0),
    "N": ("N 0 0 0", 0, 3), "Ne": ("Ne 0 0 0", 0, 0), "Ar": ("Ar 0 0 0", 0, 0),
    "N2": ("N 0 0 0; N 0 0 1.0977", 0, 0), "O2": ("O 0 0 0; O 0 0 1.2075", 0, 2),
    "F2": ("F 0 0 0; F 0 0 1.4119", 0, 0),
    "H2O": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0, 0),
}
#: Self-consistent runs: open shells above all, since a sparse spin channel is the hard
#: case.  The second half are the alkali-like tails, where r2SCAN's own v_tau is lowest,
#: and the diffuse ones.
SCF_SYSTEMS = {
    "He": SYSTEMS["He"], "Ne": SYSTEMS["Ne"], "H2O": SYSTEMS["H2O"], "O2": SYSTEMS["O2"],
    "H": ("H 0 0 0", 0, 1), "Li": ("Li 0 0 0", 0, 1), "Be+": ("Be 0 0 0", 1, 1), "B": ("B 0 0 0", 0, 1),
    "C": ("C 0 0 0", 0, 2), "N": SYSTEMS["N"], "O": ("O 0 0 0", 0, 2), "F": ("F 0 0 0", 0, 1),
    "Na": ("Na 0 0 0", 0, 1), "P": ("P 0 0 0", 0, 3), "LiH": ("Li 0 0 0; H 0 0 1.595", 0, 0),
    "CH3": ("C 0 0 0; H 0 1.079 0; H 0.9344 -0.5395 0; H -0.9344 -0.5395 0", 0, 1),
    "Mg+": ("Mg 0 0 0", 1, 1), "K": ("K 0 0 0", 0, 1), "Ca+": ("Ca 0 0 0", 1, 1),
    "Be*": ("Be 0 0 0", 0, 2), "BeH": ("Be 0 0 0; H 0 0 1.343", 0, 1),
    "Li2": ("Li 0 0 0; Li 0 0 2.673", 0, 0), "H-": SYSTEMS["H-"], "Li-": ("Li 0 0 0", -1, 0),
}


def randomized(base, seed, size=1.0):
    model = copy.deepcopy(base)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(size * torch.randn_like(p))
    return model


def channel(n, s, alpha, direction):
    """Spin density, gradient and tau with the given reduced variables."""
    grad = direction * (2 * (6 * math.pi**2 * n) ** (1 / 3) * n * s)[:, None]
    return n, grad, grad.pow(2).sum(-1) / (8 * n) + alpha * TAU_UNIFORM * n ** (5 / 3)


def random_points(seed, count=4000):
    g = torch.Generator().manual_seed(seed)
    parts = []
    for _ in range(2):
        n, s, a = (torch.rand(count, generator=g) for _ in range(3))
        d = torch.randn(count, 3, generator=g)
        parts.append(channel(10 ** (5 * n - 3), 3 * s, 3.5 * a, d / d.norm(dim=-1, keepdim=True)))
    values = [parts[spin][k] for k in range(3) for spin in range(2)]
    return dict(zip(KEYS, values + [torch.ones(count)]))


def scaled(inp, gamma):
    """n_gamma(r) = gamma^3 n(gamma r), on the correspondingly moved grid."""
    power = {"rho": 3, "grad": 4, "tau": 5, "quadrature": -3}
    return {k: v * gamma ** power[k.split("_")[0]] for k, v in inp.items()}


def swapped(inp):
    return {k.replace("up", "tmp").replace("down", "up").replace("tmp", "down"): v for k, v in inp.items()}


def one_spin(inp, spin):
    """The spin-unpolarized density 2 n_spin."""
    return {k: inp[k.replace("up", spin).replace("down", spin)] for k in KEYS}


def integral(inp, density):
    return float((inp["quadrature_weights"] * density).sum())


def correlation_energy(model, inp):
    return 1e3 * integral(inp, model(**inp).correlation_energy_density)


def kinetic_correlation(model, inp, h=1e-4):
    """T_c = -E_c + dE_c[n_gamma]/dgamma at gamma = 1, mEh."""
    up, down = (correlation_energy(model, scaled(inp, 1 + d)) for d in (h, -h))
    return -correlation_energy(model, inp) + (up - down) / (2 * h)


def conditions(models):
    worst = {}

    def note(name, value, pick=max):
        worst[name] = pick(worst.get(name, float(value)), float(value))

    points = [random_points(seed) for seed in range(3)]
    for seed in range(3):
        empty = random_points(seed + 10)
        for key in ("rho_down", "grad_rho_down", "tau_down"):
            empty[key] = torch.zeros_like(empty[key])
        points.append(empty)
    joined = {k: torch.cat((points[0][k], points[1][k])) for k in KEYS}
    for untrained, model in models:
        for rs in (0.01, 1.0, 100.0):
            for zeta in (0.0, 0.5, 1.0):
                n = 3 / (4 * math.pi * rs**3)
                inp = uniform_gas_cell(n * (1 + zeta) / 2, n * (1 - zeta) / 2, n_side=2)
                exact = spin_lda_xc_energy_density(inp["rho_up"], inp["rho_down"])
                got = model(**{k: inp[k] for k in KEYS}).xc_energy_density
                note("uniform gas against LSDA, rel.", ((got - exact) / exact).abs().max())
        for z in (0.5, 1.0, 10.0):
            inp = {k: v for k, v in hydrogenic_one_electron_density(z, n_radial=200).items() if k in KEYS}
            out = model(**inp)
            note("one electron, (E_x + 5Z/16)/Z, Eh", integral(inp, out.exchange_energy_density) / z + 5 / 16)
            note("one electron, |E_c|, Eh", integral(inp, out.correlation_energy_density.abs()))
        inp = {k: v for k, v in two_electron_singlet_density(27 / 16, n_radial=200).items() if k in KEYS}
        note("two-electron singlet, largest F", model(**inp).exchange_enhancement.max())
        for inp in points:
            out = model(**inp)
            exc, ex = out.xc_energy_density, out.exchange_energy_density
            note("spin swap, rel.", ((model(**swapped(inp)).xc_energy_density - exc) / exc).abs().max())
            for gamma in (1e-2, 7.0, 1e3):
                other = model(**scaled(inp, gamma)).exchange_energy_density / gamma**4
                note("uniform scaling of exchange, rel.", ((other - ex) / ex).abs().max())
            halves = 0.5 * sum(model(**one_spin(inp, s)).exchange_energy_density for s in ("up", "down"))
            note("spin scaling of exchange, rel.", ((halves - ex) / ex).abs().max())
            invariants = semilocal_invariants(*(inp[k] for k in SPINS))
            wall = bathtub_upper_bound(torch.stack((invariants["s_up"], invariants["s_down"])))
            occupied = torch.stack((inp["rho_up"], inp["rho_down"])) > 0
            note("smallest F", out.exchange_enhancement[occupied].min(), min)
            note("largest F", out.exchange_enhancement[occupied].max())
            note("largest F/U", (out.exchange_enhancement / wall)[occupied].max())
            ec, anchor = out.correlation_energy_density, out.anchor_correlation_energy_density
            note("largest e_c", ec.max())
            note("smallest e_c/e_c^r2SCAN", (ec / anchor)[anchor < 0].min(), min)
            note("largest e_c/e_c^r2SCAN", (ec / anchor)[anchor < 0].max())
            floor = torch.minimum(sce_energy_density(inp["rho_up"] + inp["rho_down"]), ex + anchor)
            note("smallest (e_xc - floor)/|floor|", ((exc - floor) / floor.abs()).min(), min)
        both = float(model(**joined).xc_energy)
        apart = sum(float(model(**p).xc_energy) for p in points[:2])
        note("size consistency, rel.", abs((both - apart) / both))
        if untrained:
            continue
        direction = torch.tensor([[1.0, 0.0, 0.0]])
        change = []
        for s in (1e-2, 1e-3):   # alpha - 1 = -s^2, as in a slowly varying density
            n, grad, tau = channel(torch.tensor([0.2]), torch.tensor([s]), torch.tensor([1 - s * s]), direction)
            out = model(n, n, grad, grad, tau, tau, torch.ones(1))
            change.append((abs(float(out.exchange_energy_density - out.anchor_exchange_energy_density)),
                           abs(float(out.correlation_energy_density - out.anchor_correlation_energy_density))))
        for part, large, small in zip(("exchange", "correlation"), *change):
            note(f"order in s of the learned change, {part}", math.log10(large / small), min)
    print("Exact conditions: worst case over all models")
    for name, value in worst.items():
        print(f"  {name:46s} {value:.4g}")


def wall_at(s):
    """The exact upper wall, stable at large s: y = a X solves y cosh y - sinh y = (3 pi / 2) a^3."""
    if s < 1e-6:
        return (2 / 9) * (4.5 * math.pi) ** (2 / 3)
    a = 2 * s
    if a < 12:
        y = brentq(lambda y: y * math.cosh(y) - math.sinh(y) - 1.5 * math.pi * a**3, 1e-12, 60)
        return (4 / 9) * (math.cosh(y) - 1) / a**2
    y = brentq(lambda y: y + math.log(y - 1) - math.log(3 * math.pi * a**3), 1.001, 200)
    return (4 / 9) * 1.5 * math.pi * a / (y - 1)


def exact_enhancement(name):
    """Compare F_exact = e_x/e_x^Slater, per spin in the hole gauge, with U(s) at every grid point.

    Two density thresholds: below about 1e-7 a Gaussian tail decays with the wrong
    exponent, and s, U and F_exact then describe the basis set, not the system.
    """
    geometry, charge, spin = SYSTEMS[name]
    basis = "aug-cc-pvqz" if name in ("He", "H-", "H2") else "def2-tzvp"
    mol = gto.M(atom=geometry, charge=charge, spin=spin, basis=basis, verbose=0)
    mf = scf.UHF(mol).run()
    grids = dft.gen_grid.Grids(mol)
    grids.level = 1
    grids.build()
    ao = dft.numint.eval_ao(mol, grids.coords, deriv=1)
    knots = np.concatenate([np.linspace(0, 6, 601), np.geomspace(6.01, 1e6, 900)])
    walls = np.array([wall_at(s) for s in knots])
    total = above_wall = above_cap = 0.0
    ratio = {1e-6: 0.0, 1e-10: 0.0}
    low = math.inf
    for c, occupation in zip(mf.mo_coeff, mf.mo_occ):
        c = c[:, occupation > 0]
        phi = ao[0] @ c
        n = (phi**2).sum(1)
        gradient = np.linalg.norm([2 * ((ao[k] @ c) * phi).sum(1) for k in (1, 2, 3)], axis=0)
        energy = np.zeros_like(n)
        for i in range(0, len(n), 400):
            block = slice(i, i + 400)
            v = c.T @ mol.intor("int1e_grids", grids=grids.coords[block]) @ c
            energy[block] = -0.5 * np.einsum("gi,gij,gj->g", phi[block], v, phi[block])
        keep = n > 1e-10
        n, gradient, energy, weights = n[keep], gradient[keep], energy[keep], grids.weights[keep]
        f = -energy / (SLATER * n ** (4 / 3))
        u = np.interp(gradient / (2 * (6 * math.pi**2 * n) ** (1 / 3) * n), knots, walls)
        energy = weights * energy
        total += energy.sum()
        above_wall += energy[f > u].sum()
        above_cap += energy[f > LIEB_OXFORD_PER_SPIN].sum()
        ratio = {cut: max(value, (f / u)[n > cut].max()) for cut, value in ratio.items()}
        low = min(low, f.min())
    print(f"  {name:4s} E_x {total:9.4f}  largest F/U {ratio[1e-6]:.3f} ({ratio[1e-10]:.3f} with the far tail)  smallest F {low:.3f}  "
          f"share of E_x where F > U {abs(100 * above_wall / total):.2f} %, where F > 1.758 {100 * above_cap / total:.2f} %")


def hydrogen_enhancement(r):
    """F_exact/U of the exact hydrogen 1s density: s = 1/k_F and e_x = -n v/2, v the 1s potential."""
    n = math.exp(-2 * r) / math.pi
    v = (1 - math.exp(-2 * r) * (1 + r)) / r
    return 0.5 * v / (SLATER * n ** (1 / 3)) / wall_at((6 * math.pi**2 * n) ** (-1 / 3))


def hartree_fock_inputs(name, level=3):
    geometry, charge, spin = SYSTEMS[name]
    mol = gto.M(atom=geometry, charge=charge, spin=spin, basis="aug-cc-pvtz", verbose=0)
    mf = scf.UHF(mol).run()
    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    inp = pyscf_mgga_grid_inputs(mol, grids, np.asarray(mf.make_rdm1()))
    return {k: inp[k] for k in KEYS}, inp["grid_positions"]


def lowest_v_tau(model, inp):
    potential = grid_functional_derivatives(model, **inp)
    v_tau = torch.stack((potential.v_tau_up, potential.v_tau_down))
    return float(v_tau[torch.stack((inp["rho_up"], inp["rho_down"])) > 1e-9].min())


def unstable_electrons(model, inp):
    electrons = inp["quadrature_weights"] * (inp["rho_up"] + inp["rho_down"])
    return float(electrons[stability_margin(model, inp) < 0.0].sum())


def self_consistent(model, base, basis):
    """Self-consistent runs of one model.

    v_tau adds to the kinetic energy operator, -1/2 div (1 + v_tau) grad.  Where
    1 + v_tau < 0 the kinetic energy changes sign and nothing bounds the orbital
    energies from below.
    """

    for name, (atom, charge, spin) in SCF_SYSTEMS.items():
        mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0)
        reference = dft.UKS(mol, xc="r2scan")
        reference.grids.level = 3
        reference.kernel()
        inp = pyscf_mgga_grid_inputs(mol, reference.grids, reference.make_rdm1())
        inp.pop("ao")
        energies = []
        line = f"  {name:4s} lowest v_tau {lowest_v_tau(model, inp):6.2f}, r2SCAN's {lowest_v_tau(base, inp):6.2f}"
        unstable = [unstable_electrons(m, {k: inp[k] for k in KEYS}) for m in (model, base)]
        line += " | unstable electrons {:.0e}, r2SCAN's {:.0e}".format(*unstable)
        for dtype in (torch.float64, torch.float32):
            cycles = []
            mf = make_acha_uks(mol, copy.deepcopy(model).to(dtype), grid_level=3)
            mf.callback = lambda _: cycles.append(1)
            fixed = mf.energy_tot(reference.make_rdm1())
            try:
                energies.append(mf.kernel())
                done = mf.converged
            except (np.linalg.LinAlgError, ValueError):    # a collapse can overflow
                done = False
            line += f" | {str(dtype)[6:]}: " + (f"{len(cycles):2d} cycles" if done else "no convergence")
            if done and dtype == torch.float64:
                line += f", relaxation {HARTREE_TO_KCAL_PER_MOL * (energies[0] - fixed):+.2f} kcal/mol"
            if not done:
                break
        if len(energies) == 2 and done:
            line += f", E(float32) - E(float64) {1e6 * (energies[1] - energies[0]):+.2f} uEh"
        print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", nargs="*", default=[], help="trained bounded-mgga checkpoints to include")
    parser.add_argument("--scf", action="store_true", help="self-consistent runs only")
    parser.add_argument("--basis", default="def2-svp", help="basis of the self-consistent runs")
    parser.add_argument("--noise", type=float, help="with --scf: size of the noise of three random parameter sets")
    args = parser.parse_args()

    torch.manual_seed(0)
    base = BoundedMetaGGA()
    trained = [load_model(path)[0].double() for path in args.checkpoint]
    if args.scf:
        models = [("r2SCAN", base)] * (not trained) + list(zip(args.checkpoint, trained))
        if args.noise is not None:
            models = [(f"noise {args.noise}, seed {seed}", randomized(base, seed, args.noise)) for seed in (1, 2, 3)]
        for label, model in models:
            print(f"Self-consistent runs, {args.basis}, {label}")
            self_consistent(model, base, args.basis)
        return
    draws = [randomized(base, seed) for seed in range(1, 11)]
    conditions([(True, base)] + [(False, m) for m in draws + trained])

    densities, positions = {}, {}
    for name in SYSTEMS:
        densities[name], positions[name] = hartree_fock_inputs(name)

    print("\nT_c = -E_c + dE_c[n_gamma]/dgamma, mEh (not imposed)")
    for label, model in [("r2SCAN", base)] + list(zip(args.checkpoint, trained)):
        values = {name: kinetic_correlation(model, inp) for name, inp in densities.items()}
        print(f"  {label}: " + "  ".join(f"{k} {v:.1f}" for k, v in values.items()))
    for name in ("He", "H-"):
        values = [kinetic_correlation(randomized(base, seed), densities[name]) for seed in range(1, 101)]
        print(f"  {name}: negative for {sum(v < 0 for v in values)} of 100 random draws, smallest {min(values):.1f}")

    print("\nFractional charge and spin of H, exact values -5f^2/16 and -5/16 Eh")
    one = {k: v for k, v in hydrogenic_one_electron_density(1.0, n_radial=200).items() if k in KEYS}
    errors = []
    for f in np.linspace(0.01, 1.0, 100):
        inp = {k: (v if k == "quadrature_weights" else f * v) for k, v in one.items()}
        errors.append((1e3 * (float(base(**inp).xc_energy) + 5 * f * f / 16), f))
    print("  fractional charge: largest error {:.1f} mEh at f = {:.2f}".format(*min(errors)))
    half = {k: 0.5 * one[k.replace("down", "up")] if k in SPINS else one[k] for k in KEYS}
    for label, model in [("r2SCAN", base)] + list(zip(args.checkpoint, trained)):
        out = model(**half)
        print(f"  half of each spin, {label}: error {1e3 * (float(out.xc_energy) + 5 / 16):.1f} mEh "
              f"(E_x {integral(half, out.exchange_energy_density):.4f} Eh)")

    print("\nE_c[n_gamma] of He, mEh, gamma = 1, 10, 1e2, 1e3, 1e4")
    gammas = (1.0, 10.0, 1e2, 1e3, 1e4)
    for label, model in ([("r2SCAN", base)] + [(f"random {i}", m) for i, m in enumerate(draws, 1)]
                         + list(zip(args.checkpoint, trained))):
        print(f"  {label:22s}" + " ".join(f"{correlation_energy(model, scaled(densities['He'], g)):8.1f}" for g in gammas))
    exchange_only = build_model({"architecture": "hole", "exchange_only": True}).double()
    for architecture in ("semilocal-ac", "hole"):
        model, row = build_model({"architecture": architecture}).double(), []
        for g in gammas:
            inp = dict(scaled(densities["He"], g), grid_positions=positions["He"] / g)
            row.append(1e3 * float(model(**inp).total_xc_energy - exchange_only(**inp).total_xc_energy))
        print(f"  {architecture + ', untrained':22s}" + " ".join(f"{v:8.1f}" for v in row))

    print("\nHow far ten random draws move the energies of Ne, Eh")
    inp = densities["Ne"]
    moves = []
    for model in draws:
        out = model(**inp)
        moves.append((integral(inp, out.exchange_energy_density - out.anchor_exchange_energy_density),
                      integral(inp, out.correlation_energy_density - out.anchor_correlation_energy_density)))
    for part, values in zip(("E_x", "E_c"), zip(*moves)):
        print(f"  {part}: {min(values):+.2f} to {max(values):+.2f}")

    print("\nRange of F/F_r2SCAN and e_c/e_c^r2SCAN over the densities (points with more than 1e-8 electrons)")
    for label, model in list(zip(args.checkpoint, trained)):
        ratios = [[], []]
        for inp in densities.values():
            out, held = model(**inp), inp["quadrature_weights"] * torch.stack((inp["rho_up"], inp["rho_down"]))
            ratios[0].append((out.exchange_enhancement / base(**inp).exchange_enhancement)[held > 1e-8])
            keep = (held.sum(0) > 1e-8) & (out.anchor_correlation_energy_density < -1e-12)
            ratios[1].append((out.correlation_energy_density / out.anchor_correlation_energy_density)[keep])
        ends = [(float(torch.cat(r).min()), float(torch.cat(r).max())) for r in ratios]
        print("  {}: {:.3f} to {:.3f}, {:.3f} to {:.3f}".format(label, *ends[0], *ends[1]))

    print("\nr2SCAN below the floor w_inf: share of 200000 random points by r_s, and of E_xc on the densities")
    generator = torch.Generator().manual_seed(0)
    for low, high in ((1, 10), (10, 100), (100, 1000)):
        rs = low * (high / low) ** torch.rand(200000, generator=generator)
        zeta = 2 * torch.rand(200000, generator=generator) - 1
        n, spins = 3 / (4 * math.pi * rs**3), []
        for sign in (1, -1):
            d = torch.randn(200000, 3, generator=generator)
            spins.append(channel(n * (1 + sign * zeta) / 2, 3 * torch.rand(200000, generator=generator),
                                 3.5 * torch.rand(200000, generator=generator), d / d.norm(dim=-1, keepdim=True)))
        inp = dict(zip(KEYS, [spins[spin][k] for k in range(3) for spin in range(2)] + [torch.ones(200000)]))
        below = base(**inp).xc_energy_density < sce_energy_density(inp["rho_up"] + inp["rho_down"])
        print(f"  r_s {low}-{high}: {100 * float(below.double().mean()):.2f} %")
    share = 0.0
    for inp in densities.values():
        out, n = base(**inp), inp["rho_up"] + inp["rho_down"]
        below = (out.xc_energy_density < sce_energy_density(n)) & (n > 1e-10)
        share = max(share, float((inp["quadrature_weights"] * out.xc_energy_density)[below].sum() / out.xc_energy))
    print(f"  largest share of E_xc: {share:.1e}")

    print("\nLargest |E_xc(float32) - E_xc(float64)| over the densities, mEh")
    for label, group in (("r2SCAN", [base]), ("random", draws), ("trained", trained)):
        worst = 0.0
        for model in group:
            single = copy.deepcopy(model).float()
            for inp in densities.values():
                density = single(**{k: v.float() for k, v in inp.items()}).xc_energy_density.double()
                worst = max(worst, 1e3 * abs(integral(inp, density - model(**inp).xc_energy_density)))
        if group:
            print(f"  {label}: {worst:.4f}")

    print("\nExact exchange enhancement (Hartree-Fock, hole gauge) against the upper wall, "
          "n_sigma > 1e-6 (> 1e-10)")
    for name in SYSTEMS:
        exact_enhancement(name)
    print("  exact hydrogen density, F/U at r = 0, 2, 8, 20 bohr: "
          + ", ".join(f"{hydrogen_enhancement(r):.3f}" for r in (1e-4, 2, 8, 20)))


if __name__ == "__main__":
    main()
