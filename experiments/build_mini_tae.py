"""Build a small atomization-energy dataset with CCSD(T) references.

TAE25 is unreachable offline, so the references are computed here:
CCSD(T)/cc-pVDZ total energies for a set of small closed-shell molecules and
for every constituent atom, giving atomization energies

    TAE = sum_A E(A) - E(molecule)   > 0.

Densities and grids come from a PBE parent (the production builder defaults
to B3LYP).  The spin-resolved Hartree potential is stored only with
--with-hartree, since no default model reads it.  Negative quadrature weights
are kept; before 2026-11 they were dropped, which biased these atomization
energies by up to +6 kcal/mol.  Note that CCSD(T)/cc-pVDZ atomization energies
lie 6-34 kcal/mol below the basis-set limit, so this set exercises the
pipeline but cannot rank functionals.  Small basis and small grid: this is a *test run*, meant to
exercise the architecture end to end, not to produce a benchmark number.

This is the dataset behind every three-paired-seed ablation reported in the
README and docs/methods.tex (seven reactions in training; H2O, N2 and C2H2
held out).  It was first built by an inline script in a working session and
is committed here so those numbers can be reproduced.  Records also carry the
charge, multiplicity and basis, so scripts/train_stage3_scf.py can rebuild
the molecules.

Usage:  PYTHONPATH=src python experiments/build_mini_tae.py OUTPUT.pt
"""
import sys, time, json
import numpy as np, torch
from pyscf import gto, dft, cc, scf
from pyscf.dft import numint
sys.path.insert(0, "src")
from attn_dft.hartree import hartree_potential_from_pyscf

torch.set_default_dtype(torch.float64)
BASIS, GRID = "cc-pvdz", 3
WITH_HARTREE = "--with-hartree" in sys.argv[2:]   # costly, and read by no default model

# geometries in Angstrom, near-equilibrium
MOLS = {
    "H2":  ("H 0 0 0; H 0 0 0.741", 0),
    "LiH": ("Li 0 0 0; H 0 0 1.596", 0),
    "HF":  ("H 0 0 0; F 0 0 0.917", 0),
    "H2O": ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 0),
    "NH3": ("N 0 0 0.112; H 0 0.939 -0.271; H 0.813 -0.469 -0.271; H -0.813 -0.469 -0.271", 0),
    "CH4": ("C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629", 0),
    "N2":  ("N 0 0 0; N 0 0 1.098", 0),
    "CO":  ("C 0 0 0; O 0 0 1.128", 0),
    "F2":  ("F 0 0 0; F 0 0 1.412", 0),
    "C2H2":("C 0 0 0.601; C 0 0 -0.601; H 0 0 1.663; H 0 0 -1.663", 0),
}
ATOMS = {"H": 1, "Li": 1, "C": 2, "N": 3, "O": 2, "F": 1}   # spin = 2S

def ccsdt(atom, spin):
    mol = gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)
    mf = scf.UHF(mol).run()
    mycc = cc.UCCSD(mf).run()
    return float(mf.e_tot + mycc.e_corr + mycc.ccsd_t())

def record(atom, spin, name):
    mol = gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)
    mf = dft.UKS(mol); mf.xc = "pbe"; mf.grids.level = GRID; mf.kernel()
    dm = mf.make_rdm1(); g = mf.grids; keep = g.weights != 0   # keep negative weights
    coords, w = g.coords[keep], g.weights[keep]
    ao = numint.eval_ao(mol, coords, deriv=2)
    ru = numint.eval_rho(mol, ao, dm[0], xctype="MGGA", hermi=1)
    rd = numint.eval_rho(mol, ao, dm[1], xctype="MGGA", hermi=1)
    # base energy = everything except XC, on the parent density
    h1 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    dmt = dm[0] + dm[1]
    e1 = float(np.einsum("ij,ji->", h1, dmt))
    ej = 0.5 * float(np.einsum("ij,ji->", mf.get_j(mol, dmt), dmt))
    base = e1 + ej + float(mol.energy_nuc())
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64)
    return {
        "base_energy": torch.tensor(base), "rho_up": t(ru[0]), "rho_down": t(rd[0]),
        "grad_rho_up": t(ru[1:4].T), "grad_rho_down": t(rd[1:4].T),
        "tau_up": t(ru[5]), "tau_down": t(rd[5]),
        "grid_positions": t(coords), "quadrature_weights": t(w),
        "atom_positions": t(mol.atom_coords()),
        "atomic_numbers": torch.as_tensor(mol.atom_charges(), dtype=torch.long),
        "v_hartree": (hartree_potential_from_pyscf(mol, coords, dm, spin_resolved=True)
                      if WITH_HARTREE else None),
        "charge": 0,
        "multiplicity": spin + 1,
        "basis": BASIS,
    }

t0 = time.time()
mols, refs = {}, {}
for name, spin in ATOMS.items():
    e = ccsdt(f"{name} 0 0 0", spin); refs[name] = e
    mols[name] = record(f"{name} 0 0 0", spin, name)
    print(f"  atom {name:4s} CCSD(T)={e:14.8f}  N_grid={mols[name]['rho_up'].numel():6d}  {time.time()-t0:6.1f}s", flush=True)
for name, (atom, spin) in MOLS.items():
    e = ccsdt(atom, spin); refs[name] = e
    mols[name] = record(atom, spin, name)
    print(f"  mol  {name:4s} CCSD(T)={e:14.8f}  N_grid={mols[name]['rho_up'].numel():6d}  {time.time()-t0:6.1f}s", flush=True)

reactions = []
for name, (atom, spin) in MOLS.items():
    mol = gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)
    counts = {}
    for sym in mol.elements: counts[sym] = counts.get(sym, 0) + 1
    stoich = {name: -1.0}
    for sym, k in counts.items(): stoich[sym] = stoich.get(sym, 0.0) + float(k)
    tae = sum(k * refs[s] for s, k in counts.items()) - refs[name]
    reactions.append({"stoich": stoich, "reference_energy": torch.tensor(tae), "label": name})
    print(f"  TAE {name:5s} = {tae*627.5095:9.3f} kcal/mol", flush=True)

torch.save({"molecules": mols, "reactions": reactions}, sys.argv[1])
print(f"saved {sys.argv[1]}  ({len(mols)} species, {len(reactions)} reactions)  {time.time()-t0:.1f}s")