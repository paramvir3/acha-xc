# Cost per grid point of the functionals against libxc PBE, SCAN and r2SCAN on the
# same grid, and an H2O SCF of the untrained default functional through
# make_acha_uks, in float64 and float32, against PBE and libxc's r2SCAN, which it
# should reproduce.
# Single-thread numbers: set OMP_NUM_THREADS=1.
# Usage: PYTHONPATH=src python experiments/benchmark_libxc.py
import time, numpy as np, torch
from pyscf import gto, dft, lib
from pyscf.dft import libxc
from attn_dft.checkpoints import build_model
from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs, make_acha_uks
from attn_dft.vxc import grid_functional_derivatives
torch.set_default_dtype(torch.float64)
print(f"torch threads {torch.get_num_threads()}, pyscf threads {lib.num_threads()}")
mol = gto.M(atom="N 0 0 0; N 0 0 1.098", basis="def2-svp", verbose=0)
mf = dft.UKS(mol); mf.xc = "pbe"; mf.grids.level = 3; mf.grids.prune = None; mf.kernel()
inp = pyscf_mgga_grid_inputs(mol, mf.grids, mf.make_rdm1())
kw = {k: v for k, v in inp.items() if k != "ao"}
kw["atom_positions"] = torch.as_tensor(mol.atom_coords()); kw["atomic_numbers"] = torch.as_tensor(mol.atom_charges()).long()
N = kw["rho_up"].numel(); print(f"N2/def2-SVP level 3 unpruned: {N} points")
ru, rd = kw["rho_up"].numpy(), kw["rho_down"].numpy(); gu, gd = kw["grad_rho_up"].numpy(), kw["grad_rho_down"].numpy()
tu, td = kw["tau_up"].numpy(), kw["tau_down"].numpy(); z = np.zeros(N)
def best(f, k=3):
    ts = []
    for _ in range(k):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)
rg = np.stack([np.vstack([ru, gu.T]), np.vstack([rd, gd.T])])
rm = np.stack([np.vstack([ru, gu.T, z, tu]), np.vstack([rd, gd.T, z, td])])
t_pbe = best(lambda: libxc.eval_xc("PBE,PBE", rg, spin=1, deriv=1))
t_scan = best(lambda: libxc.eval_xc("SCAN,SCAN", rm, spin=1, deriv=1))
t_r2 = best(lambda: libxc.eval_xc("MGGA_X_R2SCAN,MGGA_C_R2SCAN", rm, spin=1, deriv=1))
print(f"libxc e+v, us/pt: PBE {1e6*t_pbe/N:.3f}   SCAN {1e6*t_scan/N:.3f}   r2SCAN {1e6*t_r2/N:.3f}")
CASES = [("bounded-mgga", "local", torch.float64, 7), ("bounded-mgga", "local", torch.float32, 7),
         ("semilocal-ac", "local", torch.float64, 2), ("semilocal-ac", "attf", torch.float64, 2)]
for name, mode, dtype, repeats in CASES:
    model = build_model({"architecture": name, "nonlocal_mode": mode}).to(dtype).eval()
    data = {k: v.to(dtype) if v.is_floating_point() else v for k, v in kw.items()}
    with torch.no_grad():
        t_f = best(lambda: model(**data), k=repeats)
    t_fb = best(lambda: grid_functional_derivatives(model, **data), k=repeats)
    print(f"{name} {mode:5s} {str(dtype)[6:]} (default size): fwd {1e6*t_f/N:6.2f} us/pt   fwd+v_xc {1e6*t_fb/N:6.2f} us/pt   "
          f"ratio to PBE {t_fb/t_pbe:5.1f}x, to SCAN {t_fb/t_scan:5.1f}x, to r2SCAN {t_fb/t_r2:5.1f}x")
# SCF: H2O / def2-SVP, untrained default model, package adapter defaults (level 3, pruned grid, w>0 filter)
h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
def reference(xc):
    ref = dft.UKS(h2o); ref.xc = xc; ref.grids.level = 3
    return ref
runs = {"PBE": reference("pbe"), "r2SCAN": reference("r2scan"),
        "ACHA": make_acha_uks(h2o, build_model({}).double()),
        "ACHA32": make_acha_uks(h2o, build_model({}).float())}
energies, seconds = {}, {}
for name, mean_field in runs.items():
    t0 = time.perf_counter(); energies[name] = mean_field.kernel(); seconds[name] = time.perf_counter() - t0
    print(f"H2O SCF {name:6s}: E={energies[name]:.8f} converged={mean_field.converged} "
          f"cycles={getattr(mean_field, 'cycles', None)} time={seconds[name]:.2f}s")
print(f"ACHA against libxc r2SCAN: {energies['ACHA'] - energies['r2SCAN']:+.1e} Eh, "
      f"{seconds['ACHA'] / seconds['r2SCAN']:.1f}x the time; {seconds['ACHA'] / seconds['PBE']:.1f}x PBE")
print(f"ACHA in float32 against float64: {energies['ACHA32'] - energies['ACHA']:+.1e} Eh, "
      f"{seconds['ACHA32'] / seconds['ACHA']:.2f}x the time")
