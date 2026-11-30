# Cost per grid point of SemilocalACFunctional against libxc PBE and SCAN on the
# same grid, and an H2O SCF through make_acha_uks against PBE.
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
print(f"libxc PBE  e+v: {1e6*t_pbe/N:8.3f} us/pt   libxc SCAN e+v: {1e6*t_scan/N:8.3f} us/pt")
for mode in ["local", "attf"]:
    model = build_model({"architecture": "semilocal-ac", "nonlocal_mode": mode}).double().eval()
    with torch.no_grad():
        t_f = best(lambda: model(**kw), k=2)
    t_fb = best(lambda: grid_functional_derivatives(model, **kw), k=2)
    print(f"semilocal-ac {mode:5s} (production size): fwd {1e6*t_f/N:8.2f} us/pt   fwd+v_xc {1e6*t_fb/N:8.2f} us/pt   "
          f"ratio to PBE {t_fb/t_pbe:7.0f}x, to SCAN {t_fb/t_scan:6.0f}x")
# SCF: H2O / def2-SVP, untrained production model, package adapter defaults (level 3, pruned grid, w>0 filter)
h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
ref = dft.UKS(h2o); ref.xc = "pbe"; ref.grids.level = 3
t0 = time.perf_counter(); e_pbe = ref.kernel(); t_ref = time.perf_counter() - t0
cyc_ref = getattr(ref, "cycles", None)
model = build_model({}).double()
acha = make_acha_uks(h2o, model)
t0 = time.perf_counter(); e_acha = acha.kernel(); t_acha = time.perf_counter() - t0
print(f"H2O SCF  PBE: E={e_pbe:.8f} converged={ref.converged} cycles={cyc_ref} time={t_ref:.1f}s")
print(f"H2O SCF ACHA: E={e_acha:.8f} converged={acha.converged} cycles={getattr(acha, 'cycles', None)} time={t_acha:.1f}s  ({t_acha/max(t_ref,1e-9):.0f}x PBE)")
