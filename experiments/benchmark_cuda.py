"""Correctness and cost of the production functional on a CUDA device.

Three measurements, all on real B3LYP densities and PySCF grids:

1. **Correctness.**  E_xc and v_rho on CUDA against CPU, both in float64, and
   float32 against float64 on CUDA.  The first must agree to rounding; the
   second says whether single precision is usable at all.
2. **Cost.**  Wall time of one forward pass and of one forward pass plus the
   functional derivative (what an SCF iteration needs), and peak device
   memory, for every nonlocal mode and lambda head, across molecules and grid
   levels -- the scaling with the number of grid points.
3. **A real SCF.**  make_acha_uks with the model on the device: total time per
   SCF cycle and the part spent in the XC evaluation.

Usage:
    PYTHONPATH=src python experiments/benchmark_cuda.py --output work/cuda_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from attn_dft import SemilocalACFunctional, grid_functional_derivatives
from attn_dft.pyscf_interface import pyscf_mgga_grid_inputs

MOLECULES = {
    "H2O": "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
    "N2": "N 0 0 0; N 0 0 1.0977",
    "benzene": ("C 0 1.397 0; C 1.2098 0.6985 0; C 1.2098 -0.6985 0; C 0 -1.397 0; "
                "C -1.2098 -0.6985 0; C -1.2098 0.6985 0; H 0 2.481 0; H 2.1486 1.2405 0; "
                "H 2.1486 -1.2405 0; H 0 -2.481 0; H -2.1486 -1.2405 0; H -2.1486 1.2405 0"),
}
CONFIGS = {
    "local": dict(nonlocal_mode="local", lambda_nodes=0),
    "attf": dict(nonlocal_mode="attf", lambda_nodes=0),
    "density": dict(nonlocal_mode="density", lambda_nodes=0),
    "attf+lambda-transformer": dict(nonlocal_mode="attf", lambda_nodes=8, lambda_head="transformer"),
    "attf+lambda-mlp": dict(nonlocal_mode="attf", lambda_nodes=8, lambda_head="mlp"),
}
FIELDS = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
          "grid_positions", "quadrature_weights")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--molecules", nargs="+", default=list(MOLECULES))
    parser.add_argument("--grid-levels", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--dtypes", nargs="+", default=["float64", "float32"])
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--scf-molecule", default="H2O")
    parser.add_argument("--skip-scf", action="store_true")
    parser.add_argument("--skip-correctness", action="store_true",
                        help="for a CPU baseline, where CUDA-vs-CPU is meaningless")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--output", type=Path, default=Path("work/cuda_benchmark.json"))
    return parser.parse_args()


def density(name, level, basis):
    from pyscf import dft, gto

    mol = gto.M(atom=MOLECULES[name], basis=basis, verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "b3lyp"
    mf.grids.level = level
    mf.kernel()
    grid = pyscf_mgga_grid_inputs(mol, mf.grids, mf.make_rdm1())
    inputs = {key: grid[key] for key in FIELDS}
    inputs["atom_positions"] = torch.as_tensor(mol.atom_coords().copy(), dtype=torch.float64)
    inputs["atomic_numbers"] = torch.as_tensor(mol.atom_charges().copy(), dtype=torch.long)
    return mol, inputs


def model_for(config, args, seed=0):
    torch.manual_seed(seed)
    model = SemilocalACFunctional(hidden_dim=args.hidden_dim, num_layers=args.num_layers,
                                  use_dispersion=True, **CONFIGS[config]).double()
    # Off the zero initialization, so every block computes something.
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator,
                                              dtype=torch.float64))
    return model.eval()


def to(inputs, device, dtype):
    return {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
            for key, value in inputs.items()}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(function, device, repeats):
    function()                                   # warm-up: kernels, allocator
    synchronize(device)
    samples = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        function()
        synchronize(device)
        samples.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return min(samples), peak


def correctness(args, device, record):
    _, inputs = density("N2", 3, args.basis)
    rows = []
    for config in args.configs:
        cpu_model = model_for(config, args)
        cpu = grid_functional_derivatives(cpu_model, **inputs)
        dev_model = model_for(config, args).to(device)
        dev = grid_functional_derivatives(dev_model, **to(inputs, device, torch.float64))
        single_model = model_for(config, args).to(device=device, dtype=torch.float32)
        single = grid_functional_derivatives(single_model, **to(inputs, device, torch.float32))
        e_cpu = float(cpu.total_xc_energy)
        row = {
            "config": config,
            "E_xc_cpu": e_cpu,
            "cuda64_minus_cpu64_Eh": float(dev.total_xc_energy) - e_cpu,
            "cuda64_v_rho_max_rel": float((dev.v_rho_up.cpu() - cpu.v_rho_up).abs().max()
                                          / cpu.v_rho_up.abs().max()),
            "cuda32_minus_cpu64_mEh": 1000.0 * (float(single.total_xc_energy) - e_cpu),
            "cuda32_v_rho_max_rel": float((single.v_rho_up.double().cpu() - cpu.v_rho_up).abs().max()
                                          / cpu.v_rho_up.abs().max()),
        }
        rows.append(row)
        print(f"  {config:24s} CUDA64-CPU64 {row['cuda64_minus_cpu64_Eh']:+.2e} Eh "
              f"(v_rho {row['cuda64_v_rho_max_rel']:.1e})   CUDA32-CPU64 "
              f"{row['cuda32_minus_cpu64_mEh']:+.3f} mEh (v_rho {row['cuda32_v_rho_max_rel']:.1e})",
              flush=True)
    record["correctness_N2_level3"] = rows


def cost(args, device, record):
    rows = []
    for name in args.molecules:
        for level in args.grid_levels:
            _, inputs = density(name, level, args.basis)
            n_grid = int(inputs["rho_up"].numel())
            for dtype_name in args.dtypes:
                dtype = torch.float64 if dtype_name == "float64" else torch.float32
                data = to(inputs, device, dtype)
                for config in args.configs:
                    model = model_for(config, args).to(device=device, dtype=dtype)
                    try:
                        with torch.no_grad():
                            forward, peak_forward = timed(lambda: model(**data), device, args.repeats)
                        derivative, peak_derivative = timed(
                            lambda: grid_functional_derivatives(model, **data), device, args.repeats)
                        status = "ok"
                    except torch.cuda.OutOfMemoryError:
                        forward = derivative = peak_forward = peak_derivative = None
                        status = "out of memory"
                        torch.cuda.empty_cache()
                    rows.append({"molecule": name, "grid_level": level, "n_grid": n_grid,
                                 "dtype": dtype_name, "config": config, "status": status,
                                 "forward_s": forward, "forward_plus_vxc_s": derivative,
                                 "peak_forward_MiB": peak_forward,
                                 "peak_vxc_MiB": peak_derivative})
                    if status == "ok":
                        print(f"  {name:8s} L{level} N={n_grid:7d} {dtype_name:7s} {config:24s} "
                              f"fwd {1000 * forward:8.1f} ms   fwd+vxc {1000 * derivative:8.1f} ms   "
                              f"peak {peak_derivative or 0:8.0f} MiB", flush=True)
                    else:
                        print(f"  {name:8s} L{level} N={n_grid:7d} {dtype_name:7s} {config:24s} {status}",
                              flush=True)
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
    record["cost"] = rows


def scf(args, device, record):
    import attn_dft.pyscf_interface as interface
    from pyscf import gto

    mol = gto.M(atom=MOLECULES[args.scf_molecule], basis=args.basis, verbose=0)
    out = {}
    for config in ("attf", "attf+lambda-transformer"):
        model = model_for(config, args).to(device)
        spent = {"xc": 0.0, "calls": 0}
        original = interface.evaluate_acha_xc_on_pyscf_grid

        def counted(*a, **k):
            start = time.perf_counter()
            result = original(*a, **k)
            synchronize(device)
            spent["xc"] += time.perf_counter() - start
            spent["calls"] += 1
            return result

        interface.evaluate_acha_xc_on_pyscf_grid = counted
        try:
            mf = interface.make_acha_uks(mol, model, grid_level=3, conv_tol=1e-8, max_cycle=100,
                                         device=device)
            start = time.perf_counter()
            energy = mf.kernel()
            total = time.perf_counter() - start
        finally:
            interface.evaluate_acha_xc_on_pyscf_grid = original
        out[config] = {"converged": bool(mf.converged), "energy": float(energy),
                       "cycles": spent["calls"], "total_s": total, "xc_s": spent["xc"],
                       "xc_fraction": spent["xc"] / total if total else None}
        print(f"  SCF {args.scf_molecule} {config:24s} converged={mf.converged} "
              f"E={energy:.8f}  {spent['calls']} XC calls  total {total:.1f} s  "
              f"XC {spent['xc']:.1f} s ({100 * spent['xc'] / total:.0f}%)", flush=True)
    record["scf"] = out


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.set_default_dtype(torch.float64)
    record = {"torch": torch.__version__, "python": platform.python_version(),
              "device": str(device), "hidden_dim": args.hidden_dim, "num_layers": args.num_layers,
              "basis": args.basis}
    if device.type == "cuda":
        record["gpu"] = torch.cuda.get_device_name(device)
        record["cuda"] = torch.version.cuda
    print(f"# {record}", flush=True)
    if args.threads:
        torch.set_num_threads(args.threads)
        record["cpu_threads"] = args.threads
    if not args.skip_correctness:
        print("# 1. correctness", flush=True)
        correctness(args, device, record)
    print("# 2. cost", flush=True)
    cost(args, device, record)
    if not args.skip_scf:
        print("# 3. SCF", flush=True)
        scf(args, device, record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2))
    print(f"saved,{args.output}")


if __name__ == "__main__":
    main()
