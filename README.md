# ACHA-XC

**Adiabatic-Connection Hole Attention Exchange-Correlation Functional**

A neural exchange-correlation functional that learns the coupling-constant-averaged
XC hole in **relative coordinates**, `h(r, u)`, expanded in a fixed unit-charge
radial basis with attention-driven per-point coefficients.

In that representation every exact condition becomes a **pointwise linear
constraint**, imposed by closed-form projections, and the integral over `u` is
analytic — no pair quadrature, no softened Coulomb kernel, no Hartree
subtraction. Cost is `O(N_grid · K)` with `K ≈ 12`.

This is a trainable functional core, not a trained production functional.
Accuracy claims require training on high-level reference data and held-out
self-consistent benchmarks.

## Exact conditions

Verified in `tests/test_radial_hole_v4.py` with **randomized parameters** —
these hold for any `θ`, not just at initialization.

| condition | residual |
| --- | --- |
| uniform-gas (LSDA) limit | `0` |
| size consistency, 50–5000 bohr | `≤ 2e-16 Eh` |
| hole charge `4π ∫ u² h du = -δ_σσ'` | `≤ 5e-12` |
| same-spin Pauli on-top `h(r,0) = -n_σ` | `≤ 2e-12` |
| coupling-averaged cusp ratio | `≤ 9e-15` |
| **pair-density positivity `g(r,u) ≥ 0`** | `≥ -3e-15` |
| **opposite-spin on-top `0 ≤ g(0) ≤ 1`** | satisfied |
| exchange uniform scaling `E_x[n_γ] = γ E_x[n]` | `≤ 1.4e-16` rel. |
| spin-label symmetry | `0` |
| local Lieb–Oxford `0 ≤ F_xc ≤ 2.215` | enforced (two-sided C¹ cap) |
| pair symmetry `P^{σσ'}(r,r') = P^{σ'σ}(r',r)` | exact by construction |

Cost, 200k grid points, forward + backward: **18.6 s**.

## Method

With `λ_σ = ℓ_σ / k_Fσ` and every basis function normalized to unit charge:

```text
hole charge     sum_k C_k                        = -delta_ss'
Pauli on-top    sum_k C_k b_k                    = -ell^3/(6 pi^2)
cusp ratio      sum_k C_k [b'_k - kappa lam b_k] = kappa n lam^4
energy          e_xc = 1/2 sum_s (n_s/lam_s)[C^ss.mu + chi_sbar C^{s sbar}.mu]
```

Coefficients are assembled as `C = C_prior + G(s,α) · Π₀[ΔC_θ]`, where
`Π₀ = I − Aᵀ(AAᵀ)⁻¹A` is the null-space projector — the neural term can never
break a sum rule. `C_prior` is built so its energy density is exactly
`e_x^Slater + n ε_c^PZ81`, which makes the uniform-gas limit an architectural
guarantee rather than a training outcome.

The one exact property not held by construction is the one-electron
cancellation `E_xc = -E_H`; a hole local in `u` cannot satisfy it. It is a
*trained* condition. After analytic pretraining alone:

| Z | LSDA | ACHA-XC | reduction |
| --- | --- | --- | --- |
| 1 | 22.14 mEh | 0.254 mEh | 87× |
| 2 | 59.30 mEh | 0.222 mEh | 268× |
| 4 | 139.91 mEh | 0.059 mEh | 2392× |

— with every constraint above still satisfied.

Against standard functionals on the hydrogen 1s density, evaluated on an
independent radial grid (exact = −5/16 Eh):

| functional | error |
| --- | --- |
| SCAN, TPSS | 0.00 mEh (exact by construction) |
| **ACHA-XC** | **0.08 mEh** |
| PBE | 0.58 mEh |
| M06-L | 3.55 mEh |
| LDA | 22.3 mEh |

Note that SCAN and TPSS satisfy this condition *structurally*; ACHA-XC reaches
it by training. A structural guarantee is preferable, and imposing one- and
two-electron exactness is open work.

Full derivations: [`docs/methods.tex`](docs/methods.tex).

## Install and test

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Use `float64`. The model solves small linear systems pointwise; `float32` noise
exceeds chemical accuracy. Scripts default to `float64` and expose `--dtype`.

## Minimal forward pass

```python
import torch
from attn_dft import ACHARadialHoleFunctional

torch.set_default_dtype(torch.float64)
n = 64
model = ACHARadialHoleFunctional(hidden_dim=128, num_layers=3, nonlocal_mode="attf")

out = model(
    rho_up=torch.rand(n) + 0.2,
    rho_down=torch.rand(n) + 0.2,
    grad_rho_up=torch.randn(n, 3) * 0.05,
    grad_rho_down=torch.randn(n, 3) * 0.05,
    tau_up=torch.rand(n) + 0.1,
    tau_down=torch.rand(n) + 0.1,
    grid_positions=torch.randn(n, 3),
    quadrature_weights=torch.rand(n) * 0.1 + 0.05,
    atom_positions=torch.zeros(1, 3),
)
out.total_xc_energy.backward()
```

Inspect the hole and its constraint residuals:

```python
result = model.transport(rho_up=..., rho_down=..., grad_rho_up=...,
                         grad_rho_down=..., tau_up=..., tau_down=...,
                         quadrature_weights=...)
result.hole_charge          # [N, 4] -> (-1, -1, 0, 0) exactly
result.same_spin_on_top     # [N, 2] -> -n_sigma exactly
result.cusp_residual        # [N]    -> 0 exactly
result.coefficients         # [N, 4, K] radial-basis coefficients
```

## Dataset format

Frozen-density molecular records and reaction targets:

```python
dataset = {
    "molecules": {
        "mol_id": {
            "base_energy": torch.tensor(...),        # non-XC total-energy terms, Eh
            "rho_up": torch.tensor([N]),
            "rho_down": torch.tensor([N]),
            "grad_rho_up": torch.tensor([N, 3]),
            "grad_rho_down": torch.tensor([N, 3]),
            "tau_up": torch.tensor([N]),
            "tau_down": torch.tensor([N]),
            "grid_positions": torch.tensor([N, 3]),  # Bohr
            "quadrature_weights": torch.tensor([N]), # Bohr^3
            "atom_positions": torch.tensor([A, 3]),  # Bohr
            "atomic_numbers": torch.tensor([A]).long(),
        },
    },
    "reactions": [
        {"stoich": {"reactant_id": -1.0, "product_id": 1.0},
         "reference_energy": torch.tensor(...)},     # Eh
    ],
}
```

`base_energy` holds the one-electron, Hartree and nuclear terms evaluated on the
parent density, but not the parent XC energy, so that
`E_total = E_base + E_xc,theta`.

## Preparing MSR-ACC/TAE25 data

The public archives provide geometries and reference atomization energies but no
grid densities, so those are generated locally with PySCF.

```bash
PYTHONPATH=src python scripts/download_tae25.py --output-dir work/tae25

PYTHONPATH=src python scripts/prepare_tae25_reactions.py \
  --input work/tae25/msr-acc_tae25_train.zip \
  --index work/tae25/train_index.jsonl \
  --reactions work/tae25/train_reactions.json

python -m pip install pyscf

PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/train_index.jsonl \
  --output work/tae25/acha_tae25_train.pt \
  --parent-xc pbe0 --basis def2-qzvp --grid-level 5
```

Repeat for the validation split with identical parent functional, basis and grid
settings. The parent functional supplies densities and orbitals only; the labels
are the high-level reference reaction energies.

## Training

**Stage 1 — analytic conditions.** Hydrogenic 1s densities with the exact target
`E_xc = -5Z/16`, plus fractional-spin constancy, on a 3-D spherical quadrature.
Conditions that are exact by construction are *verified*, not fitted.

```bash
PYTHONPATH=src python scripts/pretrain_exact_conditions.py \
  --output acha-xc-0.1.pt --epochs 400 --hidden-dim 128 --num-layers 3
```

**Stage 2 — frozen-density reaction energies.**

```bash
PYTHONPATH=src python scripts/train_acha.py \
  --dataset work/tae25/acha_tae25_train.pt \
  --validation-dataset work/tae25/acha_tae25_valid.pt \
  --output acha-xc-tae25.pt \
  --init-checkpoint acha-xc-0.1.pt \
  --hidden-dim 128 --num-layers 3 \
  --epochs 1000 --batch-size 8 --patience 100 --loss weighted
```

The best-validation checkpoint is written alongside the final one with a `.best`
suffix; `--patience` enables early stopping.

**Stage 3** accepts self-consistent energy, density and force targets through
`SelfConsistentTargets`. TAE25 supplies energy labels only, so density and force
terms activate only when those observables exist locally.

Evaluate:

```bash
PYTHONPATH=src python scripts/evaluate_acha.py \
  --dataset work/tae25/acha_tae25_valid.pt \
  --checkpoint acha-xc-tae25.pt.best
```

## Self-consistent use

```python
from pyscf import gto
from attn_dft import make_acha_uks

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="sto-3g", spin=0)
mf = make_acha_uks(mol, model, grid_level=3, damping=0.2, diis=True)
energy = mf.kernel()
```

The adapter evaluates the full molecular grid at each SCF step; splitting it into
independent blocks would change the nonlocal functional derivative. PySCF retains
the SCF loop, Coulomb build, damping, DIIS and convergence checks.

## Benchmark discipline

Report in this order: unit tests, frozen-density training loss, frozen-density
held-out MAE, post-SCF single-point MAE, self-consistent convergence rate and
MAE, then comparisons against standard functionals on the same splits. Never
compare a frozen-density correction to a fully self-consistent functional
without labelling it post-SCF.
