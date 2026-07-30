# ACHA-XC

**Adiabatic-Connection Hole Attention Exchange-Correlation Functional**

ACHA-XC is a research codebase for neural exchange-correlation functionals built
around an explicit adiabatic-connection hole representation. The recommended
model is **ACHA-XC v4** (`ACHARadialHoleFunctional`), which represents the
coupling-constant-averaged XC hole in *relative* coordinates
`h(r, u)` and expands it in a fixed unit-charge radial basis with
attention-driven per-point coefficients.

In that representation every exact condition becomes a **pointwise linear
constraint**, imposed exactly by closed-form projections, and the interaction
integral over `u` is analytic. There is no pair quadrature, no softened Coulomb
kernel and no Hartree subtraction.

The project is not yet a trained production functional. Accuracy claims should
be made only after training on comparable high-level reference data and testing
on held-out post-SCF and self-consistent benchmarks.

## Exact conditions, measured

Every entry is verified in `tests/test_radial_hole_v4.py` with **randomized
parameters** — these hold for any `theta`, not just at initialization.

| condition | v4 residual | v3 (legacy) |
| --- | --- | --- |
| uniform-gas (LSDA) limit | `<= 9e-16 Eh` | **44.8 % error, for every `theta`** |
| size consistency at 50–5000 bohr | `<= 9e-16 Eh` | **+646 kcal/mol, saturating** |
| hole charge `4pi int u^2 h du = -delta` | `<= 2e-13` | exact |
| same-spin Pauli on-top `h(r,0) = -n_s` | `<= 3e-13` | exact (but see note) |
| coupling-averaged cusp ratio | `<= 5e-12` | *diagnostic only* |
| exchange uniform scaling `E_x[n_g] = g E_x[n]` | `<= 1e-16` rel. | broken |
| spin-label symmetry | `0` | exact |
| local Lieb–Oxford `F_xc <= 2.273` | enforced | not imposed |
| cost, 200k grid points (fwd+bwd) | **6.2 s** | `~1.4 h` (extrapolated) |

> Note: v3's Pauli on-top was enforced in the Sinkhorn scaling but **violated in
> the energy** — `low_rank_bilinear` summed the `i = j` term. Fixed in this
> revision (`subtract_diagonal=True`).

## Why v4 replaces grid-pair transport

The v2/v3 models put the pair density on the grid-pair index `(i,j)`. Three
defects follow structurally and cannot be trained away:

1. **Size inconsistency.** The Sinkhorn marginal
   `sum_j Gamma_{i s, j s'} = m_{i s}(N_{s'} - delta)` uses the *global*
   electron count, so an electron on fragment A is forced to pair with electrons
   on a distant fragment B.
2. **No uniform-gas limit.** For a uniform density every feature is identical at
   every grid point, so the low-rank kernel is exactly rank one, Sinkhorn returns
   the uncorrelated product, and `E_xc = -E_H/N` (Fermi–Amaldi) for *every*
   parameter value.
3. **Hartree cancellation.** `E_xc = E_pair - E_H` differences two `O(10-100) Eh`
   quantities. On H2O/def2-SVP the grid Hartree energy is off by `-7.7 kcal/mol`
   on an unpruned level-4 grid (105k points) and by `+40` to `+5949 kcal/mol`
   with PySCF's default pruning — while `int n` converges to `1e-7`.

v4 fixes all three by changing the representation, and drops the cost from
`O(N^2)` to `O(N K)` with `K ~ 12`.

What v4 gives up: the exact one-electron cancellation `E_xc = -E_H`, which a
hole local in `u` cannot satisfy by construction. It becomes a *trained*
condition. After analytic pretraining alone:

| Z | LSDA self-interaction error | ACHA-XC v4 | reduction |
| --- | --- | --- | --- |
| 1 | 22.14 mEh | 0.639 mEh | 35x |
| 2 | 59.30 mEh | 1.269 mEh | 47x |
| 4 | 139.91 mEh | 0.319 mEh | 439x |

...with every constraint in the table above still satisfied to `1e-14 Eh`.

## Key Features

- Local radial XC hole with **exact pointwise sum rules** by closed-form affine
  and null-space projection — no Sinkhorn, no iteration, no penalty terms.
- LSDA anchor built so that `G(s, alpha) = 0` gives `E_xc = E_xc^LSDA`
  *identically*, for every parameter value.
- Dimensionless bounded descriptors `(s, alpha, zeta, r_s)` mapped into
  `[-1, 1]`; the exchange channel never sees `r_s`, which is what makes uniform
  scaling exact.
- Coupling-constant quadrature and the correct averaged cusp target
  `sum_q w_q lambda_q g_q(0)`, imposed as a constraint rather than reported.
- A measure-preserving latent transformer with `O(N_grid N_latent)` global
  attention, and a strictly local atom-centered block for size consistency.
- Analytic pretraining on hydrogenic densities with the exact target `-5Z/16`,
  plus fractional-spin constancy. Conditions the architecture satisfies exactly
  are *verified*, not fitted.

The current Python namespace is `attn_dft`. The intended stable package name is
`acha_xc` once the API is frozen.

## Install And Test

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The tests cover physical Coulomb scaling, checked transport marginals,
fractional-spin rejection, coupling-constant cusp slopes, one-electron
self-interaction cancellation in PySCF, reaction losses, and finite-difference
grid derivatives.

## Minimal Forward Pass

```python
import torch
from attn_dft import ACHARadialHoleFunctional

torch.set_default_dtype(torch.float64)   # required: see "Precision" below
n = 64
model = ACHARadialHoleFunctional(
    hidden_dim=128, num_layers=3, nonlocal_mode="attf", use_dispersion=False
)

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

Inspect the hole itself and its constraint residuals:

```python
result = model.transport(
    rho_up=..., rho_down=..., grad_rho_up=..., grad_rho_down=...,
    tau_up=..., tau_down=..., quadrature_weights=...,
)
result.hole_charge          # [N, 4] -> (-1, -1, 0, 0) exactly
result.same_spin_on_top     # [N, 2] -> -n_sigma exactly
result.cusp_residual        # [N]    -> 0 exactly
result.coefficients         # [N, 4, K] radial-basis coefficients
```

## Precision

Use `float64`. v4 solves small linear systems pointwise, and v2/v3 cancel
`E_pair` against `E_H`; `float32` noise exceeds chemical accuracy in both cases.
`train_acha.py`, `evaluate_acha.py` and the dataset builder now default to
`float64` and expose `--dtype`.

## Dataset Format

Training uses frozen-density molecular records and reaction targets:

```python
dataset = {
    "molecules": {
        "mol_id": {
            "base_energy": torch.tensor(...),       # non-XC total-energy terms, Eh
            "hartree_energy": torch.tensor(...),    # parent physical E_H, Eh
            "rho_up": torch.tensor([N]),
            "rho_down": torch.tensor([N]),
            "grad_rho_up": torch.tensor([N, 3]),
            "grad_rho_down": torch.tensor([N, 3]),
            "tau_up": torch.tensor([N]),
            "tau_down": torch.tensor([N]),
            "grid_positions": torch.tensor([N, 3]), # Bohr
            "quadrature_weights": torch.tensor([N]),# Bohr^3
            "atom_positions": torch.tensor([A, 3]), # Bohr
            "atomic_numbers": torch.tensor([A]).long(),
            "hf_exchange_energy": torch.tensor(...),# optional, Eh
        },
    },
    "reactions": [
        {
            "stoich": {"reactant_id": -1.0, "product_id": 1.0},
            "reference_energy": torch.tensor(...),  # Eh
        },
    ],
}
torch.save(dataset, "reaction_density_dataset.pt")
```

For frozen-density training, each molecular total energy is

```text
E_total = E_base + E_xc,theta.
```

The `base_energy` should contain the one-electron, Hartree, and nuclear terms
evaluated on the parent density, but not the parent XC energy.

## Preparing MSR-ACC/TAE25 Data

The public MSR-ACC/TAE25 archives provide geometries and reference atomization
energies. They do not include the quadrature-grid densities needed by ACHA-XC,
so the densities must be generated locally with PySCF.

Download and prepare the molecule/reaction indexes:

```bash
PYTHONPATH=src python scripts/download_tae25.py \
  --output-dir work/tae25

PYTHONPATH=src python scripts/prepare_tae25_reactions.py \
  --input work/tae25/msr-acc_tae25_train.zip \
  --index work/tae25/train_index.jsonl \
  --reactions work/tae25/train_reactions.json

PYTHONPATH=src python scripts/prepare_tae25_reactions.py \
  --input work/tae25/msr-acc_tae25_valid.zip \
  --index work/tae25/valid_index.jsonl \
  --reactions work/tae25/valid_reactions.json
```

Generate frozen-density tensors. The builder removes only zero-weight Becke
cells and stores the parent physical Hartree energy for v3:

```bash
python -m pip install pyscf

PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/train_index.jsonl \
  --output work/tae25/acha_tae25_train.pt \
  --parent-xc pbe0 \
  --basis def2-qzvp \
  --grid-level 5

PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/valid_index.jsonl \
  --output work/tae25/acha_tae25_valid.pt \
  --parent-xc pbe0 \
  --basis def2-qzvp \
  --grid-level 5
```

Use the same parent functional, basis, and grid settings for train and
validation. The parent functional supplies first-stage densities and orbitals
only; the training labels are the high-level reference reaction energies.

## Training

No additional public or private dataset is required. Analytic pretraining is
generated in-process; the chemistry labels in the next stage come only from the
local SKALA/TAE25 archives and PySCF densities built above.

Stage 1, analytic conditions. The cases are hydrogenic 1s densities with the
exact target `E_xc = -5Z/16` and their fractional-spin partitions, on a genuine
3-D spherical quadrature. The uniform-gas limit, spin symmetry and size
consistency are *verified*, not fitted — optimizing an identity only injects
noise.

```bash
PYTHONPATH=src python scripts/pretrain_exact_conditions.py \
  --output acha-xc-0.1.pt \
  --epochs 400 \
  --hidden-dim 128 \
  --num-layers 3
```

Stage 2, frozen-density SKALA/TAE25 energy fitting:

Recommended first run:

```bash
PYTHONPATH=src python scripts/train_acha.py \
  --dataset work/tae25/acha_tae25_train.pt \
  --validation-dataset work/tae25/acha_tae25_valid.pt \
  --output acha-xc-tae25.pt \
  --init-checkpoint acha-xc-0.1.pt \
  --architecture acha-radial-v4 \
  --hidden-dim 128 \
  --num-layers 3 \
  --epochs 1000 \
  --batch-size 8 \
  --patience 100 \
  --loss weighted
```

The best-validation checkpoint is written alongside the final one with a
`.best` suffix; `--patience` enables early stopping. v4 is `O(N_grid)`, so
molecular grids are tractable: 200k points cost 6.2 s forward+backward.

Stage 3 accepts self-consistent energy, density, and force targets through
`SelfConsistentTargets`. TAE25 supplies energy labels only, so density/force
terms are enabled only when those reference observables exist locally. The code
does not fabricate them from energy-only labels.

Evaluate a checkpoint:

```bash
PYTHONPATH=src python scripts/evaluate_acha.py \
  --dataset work/tae25/acha_tae25_valid.pt \
  --checkpoint acha-xc-tae25.pt \
  --loss weighted
```

Use the synthetic dataset only as a code-path smoke test:

```bash
PYTHONPATH=src python scripts/make_synthetic_reaction_dataset.py \
  --output /tmp/acha_synthetic.pt

PYTHONPATH=src python scripts/train_acha.py \
  --dataset /tmp/acha_synthetic.pt \
  --output /tmp/acha_smoke.pt \
  --architecture acha-hole-v2 \
  --epochs 2 \
  --batch-size 2 \
  --hidden-dim 8 \
  --num-layers 1 \
  --no-dispersion \
  --validation-fraction 0.25
```

## Using A Trained Checkpoint

```python
import torch
from attn_dft import ACHALowRankFunctionalCore

ckpt = torch.load("acha-xc-tae25.pt", map_location="cpu")
model = ACHALowRankFunctionalCore(
    hidden_dim=ckpt["hidden_dim"],
    num_layers=ckpt["num_layers"],
    rank=ckpt.get("low_rank_rank", 24),
    n_coupling_nodes=ckpt.get("n_coupling_nodes", 3),
    sinkhorn_iterations=ckpt.get("sinkhorn_iterations", 300),
    use_dispersion=ckpt.get("use_dispersion", False),
)
model.load_state_dict(ckpt["state_dict"])
model.eval()

with torch.no_grad():
    out = model(
        rho_up=record["rho_up"],
        rho_down=record["rho_down"],
        grad_rho_up=record["grad_rho_up"],
        grad_rho_down=record["grad_rho_down"],
        tau_up=record["tau_up"],
        tau_down=record["tau_down"],
        grid_positions=record["grid_positions"],
        quadrature_weights=record["quadrature_weights"],
        atom_positions=record.get("atom_positions"),
        atomic_numbers=record.get("atomic_numbers"),
        hartree_energy=record.get("hartree_energy"),
    )

total_energy = record["base_energy"] + out.total_xc_energy
```

## PySCF Use

For frozen-density use, run a stable parent SCF calculation, export grid
densities with `scripts/build_pyscf_frozen_density_dataset.py`, and evaluate the
trained checkpoint on the resulting records.

For self-consistent use, create a PySCF UKS object with the ACHA generalized-KS
callback:

```python
from pyscf import gto
from attn_dft import make_acha_uks

mol = gto.M(
    atom="H 0 0 0; H 0 0 1.4",
    unit="Bohr",
    basis="sto-3g",
    spin=0,
    verbose=4,
)

mf = make_acha_uks(
    mol,
    model,
    grid_level=3,
    conv_tol=1.0e-8,
    max_cycle=50,
    damping=0.2,
    diis=True,
)
energy = mf.kernel()
```

The adapter evaluates the full molecular grid at each SCF step. Splitting the
grid into independent blocks would change the nonlocal functional derivative.
PySCF still controls the SCF loop, Coulomb build, damping, DIIS, and convergence
checks.

## Benchmark Discipline

Report results in this order:

1. Unit tests.
2. Frozen-density training loss.
3. Frozen-density held-out MAE.
4. Post-SCF single-point MAE.
5. Self-consistent convergence rate and MAE.
6. Comparisons against standard density functionals and prior neural-XC
   baselines on the same data splits.

Never compare a frozen-density correction directly to a fully self-consistent
functional without labeling it as post-SCF.
