# ACHA-XC

**Adiabatic-Connection Hole Attention Exchange-Correlation Functional**

ACHA-XC is a research codebase for neural exchange-correlation functionals built
around an explicit adiabatic-connection hole representation. The recommended
research model is **ACHA-XC v3**, which uses coupling-constant quadrature and
positive low-rank pair transport rather than a dense grid-pair tensor.

The project is not yet a trained production functional. Accuracy claims should
be made only after training on comparable high-level reference data and testing
on held-out post-SCF and self-consistent benchmarks.

## Key Features

- Positive low-rank spin-pair transport with checked integer-spin marginals.
- Coupling-constant quadrature and the correct averaged opposite-spin cusp
  target Σq `wq lambda_q g_lambda_q(0)`.
- Physical `1/r` Coulomb quadrature with a cell-integrated diagonal, not an
  adjustable softening length.
- A measure-preserving latent transformer with `O(N_grid N_latent)` global
  attention, rather than dense grid attention.
- A PySCF path that uses `V_xc = V_pair - J`; hydrogen therefore cancels the
  same physical Coulomb matrix that PySCF adds.
- Three local-data stages: analytic-condition pretraining, frozen-density
  SKALA/TAE25 fitting, and optional self-consistent observable supervision.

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
from attn_dft import ACHALowRankFunctionalCore

n = 12
weights = torch.ones(n) / n
rho_up = torch.rand(n, requires_grad=True) + 0.2
rho_down = torch.rand(n) + 0.2
# v3 represents fixed integer spin sectors; this example has N_up=2, N_down=1.
rho_up = 2.0 * rho_up / torch.sum(weights * rho_up)
rho_down = rho_down / torch.sum(weights * rho_down)
model = ACHALowRankFunctionalCore(
    hidden_dim=32,
    num_layers=1,
    sinkhorn_iterations=120,
    use_dispersion=False,
)

out = model(
    rho_up=rho_up,
    rho_down=rho_down,
    grad_rho_up=torch.randn(n, 3) * 0.05,
    grad_rho_down=torch.randn(n, 3) * 0.05,
    tau_up=torch.rand(n) + 0.1,
    tau_down=torch.rand(n) + 0.1,
    grid_positions=torch.randn(n, 3),
    quadrature_weights=weights,
)
out.total_xc_energy.backward()
```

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

Stage 1, analytic conditions:

```bash
PYTHONPATH=src python scripts/pretrain_exact_conditions.py \
  --output acha-xc-0.1.pt \
  --epochs 200 \
  --hidden-dim 64 \
  --rank 12
```

Stage 2, frozen-density SKALA/TAE25 energy fitting:

Recommended first run:

```bash
PYTHONPATH=src python scripts/train_acha.py \
  --dataset work/tae25/acha_tae25_train.pt \
  --validation-dataset work/tae25/acha_tae25_valid.pt \
  --output acha-xc-tae25.pt \
  --init-checkpoint acha-xc-0.1.pt \
  --architecture acha-lowrank-v3 \
  --low-rank-rank 12 \
  --n-coupling-nodes 3 \
  --epochs 1000 \
  --batch-size 1 \
  --loss weighted
```

The current exact Coulomb contraction is streamed and low-memory, but remains
quadratic in wall time. Use this stage for correctness and controlled ablations;
do not make a speed comparison with Skala until a validated RI/FMM Coulomb
backend is added.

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
