# ACHA-XC

**Adiabatic-Connection Hole Attention Exchange-Correlation Functional**

ACHA-XC is a research codebase for neural exchange-correlation functionals built
around an explicit adiabatic-connection hole representation. The main model,
**ACHA-XC-Hole v2**, learns a nonlocal spin-resolved pair density and derives
the exchange-correlation hole from that pair density instead of predicting an
unconstrained energy correction.

The project is not yet a trained production functional. Accuracy claims should
be made only after training on comparable high-level reference data and testing
on held-out post-SCF and self-consistent benchmarks.

## Key Features

- Hole-first architecture using a positive spin-resolved ordered pair density.
- Exact finite-grid pair-density block marginals and integer-spin XC-hole
  charge, with explicit fractional-spin charge targets.
- Same-spin on-top exclusion and analytic uniform-electron-gas Fermi exchange
  baseline.
- No-QMC analytic opposite-spin cusp prior for the initial pair shape.
- One-electron self-interaction cancellation with the same softened Coulomb
  kernel used by the pair-density energy.
- Short-range and long-range Coulomb channels for nonlocal correlation and
  dispersion-sensitive behavior.
- Optional sparse screened pair transport through a distance cutoff or neighbor
  cap for large frozen-density grids.
- Attention-based nonlocal context, with dense and atom-centered variants
  available for ablations.
- Full-grid autograd derivatives for self-consistent generalized-KS work:
  `v_rho`, `v_grad_rho`, and `v_tau`.
- PySCF generalized-KS adapter with full-grid ACHA derivatives, AO matrix
  assembly, and PySCF-managed damping/DIIS SCF iterations.
- Frozen-density reaction-energy training, validation, and evaluation scripts.

The current Python namespace is `attn_dft`. The intended stable package name is
`acha_xc` once the API is frozen.


## Install And Test

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The tests cover the attention equations, pair-density constraints, one-electron
self-interaction cancellation, uniform-gas limits, spin-swap invariance,
reaction losses, training utilities, and finite-difference checks of the
grid-level functional derivative.

## Minimal Forward Pass

```python
import torch
from attn_dft import ACHAXCHoleFunctionalCore

n = 12
model = ACHAXCHoleFunctionalCore(
    hidden_dim=32,
    num_layers=1,
    sinkhorn_iterations=120,
    use_dispersion=False,
)

out = model(
    rho_up=torch.rand(n, requires_grad=True) + 0.2,
    rho_down=torch.rand(n) + 0.2,
    grad_rho_up=torch.randn(n, 3) * 0.05,
    grad_rho_down=torch.randn(n, 3) * 0.05,
    tau_up=torch.rand(n) + 0.1,
    tau_down=torch.rand(n) + 0.1,
    grid_positions=torch.randn(n, 3),
    quadrature_weights=torch.ones(n) / n,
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

Generate frozen-density tensors:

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

Recommended first run:

```bash
PYTHONPATH=src python scripts/train_acha.py \
  --dataset work/tae25/acha_tae25_train.pt \
  --validation-dataset work/tae25/acha_tae25_valid.pt \
  --output acha-xc-hole-v2-tae25.pt \
  --architecture acha-hole-v2 \
  --pair-cutoff 8.0 \
  --max-pair-neighbors 128 \
  --use-sparse-pair-transport \
  --epochs 1000 \
  --batch-size 16 \
  --loss weighted
```

For small diagnostic grids, omit `--use-sparse-pair-transport` to retain the
full dense pair tensor and inspect the resolved XC hole. For production-scale
molecular grids, use the sparse path with a cutoff and/or neighbor cap; the
checkpoint stores these choices and evaluation reconstructs them automatically.

Evaluate a checkpoint:

```bash
PYTHONPATH=src python scripts/evaluate_acha.py \
  --dataset work/tae25/acha_tae25_valid.pt \
  --checkpoint acha-xc-hole-v2-tae25.pt \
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
from attn_dft import ACHAXCHoleFunctionalCore

ckpt = torch.load("acha-xc-hole-v2-tae25.pt", map_location="cpu")
model = ACHAXCHoleFunctionalCore(
    hidden_dim=ckpt["hidden_dim"],
    num_layers=ckpt["num_layers"],
    sinkhorn_iterations=ckpt.get("sinkhorn_iterations", 120),
    range_separation_omega=ckpt.get("range_separation_omega", 0.3),
    coulomb_softening=ckpt.get("hole_coulomb_softening", 0.25),
    pair_distance_gamma=ckpt.get("hole_distance_gamma", 0.02),
    pair_cutoff=ckpt.get("pair_cutoff"),
    max_pair_neighbors=ckpt.get("max_pair_neighbors"),
    use_sparse_pair_transport=ckpt.get("use_sparse_pair_transport", False),
    sparse_pair_chunk_size=ckpt.get("sparse_pair_chunk_size", 512),
    use_dispersion=ckpt.get("use_dispersion", True),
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
        hf_exchange_energy=record.get("hf_exchange_energy"),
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
