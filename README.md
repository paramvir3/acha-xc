# ACHA-XC

**Adiabatic-Connection Hole Attention Exchange-Correlation Functional**

This is a research prototype for an attention-based exchange-correlation (XC)
functional. The package now contains two ACHA-XC generations:

- **ACHA-XC v1**: a constrained attention-based scalar enhancement backbone
  with a normalized zero-charge residual for the exchange-correlation hole.
- **ACHA-XC-Hole v2**: a hole-first model that constructs a positive
  spin-resolved coupling-constant-averaged pair density, enforces exact
  discrete pair-density marginals, derives the XC hole from that pair density,
  and then integrates the Coulomb energy. Its same-spin baseline includes the
  exact uniform-gas Fermi exchange-hole shape.

The v1 architecture combines a Skala-like scalar enhancement backbone with a
normalized attention residual for the exchange-correlation hole:

- Constrained enhancement XC:
  `e_xc = -Cx * (rho_up^(4/3) + rho_down^(4/3)) * F_theta[x](r)`.
- Spin-symmetrized Skala-style log meta-GGA inputs evaluated in both spin
  orders and averaged.
- Normalized pair residual:
  `Delta h_ij = g_i * (A_plus_ij - A_minus_ij)` with
  `sum_j w_j Delta h_ij = 0`.
- Attention/transformer-style nonlocal context and residual-hole correction
  instead of Skala's message passing and symmetric contraction.
- Optional trainable damped `R^-6` long-range dispersion correction.
- Skala-style weighted reaction loss for direct Skala comparisons.

The v2 architecture instead uses the spin-resolved ordered pair mass

```math
\Gamma_{i\sigma,j\sigma'}
=
w_iw_j\bar P_{\theta}^{\sigma\sigma'}(\mathbf r_i,\mathbf r_j),
```

with block marginals

```math
\sum_j\Gamma_{i\sigma,j\sigma'}
=
w_i n_{i\sigma}\left(N_{\sigma'}-\delta_{\sigma\sigma'}\right).
```

The hole is not predicted freely. It is derived as

```math
\bar h_{\theta}^{\sigma\sigma'}(\mathbf r_i,\mathbf r_j)
=
\frac{\bar P_{\theta}^{\sigma\sigma'}(\mathbf r_i,\mathbf r_j)}
{n_{i\sigma}}
-
n_{j\sigma'}.
```

This gives the exact discrete spin-resolved hole charges

```math
\sum_j w_j \bar h_{\theta}^{\sigma\sigma'}(\mathbf r_i,\mathbf r_j)
=
-\delta_{\sigma\sigma'}.
```

The package also keeps the two attached-paper branches as baselines and
ablations:

- 2025 dense distance-weighted self-attention:
  `a_i = [D_i * softmax(q_i K^T / t)] V`, with `D_ij = exp(-0.5 d_ij^3)`.
- 2026 dense nonlocal integral attention.
- 2026 atom-centered factorized attention block with e3nn real spherical
  harmonics up to `lmax=2`.
- Hybrid XC assembly:
  `E_xc = integral rho(r) eps_xc(r) dr + alpha E_x^HF`.
- Bounded B3LYP-style exchange/correlation enhancement factors.
- Reaction-energy least-squares loss for the attached attention papers, plus a
  Skala-style weighted reaction loss for direct Skala comparisons.

Important: this package is a precise, testable implementation surface. It is
not yet a trained functional, and it cannot honestly claim to beat Skala until
it is trained on comparable high-level reference data and validated on held-out
benchmarks.

The repository name is `acha-xc`. The current Python import namespace is
`attn_dft`; the future stable package namespace should be `acha_xc` once the
API is ready to freeze.

For the full PRX-style methods write-up with detailed methodology and all
implementation equations in LaTeX, see
[`docs/prx_methods.tex`](docs/prx_methods.tex). A rendered copy is also saved
as [`docs/prx_methods.pdf`](docs/prx_methods.pdf).

## Install And Test

From this directory:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The current verification suite checks:

- Dense 2025 attention against a manual tensor equation.
- Dense 2026 nonlocal integral attention against a manual tensor equation.
- 2026 Appendix A correlation features against the printed equations.
- Skala-like constrained enhancement prefactor against spin LDA exchange.
- Normalized residual-hole distributions and zero residual-hole charge.
- Zero residual-hole initialization and invalid quadrature/cutoff guardrails.
- Spin-swap invariance where the equations require it.
- Translation and rotation invariance of the scalar atom-centered block.
- Finite gradients through the constrained, 2025, and 2026 functional cores.
- Correct reaction-energy least-squares and Skala-weighted loss assembly.
- Correct long-range `R^-6` dispersion asymptotics.
- ACHA-XC-Hole v2 spin-block pair-density marginals, pair symmetry,
  pair-density positivity, same-spin on-top exclusion, total hole charge,
  one-electron `E_xc=-E_H`, uniform-gas LSDA recovery, spin-swap invariance,
  strict positive quadrature validation, finite gradients, and full-grid
  autograd `v_xc` derivatives checked against finite differences.

## Minimal Forward Pass

### ACHA-XC-Hole v2

```python
import torch
from attn_dft import ACHAXCHoleFunctionalCore

n = 12
rho_up = torch.rand(n, requires_grad=True) + 0.2
rho_down = torch.rand(n) + 0.2
grad_up = torch.randn(n, 3) * 0.05
grad_down = torch.randn(n, 3) * 0.05
tau_up = torch.rand(n) + 0.1
tau_down = torch.rand(n) + 0.1
positions = torch.randn(n, 3)
weights = torch.ones(n) / n

model = ACHAXCHoleFunctionalCore(
    hidden_dim=32,
    num_layers=1,
    sinkhorn_iterations=120,
    use_dispersion=False,
)
out = model(
    rho_up=rho_up,
    rho_down=rho_down,
    grad_rho_up=grad_up,
    grad_rho_down=grad_down,
    tau_up=tau_up,
    tau_down=tau_down,
    grid_positions=positions,
    quadrature_weights=weights,
)
out.total_xc_energy.backward()
```

### ACHA-XC v1

```python
import torch
from attn_dft import ACHAFunctionalCore

n = 12
rho_up = torch.rand(n, requires_grad=True) + 0.2
rho_down = torch.rand(n, requires_grad=True) + 0.2
grad_up = torch.randn(n, 3) * 0.05
grad_down = torch.randn(n, 3) * 0.05
tau_up = torch.rand(n) + 0.1
tau_down = torch.rand(n) + 0.1
positions = torch.randn(n, 3)
weights = torch.ones(n) / n
atom_positions = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
atomic_numbers = torch.tensor([6, 1])

model = ACHAFunctionalCore(
    hidden_dim=32,
    num_layers=1,
    nonlocal_mode="attf",
    hole_hidden_dim=16,
    use_dispersion=True,
)
out = model(
    rho_up=rho_up,
    rho_down=rho_down,
    grad_rho_up=grad_up,
    grad_rho_down=grad_down,
    tau_up=tau_up,
    tau_down=tau_down,
    grid_positions=positions,
    quadrature_weights=weights,
    atom_positions=atom_positions,
    atomic_numbers=atomic_numbers,
)
out.total_xc_energy.backward()
```

## Training Data Schema

Start with frozen-density training before attempting full self-consistent
training. Save one PyTorch file with this structure:

```python
dataset = {
    "molecules": {
        "mol_id": {
            "base_energy": torch.tensor(...),  # all nonlearned total-energy terms in Eh
            "rho_up": torch.tensor([N]),
            "rho_down": torch.tensor([N]),
            "grad_rho_up": torch.tensor([N, 3]),
            "grad_rho_down": torch.tensor([N, 3]),
            "tau_up": torch.tensor([N]),
            "tau_down": torch.tensor([N]),
            "grid_positions": torch.tensor([N, 3]),      # Bohr
            "quadrature_weights": torch.tensor([N]),     # Bohr^3
            "hf_exchange_energy": torch.tensor(...),     # optional, Eh
            "atom_positions": torch.tensor([A, 3]),      # Bohr
            "atomic_numbers": torch.tensor([A]).long(),

            # Only required for the B3LYP-anchored ablation branch:
            "slater_x_up": torch.tensor([N]),
            "slater_x_down": torch.tensor([N]),
            "b88_x_up": torch.tensor([N]),
            "b88_x_down": torch.tensor([N]),
            "vwn_c": torch.tensor([N]),
            "lyp_c": torch.tensor([N]),
        },
    },
    "reactions": [
        {
            "stoich": {"reactant_id": -1.0, "product_id": 1.0},
            "reference_energy": torch.tensor(...),  # reaction energy in Eh
        },
    ],
}
torch.save(dataset, "reaction_density_dataset.pt")
```

The `base_energy` field is important. With frozen densities, the neural model
only changes the XC contribution. Put all nonlearned total-energy pieces there
so that each molecular training energy is

```text
E_tot = E_base + E_xc,theta.
```

For a first run, generate `base_energy` and density features from a stable
baseline such as PBE0 or B3LYP on the same grid. Later, replace frozen-density
training by self-consistent training.

## SKALA / MSR-ACC TAE25 Pipeline

Skala's public model cards state that the released repository is for
evaluation/integration rather than training, and that the public
atomization-energy subset is MSR-ACC/TAE25. The Zenodo release contains
QCSchema-like geometries and positive total atomization energies; it does not
contain the precomputed DFT quadrature-grid densities needed by this trainer.

Download the official train and validation archives with MD5 verification:

```bash
PYTHONPATH=src python scripts/download_skala_tae25.py \
  --output-dir work/skala_datasets
```

Prepare molecule indexes and atomization reactions:

```bash
PYTHONPATH=src python scripts/prepare_tae25_reactions.py \
  --input work/skala_datasets/msr-acc_tae25_train.zip \
  --index work/skala_datasets/tae25_train_index.jsonl \
  --reactions work/skala_datasets/tae25_train_reactions.json

PYTHONPATH=src python scripts/prepare_tae25_reactions.py \
  --input work/skala_datasets/msr-acc_tae25_valid.zip \
  --index work/skala_datasets/tae25_valid_index.jsonl \
  --reactions work/skala_datasets/tae25_valid_reactions.json
```

For each molecule \(M\), the stored reaction is

```math
M \longrightarrow \sum_Z n_Z Z,
\qquad
\Delta E_{\mathrm{ref}}
=
E_{\mathrm{atoms}}^{\mathrm{ref}}
-
E_M^{\mathrm{ref}}
=
\mathrm{TAE}_{\mathrm{W1-F12}}>0 .
```

The default target key is `tae@w1-f12`, and the released values are treated as
Hartree. The stoichiometry uses `-1` for the molecule and `+n_Z` for each
isolated neutral atom.

After installing PySCF, generate the frozen-density tensors:

```bash
python -m pip install pyscf

PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/skala_datasets/tae25_train_index.jsonl \
  --output work/skala_datasets/acha_tae25_train_b3lyp_def2qzvp.pt \
  --parent-xc b3lyp \
  --basis def2-qzvp \
  --grid-level 5

PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/skala_datasets/tae25_valid_index.jsonl \
  --output work/skala_datasets/acha_tae25_valid_b3lyp_def2qzvp.pt \
  --parent-xc b3lyp \
  --basis def2-qzvp \
  --grid-level 5
```

The PySCF builder stores

```math
E_{\mathrm{base}}
=
\mathrm{Tr}[D h_{\mathrm{core}}]
+
\frac{1}{2}\mathrm{Tr}[D J[D]]
+
E_{\mathrm{nn}},
```

so all parent exchange-correlation terms, including hybrid exact exchange, are
excluded from the base and learned by the ACHA-XC model. The optional exact
exchange diagnostic is saved separately as

```math
E_x^{\mathrm{HF}}
=
-\frac{1}{2}
\sum_{\sigma}
\mathrm{Tr}[D^\sigma K[D^\sigma]].
```

## Dataset Recipe From The Papers

### 2025 Dense Attention Reproduction

Use the paper's stated training construction:

1. Reaction sets: G3, W4-17, S66x8, G21EA, G21IP, MB-165, and BH76 from GMTKN.
2. Reference energies: use the high-level or back-corrected experimental
   reaction energies provided by those sets.
3. Densities: unrestricted Kohn-Sham DFT with PBE0 and def2-QZVPD.
4. Functional hyperparameters: `alpha_hf=0.25`, `beta=0.03`,
   `attention_cutoff=2.3` Bohr, distance kernel `exp(-0.5 d^3)`.
5. Training schedule from the paper: 1000 epochs total. For epochs 1-150, use
   batch size 16 and learning rate `3e-4`; afterward use batch size 8 and
   learning rate `3e-5`.

### 2026 AttF Reproduction

Use the 2026 paper's stated final training set:

1. Assemble 1464 reactions from selected MSR_TAE25, S66x8, and RDB7 entries.
2. Store atom-centered quadrature-grid densities for each molecule.
3. Store B3LYP component energy densities on the same grid:
   Slater exchange, B88 exchange, VWN correlation, and LYP correlation.
4. Train `Paper2026B3LYPAttFFunctionalCore(nonlocal_mode="attf")`.
5. Validate first on a held-out RDB7 split and then on GMTKN_slim or a
   GMTKN-style set not used for training.

The attached 2026 paper reports that the remaining weak cases are several
noncovalent and conformational subsets. Keep a separate validation dashboard for
S66x8, BUT14DIOL, TAUT15, SCONF, UPU23, PNICO23, and HAL59 while tuning the
long-range dispersion module.

### Main ACHA Training

Skala's public paper uses a frozen-density first stage with
`E_tot,theta[M] = E_tot-xc[M] + E_xc,theta[rho]`, where `E_tot-xc` is
precomputed from B3LYP and includes the non-XC Kohn-Sham terms. Use
`ACHAFunctionalCore` as the main model:

```math
E_{\mathrm{xc},\theta}
=
E_{\mathrm{CE},\theta}
+
\lambda_h E_{\mathrm{hole},\theta}
+
E_{\mathrm{disp},\theta},
```

```math
E_{\mathrm{CE},\theta}
=
-C_x
\int
\left[
(\rho^\uparrow)^{4/3}
+
(\rho^\downarrow)^{4/3}
\right]
F_\theta[x[\rho]](\mathbf r)
d\mathbf r,
\qquad
C_x=\frac{3}{4}\left(\frac{6}{\pi}\right)^{1/3}.
```

The residual-hole correction is

```math
E_{\mathrm{hole},\theta}
=
\frac{1}{2}
\sum_i w_i\rho_i
\sum_j w_j
\frac{\Delta \bar h_{\theta,ij}}
{\sqrt{|\mathbf r_i-\mathbf r_j|^2+a^2}},
```

with

```math
\Delta \bar h_{\theta,ij}
=
g_{\theta,i}
\left(A^+_{\theta,ij}-A^-_{\theta,ij}\right),
\qquad
\sum_j w_j\Delta \bar h_{\theta,ij}=0.
```

The model is trained on high-level reference reaction energies, not B3LYP
labels. B3LYP supplies the first-stage densities and orbitals. For a direct
Skala-style objective, use the weighted reaction loss

```math
\mathcal L_{\mathrm{Skala}}
=
\mathbb E_r
\left[
\frac{
\left(\Delta E_{\theta,r}-\Delta E_{r}^{\mathrm{ref}}\right)^2
}
{10^{-4}E_h+\left|\Delta E_r^{\mathrm{ref}}\right|}
\right].
```

The package exposes this as `skala_weighted_reaction_energy_loss`. In a batch
loop that already has reaction predictions, the equivalent expression is
`torch.mean((pred - ref)**2 / (1e-4 + ref.abs()))`, with all energies in
Hartree. This is not the loss printed in the 2025 attention paper; it is the
loss to use when you want the closest training comparison to Skala.

## Training Loop

This is the minimal frozen-density reaction-energy loop. It is intentionally
plain so you can replace the dataset loader with your own PySCF/GauXC pipeline.

The repository now also includes executable training and evaluation entrypoints.
For a real dataset following the schema above, start with:

```bash
PYTHONPATH=src python scripts/train_acha.py \
  --dataset work/skala_datasets/acha_tae25_train_b3lyp_def2qzvp.pt \
  --validation-dataset work/skala_datasets/acha_tae25_valid_b3lyp_def2qzvp.pt \
  --output acha-xc-hole-v2-tae25.pt \
  --architecture acha-hole-v2 \
  --epochs 1000 \
  --batch-size 16 \
  --loss skala
```

Evaluate a checkpoint with:

```bash
PYTHONPATH=src python scripts/evaluate_acha.py \
  --dataset work/skala_datasets/acha_tae25_valid_b3lyp_def2qzvp.pt \
  --checkpoint acha-xc-hole-v2-tae25.pt \
  --loss skala
```

Before the real PySCF/GauXC dataset is ready, use the synthetic nonphysical
smoke test only to verify the code path:

```bash
PYTHONPATH=src python scripts/make_synthetic_reaction_dataset.py \
  --output /tmp/acha_synthetic.pt
PYTHONPATH=src python scripts/train_acha.py \
  --dataset /tmp/acha_synthetic.pt \
  --output /tmp/acha_smoke.pt \
  --epochs 2 \
  --batch-size 2 \
  --hidden-dim 8 \
  --hole-hidden-dim 8 \
  --num-layers 1 \
  --nonlocal-mode local \
  --no-dispersion \
  --validation-fraction 0.25
PYTHONPATH=src python scripts/evaluate_acha.py \
  --dataset /tmp/acha_synthetic.pt \
  --checkpoint /tmp/acha_smoke.pt
```

```python
import random
import torch
from attn_dft import ACHAFunctionalCore

device = "cuda" if torch.cuda.is_available() else "cpu"
data = torch.load("reaction_density_dataset.pt", map_location=device)

model = ACHAFunctionalCore(
    hidden_dim=256,
    num_layers=3,
    nonlocal_mode="attf",
    attention_cutoff=4.0,
    hole_hidden_dim=128,
    hole_weight=1.0,
    use_dispersion=True,
).to(device)

def molecule_energy(record):
    out = model(
        rho_up=record["rho_up"],
        rho_down=record["rho_down"],
        grad_rho_up=record["grad_rho_up"],
        grad_rho_down=record["grad_rho_down"],
        tau_up=record["tau_up"],
        tau_down=record["tau_down"],
        grid_positions=record["grid_positions"],
        quadrature_weights=record["quadrature_weights"],
        atom_positions=record["atom_positions"],
        atomic_numbers=record["atomic_numbers"],
        hf_exchange_energy=record.get("hf_exchange_energy"),
    )
    return record["base_energy"] + out.total_xc_energy

def reaction_prediction(reaction):
    total = torch.zeros((), device=device)
    for mol_id, coeff in reaction["stoich"].items():
        total = total + float(coeff) * molecule_energy(data["molecules"][mol_id])
    return total

for epoch in range(1000):
    if epoch == 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-6)
        batch_size = 16
    if epoch == 150:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-6)
        batch_size = 8

    random.shuffle(data["reactions"])
    losses = []
    for start in range(0, len(data["reactions"]), batch_size):
        batch = data["reactions"][start : start + batch_size]
        pred = torch.stack([reaction_prediction(r) for r in batch])
        ref = torch.stack([r["reference_energy"] for r in batch]).to(device)
        # Paper-style objective:
        # loss = torch.mean((pred - ref) ** 2)
        # Skala-comparison objective, all energies in Hartree:
        loss = torch.mean((pred - ref) ** 2 / (1.0e-4 + ref.abs()))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    print(epoch, sum(losses) / len(losses))

torch.save(
    {
        "state_dict": model.state_dict(),
        "model": "ACHAFunctionalCore",
        "hidden_dim": 256,
        "num_layers": 3,
        "nonlocal_mode": "attf",
        "attention_cutoff": 4.0,
        "hole_hidden_dim": 128,
        "hole_weight": 1.0,
        "use_dispersion": True,
    },
    "acha_dft.pt",
)
```

## Running A Trained Functional With PySCF

PySCF exposes molecular grids as `mf.grids.coords` and `mf.grids.weights`, and
its DFT effective-potential path is controlled by the `ks.xc` attribute. PySCF
also provides `define_xc_` for custom LibXC-like callbacks. A local/semi-local
functional can often be supplied through such a callback, but this nonlocal
attention model needs the whole grid context and a consistent functional
derivative. For that reason, use the two-stage route below first.

### Stage 1: Post-SCF Evaluation

Use this immediately to evaluate a trained model on densities from a stable
baseline SCF calculation:

```python
import torch
from pyscf import gto, dft
from attn_dft import ACHAFunctionalCore

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
    basis="def2-tzvp",
)

mf = dft.UKS(mol)
mf.xc = "PBE0"
mf.grids.level = 5
mf.kernel()

ckpt = torch.load("acha_dft.pt", map_location="cpu")
model = ACHAFunctionalCore(
    hidden_dim=ckpt["hidden_dim"],
    num_layers=ckpt["num_layers"],
    nonlocal_mode=ckpt["nonlocal_mode"],
    attention_cutoff=ckpt["attention_cutoff"],
    hole_hidden_dim=ckpt["hole_hidden_dim"],
    hole_weight=ckpt["hole_weight"],
    use_dispersion=ckpt["use_dispersion"],
)
model.load_state_dict(ckpt["state_dict"])
model.eval()

# Build the record fields in the schema above from mf.grids.coords,
# mf.grids.weights, and PySCF NumInt density/component evaluations.
# Then call:
model_inputs = {
    key: record[key]
    for key in [
        "rho_up",
        "rho_down",
        "grad_rho_up",
        "grad_rho_down",
        "tau_up",
        "tau_down",
        "grid_positions",
        "quadrature_weights",
        "atom_positions",
        "atomic_numbers",
    ]
}
if "hf_exchange_energy" in record:
    model_inputs["hf_exchange_energy"] = record["hf_exchange_energy"]

with torch.no_grad():
    out = model(**model_inputs)
print(float(record["base_energy"] + out.total_xc_energy))
```

### Stage 2: Self-Consistent PySCF Integration

For real SCF, do not return only the neural energy. The SCF loop also needs

```math
v_{\mathrm{xc},\theta}^{\sigma}(\mathbf r)
=
\frac{\delta E_{\mathrm{xc},\theta}}
       {\delta \rho_{\sigma}(\mathbf r)}.
```

The safe production path is:

1. Subclass or wrap PySCF's numerical-integration path so each SCF step evaluates
   the full grid at once, not independent blocks that would break nonlocal
   attention.
2. Use Torch autograd to differentiate the integrated neural XC energy with
   respect to the grid density features.
3. Convert those derivatives into PySCF's expected `vxc` components for LDA,
   GGA, or meta-GGA variables.
4. Add the hybrid exact-exchange contribution using PySCF's hybrid machinery
   with the same `alpha_hf`.
5. Use damping/DIIS and start from converged PBE0 or B3LYP densities.

This package does not yet ship that SCF adapter because PySCF is not installed
in this workspace, and an untested `vxc` adapter would be more dangerous than
useful.

## Benchmark Plan

Train and report in this order:

1. Unit tests in this repository.
2. Frozen-density reaction training loss.
3. Frozen-density held-out MAE in kcal/mol.
4. Post-SCF single-point MAE.
5. Full SCF convergence rate and MAE.
6. Direct comparison against Skala 1.1, B3LYP, SCAN, PBE0, M06-2X,
   omegaB97X-D3, omegaB97M-V, and a double hybrid such as omegaB97M(2).

Never compare a frozen-density correction directly to a fully self-consistent
functional without labeling it as post-SCF.

## Methods-Style Equations

### Hybrid Neural XC Functional

We model the exchange-correlation contribution as

```math
E_{\mathrm{xc},\theta}[\rho]
=
\int \rho(\mathbf r)\,\varepsilon_{\mathrm{xc},\theta}(\mathbf r)\,d\mathbf r
+ \alpha E_x^{\mathrm{HF}}
+ E_{\mathrm{disp},\theta},
```

where \(\rho=\rho^\uparrow+\rho^\downarrow\). On a molecular quadrature grid
\(\{(\mathbf r_i,w_i)\}_{i=1}^{N}\),

```math
E_{\mathrm{xc},\theta}
\approx
\sum_{i=1}^{N} w_i \rho_i
\varepsilon_{\mathrm{xc},\theta}(\mathbf r_i)
+ \alpha E_x^{\mathrm{HF}}
+ E_{\mathrm{disp},\theta}.
```

The ACHA backbone uses a constrained enhancement energy density,

```math
e_{\mathrm{xc},\theta}(\mathbf r_i)
=
-C_x
\left[
(\rho_i^\uparrow)^{4/3}
+
(\rho_i^\downarrow)^{4/3}
\right]
F_\theta(\mathbf r_i),
```

```math
C_x=\frac{3}{4}\left(\frac{6}{\pi}\right)^{1/3},
\qquad
0<F_\theta<2.
```

The bounded factor is

```math
F_\theta(\mathbf r_i)
=
\frac{1}{2}
\left[
\frac{2}{1+\exp(-z_\theta(x_i^{\uparrow\downarrow})/2)}
+
\frac{2}{1+\exp(-z_\theta(x_i^{\downarrow\uparrow})/2)}
\right],
```

where the same network is evaluated in both spin orders to enforce exact
spin-label symmetry.

The nonlocal ACHA correction is a normalized residual to the
coupling-constant-averaged XC hole. The implemented energy decomposition is

```math
E_{\mathrm{xc},\theta}^{\mathrm{ACHA}}
=
E_{\mathrm{CE},\theta}
+
\lambda_h E_{\mathrm{hole},\theta}
+
\alpha E_x^{\mathrm{HF}}
+
E_{\mathrm{disp},\theta}.
```

On the quadrature grid,

```math
E_{\mathrm{hole},\theta}
=
\frac{1}{2}
\sum_i w_i\rho_i
\sum_j w_j
\frac{\Delta \bar h_{\theta,ij}}
{\sqrt{|\mathbf r_i-\mathbf r_j|^2+a^2}},
```

where \(a>0\) is the Coulomb softening used to keep the finite grid expression
well behaved. The residual hole is represented as a signed difference of two
positive weighted attention distributions:

```math
\Delta \bar h_{\theta,ij}
=
g_{\theta,i}
\left(
A^+_{\theta,ij}
-
A^-_{\theta,ij}
\right).
```

For \(s\in\{+,-\}\),

```math
A^s_{\theta,ij}
=
\frac{P^s_{\theta,ij}}
{\sum_k w_k P^s_{\theta,ik}},
\qquad
P^s_{\theta,ij}
=
\operatorname{softmax}_j
\left[
\frac{q^s_{\theta,i}\cdot k^s_{\theta,j}}{\sqrt{d_h}}
-
\gamma_h |\mathbf r_i-\mathbf r_j|^3
\right].
```

Therefore each row obeys

```math
\sum_j w_j A^+_{\theta,ij}
=
\sum_j w_j A^-_{\theta,ij}
=1,
\qquad
\sum_j w_j\Delta \bar h_{\theta,ij}=0.
```

This is the central physical constraint of the new module: the neural pair term
can redistribute the XC-hole shape nonlocally, but it cannot change the
integrated hole charge relative to the constrained-enhancement backbone.

The spin polarization and gradient invariants are

```math
\zeta_i =
\frac{\rho_i^\downarrow-\rho_i^\uparrow}
     {\rho_i^\uparrow+\rho_i^\downarrow},
\qquad
\gamma_i^{\uparrow\uparrow}=|\nabla\rho_i^\uparrow|^2,
\qquad
\gamma_i^{\downarrow\downarrow}=|\nabla\rho_i^\downarrow|^2,
\qquad
\gamma_i^{\uparrow\downarrow}
= \nabla\rho_i^\uparrow\cdot\nabla\rho_i^\downarrow .
```

### Constrained Enhancement Inputs

The main constrained model uses Skala-style log meta-GGA inputs

```math
x_i^{\uparrow\downarrow}
=
\log
\left(
\left|
\rho_i^\uparrow,\rho_i^\downarrow,
\gamma_i^{\uparrow\uparrow},\gamma_i^{\downarrow\downarrow},
\tau_i^\uparrow,\tau_i^\downarrow,
\left|\nabla\rho_i^\uparrow+\nabla\rho_i^\downarrow\right|^2
\right|
+\epsilon
\right),
```

and \(x_i^{\downarrow\uparrow}\) is obtained by the permutation
\((0,1,2,3,4,5,6)\mapsto(1,0,3,2,5,4,6)\).

### 2025 Input Features

The dense-attention model uses

```math
x_{i,1}=\log\left(\rho_i^{1/3}\right),
```

```math
x_{i,2}=
\log\left[
\frac{1}{2}
\left((1+\zeta_i)^{4/3}+(1-\zeta_i)^{4/3}\right)
\right],
```

```math
x_{i,3}=
\log\left(
\frac{|\nabla\rho_i|}
     {\rho_i^{4/3}}
\right),
```

```math
x_{i,4}=
\log\left[
\frac{\tau_i^\uparrow+\tau_i^\downarrow}
{\rho_i^{5/3}\left((1+\zeta_i)^{5/3}+(1-\zeta_i)^{5/3}\right)}
\right].
```

The attached 2025 appendix prints a minus in the last denominator. That literal
form is singular at \(\zeta=0\), so the implementation defaults to the stable
plus form also used by the 2026 appendix.

### Dense Distance-Weighted Self-Attention

Let \(h_i\) be the encoder output, and let

```math
q_i = W_Q h_i,\qquad k_j = W_K h_j,\qquad v_j = W_V h_j.
```

The 2025 distance-weighted attention is

```math
a_i =
\left[
D_i \odot
\operatorname{softmax}_j
\left(
\frac{q_i k_j^{T}}{t}
\right)
\right]V,
```

with

```math
D_{ij}=f(d_{ij}),\qquad
d_{ij}=||\mathbf r_i-\mathbf r_j||,\qquad
f(d)=\exp(-0.5 d^3).
```

The paper uses \(R_{\mathrm{attn}}=2.3\) Bohr as the default cutoff.

### 2025 Output Constraint

The model decodes two scalar fields \(h_{1,i}\) and \(h_{2,i}\). The per-particle
XC energy is

```math
\varepsilon_{\mathrm{xc},\theta}(\mathbf r_i)
= f_{\sigma,i}+f_{\beta,i},
```

where

```math
f_{\sigma,i}
=
h_{1,i}\,\varepsilon_x^{\mathrm{LDA}}(\rho_i)
\frac{1}{2}
\left((1+\zeta_i)^{4/3}+(1-\zeta_i)^{4/3}\right),
```

```math
\varepsilon_x^{\mathrm{LDA}}(\rho_i)
=
-\frac{3}{4}
\left(\frac{3}{\pi}\right)^{1/3}
\rho_i^{1/3},
```

and

```math
f_{\beta,i}
=
\beta - h_{2,i}\rho_i^{1/6}.
```

### Dense Nonlocal Integral Attention

The 2026 paper writes a natural dense nonlocal operator as

```math
y(\mathbf r_i)
=
\sum_{j=1}^{N}
\left(q[\mathbf r_i]^T k[\mathbf r_j]\right)
f(\mathbf r_i-\mathbf r_j)
v[\mathbf r_j]\,w_j .
```

This is implemented as `NonlocalIntegralAttention`.

### Linear-Scaling Atom-Centered Factorized Attention

Let \(\{\mathbf R_a\}_{a=1}^{A}\) be the nuclear coordinates and define

```math
\mathcal E
=
\left\{(i,a):d_{ia}=||\mathbf r_i-\mathbf R_a||\le r_c\right\}.
```

First project the local embedding:

```math
u_i = \operatorname{SiLU}(W_{\downarrow} h_i).
```

For each edge, compute a radial vector and smooth envelope

```math
r_{ia}=g(d_{ia})\odot p(d_{ia};r_c),
```

and real spherical harmonics \(Y_{\ell m}(\hat{\mathbf d}_{ia})\) up to
\(\ell_{\max}=2\), where

```math
\hat{\mathbf d}_{ia}
=
\frac{\mathbf r_i-\mathbf R_a}{d_{ia}}.
```

The downsampled edge representation is

```math
q_{ia}
=
\operatorname{TP}_{\downarrow}
\left(u_i,Y(\hat{\mathbf d}_{ia})\right),
\qquad
q_{ia}\leftarrow r_{ia}\odot q_{ia}.
```

Atom summaries are quadrature-weighted accumulations:

```math
H_a=\sum_{(i,a)\in\mathcal E}q_{ia}w_i .
```

The attention-like edge gate is

```math
s_{ia}
=
\operatorname{SiLU}
\left[
p(d_{ia};r_c)
\sum_{\ell=0}^{\ell_{\max}}
\frac{
\left\langle q_{ia}^{(\ell)},H_a^{(\ell)}\right\rangle
}
{\sqrt{2\ell+1}}
\right].
```

The upsampled edge state is

```math
z_{ia}
=
\operatorname{TP}_{\uparrow}
\left(H_a,Y(\hat{\mathbf d}_{ia})\right).
```

Neighbor-count bias is reduced by

```math
\tilde w_{ia}
=
\frac{\nu(d_{ia})}
{\sum_{a':(i,a')\in\mathcal E}\nu(d_{ia'})+0.1}.
```

The final message and embedding correction are

```math
m_{ia}
=
\left(r_{ia}\odot\tilde w_{ia}\odot s_{ia}\right)\odot z_{ia},
```

```math
\Delta h_i
=
W_{\uparrow}
\operatorname{SiLU}
\left(
W_{\mathrm{post}}
\sum_{(i,a)\in\mathcal E}m_{ia}
\right)
\odot \exp(-\rho_i).
```

### 2026 B3LYP Enhancement Form

For exchange, the neural branch predicts bounded spin-channel enhancement
factors

```math
F_{\theta}^{\sigma}(\mathbf r_i)
=
\frac{2}{1+\exp(-z_{\theta}^{\sigma}(\mathbf r_i)/2)}.
```

The exchange energy density is

```math
e_{x,\theta}^{\sigma}(\mathbf r_i)
=
F_{\theta}^{\sigma}(\mathbf r_i)
\left[
a_{\mathrm{Slater}}e_{x,\mathrm{Slater}}^{\sigma}(\mathbf r_i)
+
a_{\mathrm{B88}}e_{x,\mathrm{B88}}^{\sigma}(\mathbf r_i)
\right].
```

For correlation,

```math
F_{\theta}^{c}(\mathbf r_i)
=
\frac{2}{1+\exp(-z_{\theta}^{c}(\mathbf r_i)/2)},
```

```math
e_{c,\theta}(\mathbf r_i)
=
F_{\theta}^{c}(\mathbf r_i)
\left[
a_{\mathrm{VWN}}e_{c,\mathrm{VWN}}(\mathbf r_i)
+
a_{\mathrm{LYP}}e_{c,\mathrm{LYP}}(\mathbf r_i)
\right].
```

The implemented B3LYP-like defaults are

```math
\alpha=0.20,\qquad
a_{\mathrm{Slater}}=0.80,\qquad
a_{\mathrm{B88}}=0.72,\qquad
a_{\mathrm{VWN}}=0.19,\qquad
a_{\mathrm{LYP}}=0.81.
```

### Long-Range Dispersion Correction

The optional trainable dispersion correction is

```math
E_{\mathrm{disp},\theta}
=
-s_6
\sum_{A<B}
\frac{C_{6,AB}}
{R_{AB}^{6}+R_{0,AB}^{6}},
```

with

```math
C_{6,AB}=\sqrt{C_{6,A}C_{6,B}},
\qquad
R_{0,AB}=R_{0,A}+R_{0,B}.
```

This is a differentiable long-range correction, not a full D3(BJ) replacement.

### Reaction-Energy Training Objective

For reaction \(r\), molecular species \(i\), and stoichiometric coefficients
\(\nu_{i,r}\),

```math
\Delta E_{\theta,r}
=
\sum_{i=1}^{S}\nu_{i,r}E_{\theta,i}^{\mathrm{tot}}.
```

The least-squares training objective is

```math
\mathcal L(\theta)
=
\frac{1}{N_{\mathrm{rxn}}}
\sum_{r=1}^{N_{\mathrm{rxn}}}
\left(
\Delta E_{\theta,r}
-
\Delta E_{r}^{\mathrm{ref}}
\right)^2 .
```

For Skala-comparison training, use the weighted objective

```math
\mathcal L_{\mathrm{Skala}}(\theta)
=
\frac{1}{N_{\mathrm{rxn}}}
\sum_{r=1}^{N_{\mathrm{rxn}}}
\frac{
\left(
\Delta E_{\theta,r}
-
\Delta E_{r}^{\mathrm{ref}}
\right)^2
}
{10^{-4}E_h+\left|\Delta E_r^{\mathrm{ref}}\right|}.
```

Convert kcal/mol references to Hartree with

```math
1\,E_h = 627.5094740631\,\mathrm{kcal/mol}.
```
