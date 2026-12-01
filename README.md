# ACHA-XC

A neural exchange-correlation functional for Kohn–Sham DFT, built from a
constraint-exact model of the coupling-constant-averaged XC hole using only
meta-GGA ingredients.

> **Status: research code.** A trainable functional core: no trained
> parameters are released and no benchmark accuracy is claimed.

## What is new

- **Exact constraints as an output layer.** The XC hole is expanded in a
  unit-charge radial basis, so the sum rule, Pauli on-top condition and cusp
  are linear in the predicted coefficients. A closed-form null-space projection
  imposes them exactly for any network output, and a smooth closed-form step
  keeps the pair factor non-negative at the constraint nodes and at contact.
- **Exact limits by construction, for any parameters.** These hold whatever the
  weights:
  - the uniform-gas limit;
  - uniform and spin scaling of exchange, from spin-resolved channels;
  - size consistency;
  - the one-electron limit, through a null-space calibration direction.
- **A learned adiabatic-connection field.** The network predicts a single
  bounded field `Φ` between the model's own exchange and the strong-coupling
  limit, anchored on correlation so the uniform-gas limit stays exact.
- **Density attention measured in electrons.** Each grid cell is weighted by
  the electrons it holds, so the block converges with the grid, is exactly
  translation and rotation invariant, and depends on the density alone.

Derivations and full architecture: [`docs/methods.tex`](docs/methods.tex)
([PDF](docs/methods.pdf)).

## Install

```bash
python -m pip install -e ".[pyscf]"      # PySCF needed for SCF and datasets
python -m unittest discover -s tests     # 205 tests, ~40 s on a laptop CPU
```

Use `float64`; the model solves small, ill-conditioned linear systems per grid point.

## What is imposed

Verified with randomized parameters, not only at initialization.

| condition | status |
| --- | --- |
| uniform-gas (LSDA) limit, size consistency, vacuum | exact (`≤ 2e-16 Eh`) |
| hole charge `−δ_σσ'`, same-spin on-top `−n_σ` | `≤ 1e-11` |
| uniform and spin scaling of exchange, spin-label symmetry | `≤ 1.7e-16` rel. |
| one-electron `E_xc[n_1s^Z] = −5Z/16`, `E_c = 0` | exact for any parameters |
| pair-factor positivity, cusp, on-top `≤ 1`, local Lieb–Oxford | **model constraints**, not theorems |
| fractional charge `E_xc[f·n_1s] = −f² 5Z/16` | **not satisfied** (semilocal `f^(4/3)`, ≤ 46 mEh) |

## Method in brief

- **Hole:** `C = C_prior + G·Π₀[ΔC_θ]`. `C_prior` reproduces LSDA, and the gate
  `G` vanishes for the uniform gas.
- **Adiabatic connection** (`SemilocalACFunctional`, default):
  `e_xc = w_∞ + (w_0 − w_∞)·Φ` with a learned `Φ ∈ (0,1)`, between the model's
  exchange `w_0` and the point-charge-plus strong-coupling limit `w_∞`.
- **Nonlocal blocks** (optional, correlation only; neither yet beats `local`):
  `density`, the electron-measured grid attention above, and `attf`, an
  atom-centred block adapted from the AttF architecture of
  [Kulaev et al. (AI4X 2026)](https://openreview.net/forum?id=mC818000qd).
  Related work is discussed in [`docs/methods.tex`](docs/methods.tex).

## Usage

```python
import torch
from pyscf import gto
from attn_dft import SemilocalACFunctional, make_acha_uks

torch.set_default_dtype(torch.float64)
model = SemilocalACFunctional(nonlocal_mode="local")   # 2 hidden layers of 32

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="def2-svp")
energy = make_acha_uks(mol, model, grid_level=3).kernel()   # self-consistent
```

The model can also be called directly on grid quantities (`rho_up`, `grad_rho_up`,
`tau_up`, …, `quadrature_weights`); it returns `xc_energy`, `phi` and the
exchange energy density.

## Data and training

Datasets hold frozen-density records (`base_energy` plus grid quantities, so
`E_total = E_base + E_xc[n; θ]`) and reactions with reference energies. Build
them from [MSR-ACC/TAE25](https://arxiv.org/abs/2506.14492) (CDLA-Permissive-2.0;
downloaded on demand, not redistributed):

```bash
PYTHONPATH=src python scripts/download_tae25.py --output-dir work/tae25
PYTHONPATH=src python scripts/prepare_tae25_reactions.py --input work/tae25/msr-acc_tae25_train.zip \
  --index work/tae25/train_index.jsonl --reactions work/tae25/train_reactions.json
PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/train_index.jsonl --output work/tae25/acha_tae25_train.pt
```

Train in three stages, then evaluate on a held-out test set:

```bash
PYTHONPATH=src python scripts/pretrain_exact_conditions.py --output acha.pt     # analytic conditions
PYTHONPATH=src python scripts/train_acha.py --dataset train.pt --validation-dataset valid.pt \
  --init-checkpoint acha.pt --output acha-tae.pt                                 # fixed densities
PYTHONPATH=src python scripts/train_stage3_scf.py --dataset train.pt --validation-dataset valid.pt \
  --init-checkpoint acha-tae.pt.best --output acha-scf.pt                        # self-consistent
PYTHONPATH=src python scripts/evaluate_acha.py --dataset test.pt --checkpoint acha-scf.pt
```

Checkpoints and datasets load with `weights_only=True`, which refuses files that
would execute code; `--trust-checkpoint` overrides this for trusted files.

## Limitations

- Not trained or benchmarked; the ablations in `experiments/` use cc-pVDZ labels
  and cannot rank functionals.
- Semilocal delocalization error. The Hartree-potential endpoint
  (`use_hartree_endpoint=True`) is exact only for at most one electron per spin.
- No `−n/2r` exchange tail: the positivity bound now admits the exact hole,
  but the bounded deviation and the Lieb–Oxford cap do not reach it.
- The potential can be large at very low density.
- Cost: about 10 µs per grid point for energy and potential (6 threads; 18 µs
  on one) against 0.5 µs for libxc SCAN.
- No dispersion; add D3(BJ) or VV10.

Details: Limitations in [`docs/methods.tex`](docs/methods.tex) and
[`CHANGELOG.md`](CHANGELOG.md).

## Licence and citation

Apache-2.0 ([`LICENSE`](LICENSE)). Cite via [`CITATION.cff`](CITATION.cff).
