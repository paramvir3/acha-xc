# ACHA-XC

A neural exchange-correlation functional for Kohn–Sham DFT, built from a
constraint-exact model of the XC hole using only meta-GGA ingredients.

The network predicts the coefficients of the coupling-constant-averaged hole
`h(r, u)` in a fixed unit-charge radial basis. In that basis the hole sum rules
are linear constraints, imposed exactly by projection for any network output.

> **Status: research code.** A trainable functional core: no trained
> parameters are released and no benchmark accuracy is claimed.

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

- **Hole:** `C = C_prior + G·Π₀[ΔC_θ]`. `Π₀` projects onto the constraint null
  space, `C_prior` reproduces LSDA, and the gate `G` vanishes for the uniform gas.
- **Spin:** same-spin channels see only their own spin, so exchange spin scaling
  is exact; density scale and nonlocal information enter correlation only.
- **Adiabatic connection** (`SemilocalACFunctional`, default):
  `e_xc = w_∞ + (w_0 − w_∞)·Φ` with a learned `Φ ∈ (0,1)`, between the model's
  exchange `w_0` and the point-charge-plus strong-coupling limit `w_∞`.
- **Nonlocal blocks** (optional, correlation only; neither yet beats `local`):
  `attf` reimplements the AttF block of
  [Kulaev et al., AI4X 2026](https://openreview.net/forum?id=mC818000qd), which
  routes through atom-centred points as
  [Skala](https://arxiv.org/abs/2506.14665) does; `density` is a
  measure-weighted grid attention building on
  [Kulaev et al., AI4X 2025](https://openreview.net/forum?id=WCKeq3QW3k).

## Usage

```python
import torch
from pyscf import gto
from attn_dft import SemilocalACFunctional, make_acha_uks

torch.set_default_dtype(torch.float64)
model = SemilocalACFunctional(hidden_dim=128, num_layers=3, nonlocal_mode="local")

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
- The positivity bound excludes the exact exchange hole in density tails (no
  `−n/2r` tail).
- A few clamps are only C⁰; the potential can be large at very low density.
- Cost: 20–33 µs per grid point (6 threads) against 0.25 µs for libxc PBE.
- No dispersion; add D3(BJ) or VV10.

Details: Limitations in [`docs/methods.tex`](docs/methods.tex) and
[`CHANGELOG.md`](CHANGELOG.md).

## Licence and citation

Apache-2.0 ([`LICENSE`](LICENSE)). Cite via [`CITATION.cff`](CITATION.cff).
