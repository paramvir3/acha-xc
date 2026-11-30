# ACHA-XC

**Adiabatic-Connection Hole Attention exchange-correlation functional.**

ACHA-XC is a neural exchange-correlation functional for Kohn–Sham DFT, built
for semilocal cost. It models the coupling-constant-averaged XC hole in relative
coordinates, `h(r, u)`, and expands it in a fixed unit-charge radial basis whose
per-point coefficients a network predicts. In that representation the hole sum
rules become linear constraints, imposed exactly by projection for any network
output.

> **Status: research code.** This is a trainable functional core, not a trained
> functional. No parameters are released and no benchmark results are claimed.
> An untrained model is the model's own exchange plus PW92 correlation, which is
> LSDA at the uniform gas.

Derivations and the full architecture are in [`docs/methods.tex`](docs/methods.tex).

## Install and test

```bash
python -m pip install -e ".[pyscf]"      # PySCF is optional; needed for SCF and datasets
python -m unittest discover -s tests     # 205 tests, about 40 s on a laptop CPU
```

Use `float64`. The model solves small linear systems at every grid point, and
the radial-basis Gram matrix has a condition number of about 5e10.

## What is imposed, and how exactly

| condition | status |
| --- | --- |
| uniform-gas (LSDA) limit | exact |
| size consistency, 50–5000 bohr | `≤ 2e-16 Eh` |
| hole charge `4π ∫ u² h du = −δ_σσ'`; same-spin on-top `h(r,0) = −n_σ` | `≤ 1e-11` |
| uniform scaling of exchange `E_x[n_γ] = γ E_x[n]` | `≤ 1e-14` rel. |
| spin scaling of exchange; spin-label symmetry | `≤ 1.7e-16` rel.; exact |
| one-electron `E_xc[n_1s^Z] = −5Z/16`, `E_c = 0` | exact to rounding, for any parameters |
| vacuum contributes nothing | `≤ 1e-12 Eh` |
| pair-factor positivity `ḡ(r,u) ≥ 0` | at 47 constraint nodes; **model constraint** (relative to the local density, so stronger than exact `P ≥ 0`) |
| cusp, on-top `g_os(0) ≤ 1`, local Lieb–Oxford (2.215) | **model constraints** |
| AC bounds `w_∞^eff ≤ e_xc ≤ w_0` | by construction, with model endpoints |
| fractional charge `E_xc[f·n_1s] = −f² 5Z/16` | **not satisfied**: semilocal `f^(4/3)`, up to 46 mEh (see Limitations) |

Exact means verified with randomized parameters, not only at initialization.

## Method in brief

- **Hole.** Coefficients are `C = C_prior + G·Π₀[ΔC_θ]`, where `Π₀ = I − Aᵀ(AAᵀ)⁻¹A`
  projects onto the null space of the linear constraints. `C_prior` reproduces
  LSDA exactly, and the gate `G(s, α)` vanishes at the uniform gas. A smooth step
  `s ≤ min(1, min_m p_m/(−d_m))` keeps the pair factor non-negative at the
  constraint nodes.
- **Spin.** Same-spin channels read only their own spin's `(s_σ, α_σ)`, so
  exchange spin scaling holds exactly. Total-density features, `r_s` and any
  nonlocal message are confined to correlation.
- **Adiabatic connection** (`SemilocalACFunctional`, the default). The energy
  density is `e_xc = w_∞^eff + (w_0 − w_∞^eff)·Φ`, with `Φ ∈ (0,1)` a bounded learned
  field. `w_0` comes from the model's own exchange hole and `w_∞` from the
  point-charge-plus model. `Φ` is anchored on `w_0 + e_c^PW92` and deviates from
  it through gated, zero-initialized heads.
- **Nonlocal blocks** (optional, correlation only):
  - `attf` reimplements the factorized attention block (AttF, Eqs. 6–13) of
    Kulaev, Protsenko, Ryabov, Guda, Burnaev & Vanovskiy, *Towards Data-Driven
    Nonlocal Density Functionals: Deep Learning DFT with Attention to approach
    Chemical Accuracy*, AI4X 2026 ([OpenReview](https://openreview.net/forum?id=mC818000qd)),
    specialized to scalar outputs; the credit for that architecture is theirs.
    It routes grid–grid interactions through atom-centred points in the manner
    of Skala ([Luise et al., arXiv:2506.14665](https://arxiv.org/abs/2506.14665)),
    and it makes `E_xc` depend explicitly on nuclear positions.
  - `density` is a measure-weighted softmax attention over grid points within
    4 bohr. Distance-scaled attention between grid points was introduced for
    density functionals by the same group (Kulaev et al., AI4X 2025,
    [OpenReview](https://openreview.net/forum?id=WCKeq3QW3k)). What differs here
    is the electron count as the measure, the distance inside the logit, compact
    support with no nuclear positions, and the sink. It costs `O(N·N_c)`.
  - `local` uses no nonlocal block. Neither nonlocal block has yet been shown
    to beat it.

## Usage

```python
import torch
from attn_dft import SemilocalACFunctional

torch.set_default_dtype(torch.float64)
model = SemilocalACFunctional(hidden_dim=128, num_layers=3, nonlocal_mode="local")
out = model(rho_up=..., rho_down=..., grad_rho_up=..., grad_rho_down=...,
            tau_up=..., tau_down=..., quadrature_weights=..., grid_positions=...)
out.xc_energy, out.phi, out.exchange_energy_density
```

Self-consistent calculations go through PySCF:

```python
from pyscf import gto
from attn_dft import make_acha_uks

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="def2-svp")
mf = make_acha_uks(mol, model, grid_level=3)
energy = mf.kernel()
```

The adapter evaluates the full grid in each SCF step. It keeps every nonzero
quadrature weight, including the negative weights of PySCF's default pruning,
and checks the grid's electron count against `Tr[DS]`.

## Data and training

A dataset is a dict of frozen-density molecular records and reactions:

```python
{"molecules": {"id": {"base_energy", "rho_up", "rho_down", "grad_rho_up", "grad_rho_down",
                      "tau_up", "tau_down", "grid_positions", "quadrature_weights",
                      "atom_positions", "atomic_numbers"}},     # atomic units
 "reactions": [{"stoich": {"reactant": -1.0, "product": 1.0}, "reference_energy": ...}]}
```

`base_energy` holds every non-XC term evaluated on the parent density, so
`E_total = E_base + E_xc[n; θ]`. Build such data from MSR-ACC/TAE25 geometries:

```bash
PYTHONPATH=src python scripts/download_tae25.py --output-dir work/tae25
PYTHONPATH=src python scripts/prepare_tae25_reactions.py --input work/tae25/msr-acc_tae25_train.zip \
  --index work/tae25/train_index.jsonl --reactions work/tae25/train_reactions.json
PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/train_index.jsonl --output work/tae25/acha_tae25_train.pt \
  --basis def2-qzvp --grid-level 5          # B3LYP parent by default
```

MSR-ACC/TAE25 (Ehlert et al., [arXiv:2506.14492](https://arxiv.org/abs/2506.14492);
[Zenodo record 17629321](https://doi.org/10.5281/zenodo.17629321)) is licensed
under the Community Data License Agreement – Permissive 2.0. This repository
downloads it on demand and redistributes none of it; cite it if you use it.

Training has three stages, and every checkpoint records its full configuration:

```bash
# 1. analytic conditions, no data
PYTHONPATH=src python scripts/pretrain_exact_conditions.py --output acha.pt --epochs 400
# 2. reaction energies at fixed (parent) densities
PYTHONPATH=src python scripts/train_acha.py --dataset train.pt --validation-dataset valid.pt \
  --init-checkpoint acha.pt --output acha-tae.pt --loss weighted --patience 100
# 3. the model's own self-consistent densities (dE/dθ = ∂E/∂θ at convergence)
PYTHONPATH=src python scripts/train_stage3_scf.py --dataset train.pt --validation-dataset valid.pt \
  --init-checkpoint acha-tae.pt.best --output acha-scf.pt
PYTHONPATH=src python scripts/evaluate_acha.py --dataset test.pt --checkpoint acha-scf.pt
```

Hold out a test set that is never used for early stopping or for model
selection. Label every frozen-density result as such.

Checkpoints are read with `torch.load(weights_only=True)`, which refuses any
file whose pickle would execute code. Every checkpoint these scripts write
loads that way; `--trust-checkpoint` lifts the restriction for a file from a
source you trust.

## Limitations

- **Not trained or benchmarked.** The small ablations in `experiments/` use
  UCCSD(T)/cc-pVDZ labels, 6–34 kcal/mol below the basis-set limit, and cannot
  rank functionals.
- **Fractional charge and delocalization error are semilocal.** A Hartree-potential
  endpoint (`use_hartree_endpoint=True`, off by default) makes `E_xc[f·n_1s]` exact,
  but it is valid only for systems with at most one electron per spin: its gate
  fires in every atomic core, and it puts N₂ 3.7 Eh below LSDA. It is a test
  configuration.
- **The hole is spherically averaged and local in `u`.** The positivity bound
  excludes the exact exchange hole in density tails, so the exchange tail is not
  `−n/2r`.
- **Some kinks remain.** A few clamps (`min` in `w_∞^eff`, the `Φ_ISI` clamp,
  `α ≥ 0`) are only C⁰, and the potential can be large at very low density.
- **Cost.** Measured on N₂/def2-SVP at grid level 3, energy plus potential costs
  20–33 µs per grid point on 6 CPU threads, against 0.25 µs for single-threaded
  libxc PBE. Scaling is linear in the grid, but the prefactor is far from
  meta-GGA cost. The coupling-constant transformer (`lambda_nodes > 0`) tied its
  MLP control at 3.2× the cost.
- **Dispersion.** The functional contains none; add D3(BJ) or VV10.

## Licence and citation

Apache-2.0; see [`LICENSE`](LICENSE). Cite via [`CITATION.cff`](CITATION.cff).
