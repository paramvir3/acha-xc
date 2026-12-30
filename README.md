# ACHA-XC

A machine-learned meta-GGA exchange–correlation functional for Kohn–Sham DFT.
Untrained, it is r²SCAN. Training can move it away from r²SCAN only within
fixed bounds, so the uniform-gas limit, the gradient coefficients and the other
conditions listed below hold for any network parameters.

> **Status: research code.** No trained parameters are released. A pilot fit to 730
> atomization energies works well on molecules left out of it, and less well on W4-17, the
> first independent test (see below). GMTKN55 has not been run.

## How it works

The default functional, `bounded-mgga`, has 802 parameters in two small networks.

- **Exchange**, per spin. The network shifts r²SCAN's enhancement factor
  between two walls: zero, and `U(s)`, the largest value a normalized exchange
  hole allows when the density around the point is exponential. The
  Lieb–Oxford bound then caps it at 1.758.
- **Correlation.** The network multiplies r²SCAN's correlation energy density
  by a factor between 1/e and e. It cannot take the total below the
  strong-coupling limit where r²SCAN's correlation would not.
- **Gates.** Both learned parts vanish to fourth order in the density gradient,
  so the uniform gas and r²SCAN's second-order gradient coefficients are
  untouched. The exchange part also vanishes where a single orbital carries the
  density, as in H, He and H₂.

By default it reads the density, its gradient and the kinetic energy density. It uses no
exact exchange. Energy and potential take about 2.6 µs per grid point on one CPU
thread, four times libxc's r²SCAN.

Learning a correction to SCAN is not new.
[Nagai et al.](https://arxiv.org/abs/2111.15593) multiply SCAN by networks, and
[Dick and Fernandez-Serra](https://arxiv.org/abs/2106.04481) pre-train networks
to reproduce it. What differs here, and all derivations, are in
[`docs/methods.tex`](docs/methods.tex) ([PDF](docs/methods.pdf)).

## Install

```bash
python -m pip install -e ".[pyscf]"      # PySCF needed for SCF and datasets
python -m unittest discover -s tests     # 361 tests, about three minutes on a laptop CPU
```

## What is imposed

Checked with random parameters, not only at initialization, by
`tests/test_bounded_mgga.py` and `experiments/check_bounded_mgga.py`.

| condition | status |
| --- | --- |
| uniform-gas (LSDA) limit, size consistency, spin-label symmetry | exact to rounding (`≤ 2e-13` rel.) |
| uniform and spin scaling of exchange | exact to rounding (`≤ 2e-13` rel.) |
| second-order gradient coefficients of exchange and correlation | r²SCAN's, for any parameters |
| one electron | `E_c = 0`; `E_x` is r²SCAN's (H atom to `1.5e-6 Eh`) |
| exchange of two-electron singlets | r²SCAN's, so `F ≤ 1.174` |
| `F_σ > 0`, `e_c ≤ 0`, finite `E_c` at high density | for any parameters |
| wall `U(s)`, local Lieb–Oxford on exchange, strong-coupling floor | **model constraints**, not theorems |
| `T_c ≥ 0` | **not imposed**; holds for r²SCAN and the trained models on ten test densities |
| no energy gain from fast ripples of the orbitals ([`attn_dft.stability`](src/attn_dft/stability.py)) | **not imposed**; the Stage 2 fit penalizes violations |
| fractional charge and fractional spin | **not satisfied** (H atom: up to 46 and 50 mEh) |

## Results so far

Stage 1 fits the exchange and correlation energies of atoms. Mean over three seeds:

| | r²SCAN | after Stage 1 |
| --- | --- | --- |
| RMS error of `E_xc`, fitted species (He–Ar, H⁻, H₂) | 14.3 mEh | 5.4 mEh |
| RMS error of `E_xc`, held-out cations (Li⁺–Ar⁺) | 18.1 mEh | 9.5 mEh |
| mean change of atomization energy, held-out H₂O, N₂, C₂H₂ | 0 | 1.4 kcal/mol |

These are errors on fixed densities. Stage 1 holds atomization energies near
r²SCAN's; it does not improve them. Equations and full results:
[`docs/stage1_reference_energies.md`](docs/stage1_reference_energies.md).

Stage 2 fits reaction energies. A pilot used the near-exact atomization energies of 730
small closed-shell molecules ([MSR-ACC/TAE25](https://arxiv.org/abs/2506.14492),
validation file). Every molecule is predicted by a functional fitted without it and without
its isomers. Mean absolute errors in kcal/mol, self-consistent in def2-QZVP, D3(BJ) included:

| | r²SCAN | after Stage 2 |
| --- | --- | --- |
| atomization energy | 6.91 | 1.53 |
| what remains after one constant per element | 2.04 | 1.40 |
| energy differences between isomers | 2.23 | 1.66 |

This is cross-validation inside one data set. On the 163 closed-shell molecules of W4-17,
none of them fitted, the error falls from 4.37 to 2.39 kcal/mol. The
functional binds molecules with multiple bonds too weakly; the cause is open.

Two refits use finer tables and a penalty on what the tables do not resolve. The second also
reads the density matrix averaged over the length of the exchange hole
(`averaged_density_matrix=True`, off by default), which is nonlocal but not exact exchange:

| | r²SCAN | pilot | semilocal refit | with averaged density matrix |
| --- | --- | --- | --- | --- |
| 100 of the left-out molecules | 6.96 | 1.42 | 0.92 | 0.79 |
| W4-17, 163 molecules | 4.37 | 2.39 | 2.60 | 1.89 |

The averages make an exchange-correlation step 1.5 times (N₂) to 3 times (butane) as
expensive. They were chosen after studying the errors on W4-17, so W4-17 is not an independent
test of them.

Reaction barriers are independent tests: none was fitted or used in choosing the input.
CRBH20 has 20 ring openings of one kind, and RDB7 many kinds of reactions, of which 50 were
drawn at random:

| | r²SCAN | pilot | semilocal refit | with averaged density matrix |
| --- | --- | --- | --- | --- |
| CRBH20, 20 barriers | 6.29 | 8.35 | 7.57 | 2.31 |
| RDB7, 50 random barriers | 4.54 | not run | 3.96 | 1.90 |

The semilocal fits do not improve barriers reliably; the averaged density matrix lowers both
errors by more than half. The barriers are still too low on average. Equations, checks and other functionals on the same molecules:
[`docs/stage2_reaction_energies.md`](docs/stage2_reaction_energies.md).

## Usage

```python
from pyscf import gto
from attn_dft import make_acha_uks
from attn_dft.bounded_mgga import BoundedMetaGGA

model = BoundedMetaGGA().double()                    # untrained: r2SCAN
# from attn_dft.checkpoints import load_model
# model, config = load_model("stage1.pt")            # trained (see below)

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="def2-svp")
energy = make_acha_uks(mol, model, grid_level=3).kernel()   # self-consistent
```

The model can also be called directly on grid quantities (`rho_up`, `grad_rho_up`,
`tau_up`, …, `quadrature_weights`). It returns `xc_energy`, the exchange and
correlation energy densities, r²SCAN's values of both, and the per-spin
`exchange_enhancement`.

- `model.float()` runs the functional in `float32`. A self-consistent run then
  takes about 0.8 of the time, and its energy stays within 3 µEh of `float64`,
  apart from C, O and F atoms, which scatter by 6 to 22 µEh in any precision.
- For small molecules set `OMP_NUM_THREADS=2` before starting Python. The
  functional gains nothing from more threads in an SCF, and on a busy ten-core
  laptop the default was 2 to 15 times slower.

## Data and training

Stage 1 builds its own atomic data and needs only PySCF: about two minutes for
the densities the first time, then about four minutes of training on three
threads.

```bash
PYTHONPATH=src python scripts/pretrain_exact_conditions.py --output stage1.pt \
  --epochs 300 --seed 0 --case-cache stage1_cases.pt
```

Stage 2 reduces every system once to a table of about 300 kB: r²SCAN's energy and
density, and what another functional gains by finding its own density, to second order.
A fit to all of them then takes minutes. The reference energies are
[MSR-ACC/TAE25](https://arxiv.org/abs/2506.14492) (CDLA-Permissive-2.0; downloaded on
demand, not redistributed). The dispersion energies need `pip install dftd3`:

```bash
D=work/tae25
PYTHONPATH=src python scripts/download_tae25.py --split valid --output-dir $D
PYTHONPATH=src python scripts/build_reaction_tables.py \
  --molecules $D/msr-acc_tae25_valid.zip --work-dir $D/tables --output $D/valid.pt
PYTHONPATH=src python scripts/fit_reactions.py --dataset $D/valid.pt \
  --atom-cache $D/atoms.pt --output stage2.pt
PYTHONPATH=src python scripts/evaluate_reactions.py --checkpoint stage2.pt --left-out \
  --dataset $D/valid.pt --tables $D/tables --output errors.pt     # self-consistent errors
```

Open-shell molecules, the older architectures and self-consistent training
(Stage 3) use full grid records instead (`base_energy` plus grid quantities, so
`E_total = E_base + E_xc[n; θ]`):

```bash
PYTHONPATH=src python scripts/download_tae25.py --output-dir work/tae25
PYTHONPATH=src python scripts/prepare_tae25_reactions.py --input work/tae25/msr-acc_tae25_train.zip \
  --index work/tae25/train_index.jsonl --reactions work/tae25/train_reactions.json
PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/train_index.jsonl --output work/tae25/acha_tae25_train.pt
```

Then train, and evaluate on a held-out test set. Both scripts take the
architecture from `--init-checkpoint`; without one, `train_acha.py` starts the
older `semilocal-ac` unless told `--architecture bounded-mgga`.

```bash
PYTHONPATH=src python scripts/train_acha.py --dataset train.pt --validation-dataset valid.pt \
  --init-checkpoint stage1.pt --output acha-tae.pt                               # fixed densities
PYTHONPATH=src python scripts/train_stage3_scf.py --dataset train.pt --validation-dataset valid.pt \
  --init-checkpoint acha-tae.pt.best --output acha-scf.pt                        # self-consistent
PYTHONPATH=src python scripts/evaluate_acha.py --dataset test.pt --checkpoint acha-scf.pt
```

Checkpoints and datasets load with `weights_only=True`, which refuses files that
would execute code; `--trust-checkpoint` overrides this for trusted files.

## Earlier architectures

`hole` (`ACHARadialHoleFunctional`) models the exchange–correlation hole, and
`semilocal-ac` (`SemilocalACFunctional`) adds a learned adiabatic-connection
field. Both still load and train, but are no longer the default: training hardly
moves their exchange, and `semilocal-ac` costs seven times more and lets
correlation diverge at high density. Their optional nonlocal blocks are
`density`, an attention over grid cells weighted by the electrons they hold, and
`attf`, adapted from the AttF architecture of
[Kulaev et al. (AI4X 2026)](https://openreview.net/forum?id=mC818000qd). The
appendices of [`docs/methods.tex`](docs/methods.tex) derive them and say why they
were replaced.

## Limitations

- Self-consistent convergence is tested, not guaranteed. The three Stage 1
  functionals converge for all 24 atoms, ions and small molecules tried, Li and
  Be⁺ included. Parameters far from theirs may not. After any new training, run
  `experiments/check_bounded_mgga.py --scf --checkpoint ...`.
- Better total energies of atoms do not mean better differences. Some atoms get
  worse (Li from −1.3 to −7.9 mEh), and ionization energies hardly change.
- The molecular fit is a pilot on 730 small closed-shell molecules, few of C, H, N and O alone.
  Molecules with multiple bonds are bound too weakly. Open-shell molecules, GMTKN55
  and noncovalent interactions are untested, and so are barriers of anything but neutral
  closed-shell reactions.
- Semilocal by default, so delocalization error and static correlation remain. Expect
  barrier heights and charge transfer at about r²SCAN's level. The averaged density matrix
  improves barriers; charge transfer is untested with it.
- No dispersion of its own. The Stage 2 fit adds D3(BJ) with r²SCAN's parameters; use the
  same with its functionals.
- Exchange of single-orbital densities is fixed at r²SCAN's, which is off by
  2 to 7 mEh for He, H⁻ and H₂.
- No `−n/2r` tail in the exchange energy density.
- A self-consistent run on H₂O in def2-SVP takes about three times as long as
  libxc's r²SCAN.

Details: Limitations in [`docs/methods.tex`](docs/methods.tex) and
[`CHANGELOG.md`](CHANGELOG.md).

## Licence and citation

Apache-2.0 ([`LICENSE`](LICENSE)). Cite via [`CITATION.cff`](CITATION.cff).
