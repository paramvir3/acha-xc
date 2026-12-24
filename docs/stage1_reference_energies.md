# Stage 1 for the r2SCAN-anchored functional

Stage 1 trains `bounded-mgga` (`attn_dft.bounded_mgga.BoundedMetaGGA`) on exact
atomic references before any thermochemistry. Code:
`attn_dft.stages.make_reference_energy_cases`, `reference_energy_loss`,
`train_reference_energy_epoch`; driver: `scripts/pretrain_exact_conditions.py`
(the default `--architecture bounded-mgga`).

## Starting point

The untrained model is r2SCAN (libxc `MGGA_X_R2SCAN` + `MGGA_C_R2SCAN`), within
3e-14 Eh on six small molecules and 5e-10 on the H atom. Stage 1 can only move
it inside the model's walls: per-spin exchange in
`0 < F_σ ≤ min(U(s_σ), 1.758)`, correlation within a factor `e^{±1}` of
r2SCAN's, single-orbital exchange fixed at r2SCAN's. Every exact condition of
`tests/test_bounded_mgga.py` holds throughout training, because it holds for
every parameter value.

## Densities and targets

For each species `a` (atom or cation), an unrestricted Hartree–Fock
calculation in aug-cc-pVQZ, followed through internal instabilities to a local
minimum, gives spin density matrices `D^σ` and the grid density
`n_σ(r) = Σ_μν D^σ_μν χ_μ(r) χ_ν(r)` (with gradients and `τ_σ`) on a PySCF
level-3 grid. Two targets per species:

**Exchange**, from the same determinant as the density:

$$E_x^{\rm HF}[D] = -\tfrac12\sum_\sigma\sum_{\mu\nu\kappa\lambda}
D^\sigma_{\mu\nu}D^\sigma_{\kappa\lambda}(\mu\kappa|\nu\lambda)
= -\tfrac12\sum_\sigma \mathrm{Tr}\,D^\sigma K[D^\sigma].$$

Target and density come from one calculation, so they are consistent in any
basis. For a closed-shell two-electron system this reduces to
`E_x = −E_H/2` (tested against the RHF identity for He).

**Correlation**, the conventional value with the unrestricted reference,

$$E_c = E_{\rm exact} - E_{\rm UHF},$$

from Table 1 of Hai, Cândido, Brito and Liu, arXiv:2404.16759 (2024):
`E_exact` is the nonrelativistic fixed-nucleus energy of Chakravorty and
Davidson; `E_UHF` is the complete-basis UHF energy computed by Hai et al. The
table is consistent to its last printed digit (1e-4 Eh) but less accurate than
that: `E_UHF` is off by up to about 0.4 mEh, and `E_exact` of Al–Ar and their
cations has only three decimals (1 mEh).

Our UHF/aug-cc-pVQZ energies lie −0.1 to +3.9 mEh from the table's
complete-basis values. Basis incompleteness puts them above. Only Na and Na⁺
lie below, by 0.12 and 0.02 mEh, because the table's values there are about
0.3 mEh too high (checked with UHF in large even-tempered bases). The
references and our densities therefore describe the same states.

Two-electron singlets H⁻ and H₂ (R = 1.4011 bohr) enter at their RHF densities
with `E_x = −E_H/2` and the conventional `E_c` (−39.821 and −40.845 mEh).

Level-3 grids (about 14 000 points per atom) are fine enough to train on: for
Li, O, Ne, Na and Ar, `E_x` and `E_c` of a trained model lie within 0.07 mEh of
level 5, against fit errors of several mEh. Level 2 was off by up to 1.1 mEh.
Points with total density below 1e-12 are dropped (at most 1e-13 Eh on Li, Ne,
Na and Ar).

## Loss

Over the fitted species `A`, with `N_a` electrons and `u` = 1 mEh,

$$L_{\rm ref}(\theta) = \frac{1}{|A|}\sum_{a\in A}\left[
\left(\frac{E_x^\theta[n_a]-E^{\rm HF}_{x,a}}{N_a u}\right)^2 +
\left(\frac{E_c^\theta[n_a]-E_{c,a}}{N_a u}\right)^2\right].$$

- **Separate exchange and correlation terms.** A fit to the total lets
  correlation absorb exchange error. When `semilocal-ac` was fitted to r2SCAN's
  total energy density on ten molecules, it did, by up to 0.5 Eh.
- **Per electron.** Both errors grow about linearly with `N`, and each species
  should count once.

Fitted alone, this breaks molecules (see Results), so the full loss adds a
penalty on the change of atomization energies from r2SCAN. With all energies on
fixed PBE/def2-TZVP densities, for molecule `M` containing `c_MA` atoms `A`,

$$\Delta\mathrm{TAE}_M = \sum_A c_{MA}\,\Delta E_{\rm xc}[n_A] - \Delta E_{\rm xc}[n_M],
\qquad \Delta E_{\rm xc} = E_{\rm xc}^\theta - E_{\rm xc}^{\rm r2SCAN},$$

$$L(\theta) = L_{\rm ref}(\theta) + w\,\frac{1}{|M|}\sum_{M}
\left(\frac{\Delta\mathrm{TAE}_M}{1\ \mathrm{kcal/mol}}\right)^2,\qquad w = 1.$$

This holds r2SCAN's atomization energies in place; it does not improve them.
The anchor energy comes from the same forward pass, so the term costs one model
evaluation per molecule and free atom.

Optimizer: AdamW (weight decay 0.01), full batch, gradient norm clipped at 1,
learning rate 1e-3 with cosine decay to zero.

## Split

| role | species |
| --- | --- |
| fit | the 17 neutral atoms He–Ar; H⁻, H₂ |
| validate (never fitted) | the 16 cations Li⁺–Ar⁺ |
| penalty on ΔTAE | NH₃, CH₄, CO, F₂, HF, HCN, LiH, and their free atoms |
| ΔTAE, never penalized | H₂O, N₂, C₂H₂ |
| verify (exact by construction) | hydrogenic one-electron densities, uniform-gas cells |
| diagnostic | fractional-spin H |

He⁺ is left out: a one-electron density, where `E_c = 0` for every parameter
value and exchange is r2SCAN's. Fractional spin is a diagnostic, not a target:
its exact value, −5/16 Eh at every spin fraction, is out of reach of any
semilocal functional, and fitting it deepened correlation in every 1s² core.

A first trial fitted only the nine spherical atoms and held out the open-p-shell
atoms. Held-out exchange improved (RMS 9.4 to 5.4 mEh) but correlation did not
(16.3 to 15.0 mEh): with only Li, N, Na and P as open-shell examples, the fit
over-corrected open-shell correlation. All 17 atoms are now fitted.

## Results

Three seeds, 300 epochs each. Every run prints its errors for each species and
molecule and stores them in its checkpoint; the table gives means over the seeds.
RMS errors over species in mEh, mean |ΔTAE| from r2SCAN in kcal/mol. With the
penalty, seeds agree to within 0.3 mEh and 0.1 kcal/mol; without it they differ
by up to 2.3 mEh and 4.4 kcal/mol.

| | r2SCAN | atoms only (`w = 0`) | with penalty (`w = 1`, default) |
| --- | --- | --- | --- |
| `E_x`, fitted | 12.3 | 4.9 | 10.5 |
| `E_c`, fitted | 19.1 | 7.5 | 8.3 |
| `E_x + E_c`, fitted | 14.3 | 7.6 | 5.4 |
| `E_x`, cations | 11.1 | 7.9 | 11.4 |
| `E_c`, cations | 16.2 | 6.0 | 8.7 |
| `E_x + E_c`, cations | 18.1 | 10.9 | 9.5 |
| \|ΔTAE\|, penalized molecules | 0 | 17.7 | 0.3 |
| \|ΔTAE\|, H₂O, N₂, C₂H₂ | 0 | 22.6 | 1.4 |

- **Atoms alone break molecules.** Every atomization energy rises, by 4 to 39
  kcal/mol, through correlation and exchange. Closed-shell atoms needed the largest
  correlation boost, so the network boosted unpolarized regions, which is where
  bonds are.
- **The penalty generalizes.** The three molecules it never saw move by 0.8 to
  1.7 kcal/mol.
- **It costs exchange.** `E_x` improves only from 12.3 to 10.5 mEh on fitted
  species and not at all on the cations.
- **Part of the total is cancellation.** For Si to Cl, exchange gets worse (from
  between −1 and +4 mEh to between +7 and +11) while correlation overshoots by 7
  to 10 mEh the other way. The separate loss terms limit this; they do not
  remove it.
- **Fixed by construction:** exchange of He, H⁻ and H₂ (−4.8, −6.8, −2.2 mEh).
- **Grids:** on H₂O and benzene, levels 3 and 4 against level 6, the trained
  models are as stable as r2SCAN (within 0.05 mEh). On atoms they are
  slightly worse: at level 4 `E_x` is off by up to 0.02 mEh against 0.01.

## What Stage 1 does not establish

Absolute atomic energies are not thermochemistry. With the penalty the
atomization energies are r2SCAN's to about 1 kcal/mol, errors included, so this
model is better than r2SCAN on atoms and about equal to it on molecules.
Improving molecules needs CBS-quality reaction energies: Stage 2. All energies
in the table are non-self-consistent, on Hartree–Fock or PBE densities. With each
functional's own density (aug-cc-pVQZ), the RMS error of the total energy falls from
13.1 to 6.1 mEh for the 17 atoms and from 16.4 to 9.6 for the cations. Li gets
worse, from −1.3 to −7.9 mEh, and the mean absolute error of 16 ionization energies
only falls from 6.6 to 6.0 mEh.

## Reproduce

```bash
python scripts/pretrain_exact_conditions.py --output stage1.pt --epochs 300 --seed 0 --case-cache stage1_cases.pt
```

About two minutes to build the densities the first time, then about four
minutes of training on three threads.
