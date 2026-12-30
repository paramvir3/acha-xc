# Stage 2: reaction energies

Stage 1 fits atoms and holds atomization energies at r²SCAN's. Stage 2 fits reaction
energies. This page gives the equations, the results of the first fit to near-exact
reference data, and the checks behind them.

**Result.** On molecules left out of the fit the mean absolute error of the atomization
energy falls from 6.91 kcal/mol (r²SCAN-D3) to 1.53, self-consistent, in cross-validation on
730 molecules. After one constant per element it falls from 2.04 to 1.40, and for energy
differences between isomers from 2.23 to 1.66. 42 % of the molecules are within 1 kcal/mol
and 73 % within 2. The largest error is 10.0, for CH₄NNaSi, whose orbital gap is 0.07 eV.

**Independent test.** On the 163 closed-shell molecules of W4-17, none of them fitted, the
error falls from 4.37 to 2.39 kcal/mol. The gain carries over in part only
([details](#independent-test-w4-17)).

**Correction.** Earlier versions of this page gave 1.10, 1.11, 1.61 and 2.49 kcal/mol for
these four errors. The learned energy was then read from the mesh described below, and the
fit had learned to exploit the interpolation error of that mesh. All errors called
self-consistent are now evaluated at the points of the grid. Numbers still read from the
tables are marked as such.

**Refits.** Two later fits to the same 730 molecules keep to what the tables resolve. One is
the same functional, the other also reads an average of the density matrix. On 100 left-out
molecules their errors are 0.92 and 0.79 kcal/mol, where the pilot has 1.42. On W4-17 they are
2.60 and 1.89, against the pilot's 2.39 ([details](#a-nonlocal-input-the-averaged-density-matrix)).

**Barriers.** On two sets of reaction barriers, none of them fitted, the functional with the
averaged density matrix has errors of 2.31 and 1.90 kcal/mol, against 6.29 and 4.54 for
r²SCAN-D3. The semilocal refit has 7.57 and 3.96 ([details](#independent-test-reaction-barriers)).

**What this does not show.** The first numbers are cross-validation inside one data set of
small closed-shell molecules. Open-shell molecules, noncovalent interactions and GMTKN55 have
not been run. The barriers belong to neutral closed-shell reactions of small organic molecules.

## Equations

For a system `M` with r²SCAN's self-consistent density `n_M`,

    E_M(θ) = E_M^r2SCAN + E_M^D3 + δE_M(θ) − Δ_M(θ)
    δE_M(θ) = ∫ [e_xc^θ − e_xc^r2SCAN](n_M) d³r

`E^D3` is the D3(BJ) dispersion energy with r²SCAN's parameters. `Δ_M ≥ 0` is what the
functional gains by finding its own density, to second order. Only `δE_M` and `Δ_M` depend
on the parameters. The large part is computed once in a large basis.

**Closed shells.** Without spin polarization a meta-GGA reads three numbers per point,
`x = (r_s, s, α)`, and its difference from r²SCAN is `n^{4/3} g_θ(x)`. A molecule is
therefore a set of weights on a fixed mesh of 28 × 32 × 32 nodes,

    δE_M(θ) = Σ_a W_Ma g_θ(x_a),   W_Ma = Σ_i w_i n_i^{4/3} L_a(x_i)

with local cubic polynomials `L_a`. The weights are computed once. A step of the fit then
evaluates the network on the mesh nodes, whatever the number of molecules.

The interpolation is good for a smooth functional, within 0.13 kcal/mol. A fit sees only the
nodes, however, and can grow features between them that the tables miss. For the fit below
they miss 0.96 kcal/mol on average and 7.9 at most. `scripts/evaluate_reactions.py` therefore
evaluates the functional itself, and prints this difference. `scripts/fit_reactions.py
--resolution-weight` adds a penalty on it; the pilot was fitted without.

**The gain of self-consistency** is, to second order, a table as well,

    Δ_M(θ) = |R_M g_θ|²

The learned potential `δv_θ` pulls on the occupied orbitals `i` with `F_ai = ⟨a|δv_θ|i⟩`.
Turning them into the empty orbitals `a` by `κ_ai` changes the energy by

    2 Σ F_ai κ_ai + Σ (ε_a − ε_i) κ_ai² + ½ δD K δD        (sum over both spins)

with r²SCAN's orbital energies `ε` and `K` its Coulomb and exchange-correlation kernel.
`F` is linear in `g_θ`, so the minimum is a quadratic form in `g_θ`. A table keeps the 48
rotations that matter most for 96 random networks of this form
([`attn_dft.response`](../src/attn_dft/response.py)). DM21 used a related estimate, the
energy change of one self-consistency step, as a penalty in its training
([Kirkpatrick et al.](https://doi.org/10.1126/science.abj6511)). Here the gain is part of the
energy that is fitted.

**Atoms.** Open shells depend on seven variables, so free atoms keep their grid points.
Their density has an axis of symmetry, which leaves two dimensions and about a thousand
points. The cubic grid of a self-consistent calculation adds a faint ripple around that
axis; averaging the density over four directions removes it.

**Objective.** With reaction errors `r_R` in kcal/mol,

    L(θ) = Σ_R ω_R r_R² / Σ_R ω_R + L_atoms(θ) + L_wall(θ) + λ |θ − θ_0|²,   ω_R = 1 / (1 mEh + |ΔE_R^ref|)

- `L_atoms` is the Stage 1 loss on the exact exchange and correlation energies of the atoms
  He–Ar. Atomization energies fix only differences: in the test with known references
  below, single molecules moved by up to 494 kcal/mol without this term.
- `L_wall` keeps the functional stable (next section).
- `θ_0` is the start, r²SCAN.

The functional has 802 parameters, so each step solves the full normal equations
(Levenberg–Marquardt with geodesic acceleration, [arXiv:1201.5885](https://arxiv.org/abs/1201.5885)).

## Two conditions for self-consistent use

A small error on fixed densities is not enough. The first fits had one, and failed in two
ways once they had to find their own densities.

**Stability.** Add a fast ripple to each occupied orbital, `δψ_i = (c_i/k) sin(k q·r)`. For
large `k` the density does not change, but its gradient and `τ` do, and the energy density
changes by `½ cos²(k q·r) cᵀKc`. `K` holds first and second derivatives of `e_xc`
([`attn_dft.stability`](../src/attn_dft/stability.py) gives the formula); without exchange
and correlation it is 1. Where its lowest eigenvalue, the *margin*, is negative, ripples
lower the energy. There is then no minimum, and energies keep falling as the basis grows.
The condition `1 + v_τ > 0` on the kinetic energy operator is only part of it. For two
electrons and a gradient functional the rest is what Anantharaman and Cancès assume, their
Eqs. (33) and (34), to prove that a minimum exists ([arXiv:0809.5139](https://arxiv.org/abs/0809.5139)).

Energy gained by self-consistency, starting from r²SCAN's density, in ever larger atomic
basis sets (42 to 101 functions), kcal/mol:

| | Li⁻ | Be |
| --- | --- | --- |
| final fit, with the wall | −0.14, −0.20, −0.21, −0.30, −0.30 | −0.10, −0.25, −0.44, −0.47, −0.48 |
| early fit without it | −1.40, −1.91, −1.22, −1.84, −1.76 | up to −3.63, not settling |
| TPSS, for comparison | −0.20 to −0.33 | −0.18 to −0.37 |
| M06-L, for comparison | −3.6 to −5.5 | −1.0 to −3.4 |

M06-L has regions of negative margin in Li₂, LiH and H₂O; its slow convergence with the
basis is known ([arXiv:2208.06482](https://arxiv.org/abs/2208.06482)). The fit therefore
carries a wall,

    L_wall(θ) = (w/N) Σ_i Σ_k max(0, l_i − λ_k(x_i))²,   l_i = min(0.5, r²SCAN's own margin)

over 9,000 model densities `x_i`, closed-shell and polarized, and all eigenvalues `λ_k`.
r²SCAN, the start, costs nothing. In a test on one split, read from the tables, the wall
costs 0.15 kcal/mol on fixed densities and halves the relaxation described next.

**Relaxation.** The functional's own density differs from r²SCAN's, which lowers the energy
by a term of second order in the difference of the potentials. A rough functional can fit
energies on fixed densities well and still move the density a lot. Two fits without `Δ_M`,
errors of the same 180 left-out molecules in kcal/mol:

| `λ` | on r²SCAN's densities | self-consistent | gain of the free atoms, mean and largest |
| --- | --- | --- | --- |
| 0.003 | 1.42 | 2.07 | 2.1, 6.6 (P) |
| 0.01 | 1.25 | 1.34 | 0.9, 1.9 (Al) |

With `Δ_M` in the fit, again for these 180 molecules:

| `λ` | predicted from the tables, with `Δ_M` | self-consistent |
| --- | --- | --- |
| 0.001 | 0.95 | 2.73 |
| 0.003 | 0.96 | 1.47 |
| 0.01 | 1.03 | 1.17 |

At the same `λ` the fits with `Δ_M` are better. The tables predict the change by
self-consistency to 0.2 (`λ = 0.01`), 0.4 and 0.8 (`λ = 0.001`) on average per molecule. They
miss more of the energy on fixed densities: 0.5, 0.9 and 2.4, the interpolation error of the
mesh. It grows as `λ` falls, and the predictions do not show it.

`λ = 0.003` is used below. It was chosen from self-consistent errors read from the mesh, 1.06,
1.01 and 1.04, which hardly differ. It was not the best choice: `λ = 0.01` is better by
0.30 ± 0.09 kcal/mol on these molecules.

**Checks of the final fit.** All 24 atoms, ions and small molecules of
`check_bounded_mgga.py --scf` converge in def2-SVP in double and single precision. The
margin is negative where r²SCAN's is, and for 0.002 electrons in the tail of Mg⁺. In the O
atom, whose open shell turns freely, the two precisions end 0.07 kcal/mol apart, elsewhere
at most 0.01. In def2-QZVP all 730 molecules converge; CH₄NNaSi needs shifted empty orbitals.

## Reference data

- **Fitted here:** the validation file of [MSR-ACC/TAE25](https://arxiv.org/abs/2506.14492)
  ([Zenodo](https://zenodo.org/records/17629321), CDLA-Permissive-2.0): atomization
  energies of 730 neutral closed-shell molecules with two to five non-hydrogen atoms, by
  all-electron W1-F12 coupled cluster. 479 of them contain Li, Be, Na, Mg or Al. The
  training file with about 73,000 molecules has not been used.
- **For testing only, never fitted:** W4-17 and GMTKN55. The TAE25 files leave out their
  molecules.
- H₂ is among the Stage 1 references and also in W4-17. Stage 2 therefore uses the atoms
  alone and starts from r²SCAN, not from a Stage 1 checkpoint.

## Results

Cross-validation in five parts: every molecule is predicted by a functional fitted without
it and without its isomers. Mean absolute errors in kcal/mol, all functionals
self-consistent in def2-QZVP. "Beyond atoms" is what remains when every element may shift by
a constant. Such shifts repair much of an atomization energy without improving any reaction
between molecules. "Isomers" are the 79 energy differences between isomers in the data,
where the atoms cancel exactly.

| Functional | all | with Li, Be, Na, Mg or Al | others | beyond atoms | isomers |
| --- | --- | --- | --- | --- | --- |
| **this fit** | **1.53** | **1.46** | **1.67** | **1.40** | **1.66** |
| r²SCAN-D3 | 7.17 | 7.43 | 6.67 | 2.03 | 2.23 |
| B97M-V | 10.32 | 10.33 | 10.30 | 2.46 | 2.64 |
| B3LYP-D3 | 4.50 | 4.60 | 4.31 | 1.80 | 2.51 |
| M06-2X | 3.81 | 3.85 | 3.73 | 1.71 | 2.60 |
| ωB97X-V | 5.26 | 4.98 | 5.80 | 2.01 | 2.06 |
| ωB97X-2 | 2.46 | 2.28 | 2.81 | 1.01 | 1.24 |
| revDSD-PBEP86-D3 | 4.47 | 4.38 | 4.63 | 0.80 | 0.97 |

The other functionals' energies are published with the data set. They were not fitted to
it, so this is not a fair ranking; it shows how hard these molecules are. ωB97X-2 and
revDSD-PBEP86 are double hybrids and far more expensive.

### Independent test: W4-17

The functional fitted to all 730 molecules, on the 163 closed-shell molecules of W4-17
([Karton, Sylvetsky and Martin](https://doi.org/10.1002/jcc.24854); energies and geometries from
[ACCDB](https://github.com/peverati/ACCDB)). None of them was fitted. Self-consistent in
def2-QZVP with D3(BJ), in kcal/mol; every calculation converges. Both data sets hold
nonrelativistic electronic energies without vibrations.

| | r²SCAN-D3 | this fit |
| --- | --- | --- |
| mean absolute error | 4.37 | **2.39** |
| median absolute error | 3.23 | **1.66** |
| mean error of the atomization energy | +2.01 | −1.38 |
| beyond atoms | 3.47 | **1.77** |
| 25 pairs of isomers | 2.63 | **1.43** |
| 5 multireference molecules | 7.78 | **3.00** |
| largest error | 26.8 (ClF₅) | 22.7 (C₂) |

73 % of the molecules improve. The fit binds too weakly, and the more so the more
unsaturated a molecule is; Cl₂, F₂, SO₂, C₂Cl₂ and cyclobutadiene become worse than with
r²SCAN. Without the multireference molecules, C₂, BN and Be₂, the error is 3.15 for the 30
molecules with a carbon-carbon bond shorter than 1.42 Å (r²SCAN 4.17) and 1.89 for the other
125 (r²SCAN 4.03).

The cause is open. The fitted molecules differ from these: 37 of the 730 have such a bond,
and only 15 consist of C, H, N and O alone, against 71 of the 163. But that alone does not
explain the weak binding. When the 37 are left out of a fit and predicted (kernel estimate,
r²SCAN's densities), their mean absolute error is 1.4 and their mean error +1.0, too strong
instead of too weak. A functional that also reads the averaged density matrix loses most of
the error of these 30 molecules ([below](#a-nonlocal-input-the-averaged-density-matrix)), so
missing nonlocal information is probably part of the cause.

Published averages over W4-17 include its open-shell molecules, which are left out here, so
they are not comparable one to one.

**What limits the fit.** The same left-out molecules, energies on r²SCAN's densities, all read
from the tables:

| | mean absolute error |
| --- | --- |
| one constant per element, nothing else | 2.06 |
| this functional's form, best smooth correction | 0.85 |
| any smooth function of `(r_s, s, α)` | 0.81 |
| fit without the gain, `λ = 0.001`, without the stability wall | 0.93 |
| fit without the gain, `λ = 0.01`, with the wall | 1.15 |
| this fit, `λ = 0.003`, gain included | 1.05 |

The second and third line are kernel estimates, not functionals; the fit script prints the
third. The last three share the interpolation error of the mesh: evaluated exactly and
self-consistently, this fit has 1.53, not 1.05. On the tables the form of the functional
costs little, and stability and smoothness cost 0.2 to 0.3.
The rest is information a semilocal functional does not have, and data. The third line keeps
falling with more molecules: with 50, 100, 200, 400 and 584 molecules it is 2.20, 1.47, 1.10,
0.90 and 0.82.

The third line is not an accuracy a self-consistent functional can be expected to reach. A
correction this flexible fits the energies by changing the potential strongly. Its estimated
`Δ_M` is about 110 kcal/mol per molecule, against 5.6 for this fit, and the second-order
formula no longer holds for a change that large. The next section repeats the estimate with a
limit on `Δ_M`.

### Does the starting functional matter?

The fit starts from r²SCAN. [Skala](https://arxiv.org/abs/2506.14665) instead multiplies LDA
exchange by a learned factor. The same kernel estimate, learning the difference from other
starting functionals, compares the two choices. Errors on left-out molecules by the number of
molecules fitted, in kcal/mol, on r²SCAN's densities without a limit on `Δ_M`:

| Start | 50 | 100 | 200 | 400 | 584 |
| --- | --- | --- | --- | --- | --- |
| LDA exchange | 24.83 | 5.45 | 1.12 | 0.97 | 0.82 |
| LDA exchange and correlation | 17.69 | 1.61 | 1.08 | 1.02 | 0.81 |
| PBE | 3.14 | 1.55 | 1.09 | 0.95 | 0.81 |
| TPSS | 2.79 | 1.56 | 1.09 | 0.96 | 0.82 |
| r²SCAN | 2.70 | 1.50 | 1.09 | 0.95 | 0.82 |

The r²SCAN line differs from the numbers above for small fits, because the setup does: larger
shifts per element are allowed, since LDA starts thousands of kcal/mol off, and smoothness and
strength are chosen within the fitted molecules.

From about 200 molecules on the start hardly matters here. But with 584 molecules the
corrections to LDA, PBE and r²SCAN all have a `Δ_M` of 106 to 123 kcal/mol; TPSS was not
checked. The smallest error when the average `Δ_M` may not exceed a limit, for 146 left-out
molecules and 584 fitted:

| Start | `Δ_M` ≤ 2 | ≤ 5 | ≤ 10 | ≤ 50 | ≤ 200 |
| --- | --- | --- | --- | --- | --- |
| LDA exchange | 1.76 | 1.33 | 1.14 | 0.88 | 0.82 |
| LDA exchange and correlation | 1.54 | 1.31 | 1.06 | 0.88 | 0.81 |
| PBE | 1.55 | 1.09 | 1.09 | 0.89 | 0.82 |
| r²SCAN | 1.27 | 1.04 | 1.04 | 0.89 | 0.81 |

At a `Δ_M` like that of this fit, r²SCAN is 0.3 better than LDA. Where the molecules give no
information, the start remains: the correction to LDA exchange misses the energy of the
uniform gas by 29 and 38 % of LDA exchange at `r_s` = 5 and 9, the one to r²SCAN by 4 and 2 %.

Limits of this comparison:

- All its energies are read from the tables. What the mesh misses for functions this flexible
  is not known.
- `Δ_M` is measured from r²SCAN's density, which favours r²SCAN. LDA exchange has a `Δ_M` of
  17 before anything is learned.
- The second table uses one split. The best setting was picked on the left-out molecules, and
  `Δ_M` is averaged over 49 of them.
- No functional starting from LDA was run self-consistently, and none had the stability wall.
- It covers 730 molecules and functions of `(r_s, s, α)`. It says nothing about nonlocal
  functionals or about fits to far more data, such as Skala's.

These were single tests; their scripts are not in the repository.

## A nonlocal input: the averaged density matrix

`BoundedMetaGGA(averaged_density_matrix=True)` reads one more number per spin, the
one-particle density matrix averaged over the length of the exchange hole:

    γ_av(r) = ∫ γ_σ(r, r′) (p/π)^{3/2} exp(−p |r − r′|²) d³r′,   p = k_F²/2,  k_F = (6π² n_σ)^{1/3}
    q_σ = tanh(6 (γ_av/n_σ − Q_unif)),   Q_unif = 0.747

`Q_unif` is the value of the uniform gas, so `q` is zero there. The ratio `γ_av/n_σ` does not
change under uniform scaling and reads one spin. It enters only the networks, behind the same
gates and walls, so the [conditions listed in the README](../README.md#what-is-imposed) hold
as before. The average is linear in the density matrix and needs no integrals over pairs of
electrons: it is not exact exchange. In a Gaussian basis the average of a basis function is
again a Gaussian ([`attn_dft.averaged_density_matrix`](../src/attn_dft/averaged_density_matrix.py)).

The idea of such an input is not new. Janesko's Rung 3.5 functionals
([2012](https://doi.org/10.1002/qua.24256), [2017](https://doi.org/10.1039/C6CP08108H)) project
the density matrix onto a model density matrix at every point, and
[Bystrom, Falletta and Kozinsky](https://arxiv.org/abs/2403.17002) learn from nonlocal features
of the density matrix that are quadratic in it.

**The fits.** Both use the 730 molecules, folds and settings of the pilot (`λ = 0.003`), and
`--resolution-weight 0.1`. Their tables are finer: 44 × 56 × 56 nodes for the semilocal
functional, and 36 × 40 × 36 × 32 with the fourth axis `q`. On left-out molecules these tables
miss 0.04 and 0.08 kcal/mol on average, at most 0.19, instead of the pilot's 0.96. The networks
have 802 and 834 parameters.

Self-consistent mean absolute errors in kcal/mol, evaluated at the points of the grid. The
left-out molecules are a random 100 of the 730, the same for all, so the pilot's numbers differ
slightly from those above:

| 100 left-out molecules | r²SCAN-D3 | pilot | semilocal refit | with averaged density matrix |
| --- | --- | --- | --- | --- |
| atomization energy | 6.96 | 1.42 | 0.92 | **0.79** |
| beyond atoms | 2.02 | 1.18 | 1.04 | **0.86** |
| within 1 kcal/mol | 8 % | 40 % | 59 % | **68 %** |

| W4-17, 163 closed-shell molecules | r²SCAN-D3 | pilot | semilocal refit | with averaged density matrix |
| --- | --- | --- | --- | --- |
| mean absolute error | 4.37 | 2.39 | 2.60 | **1.89** |
| median absolute error | 3.23 | 1.66 | 1.76 | **1.05** |
| mean error of the atomization energy | +2.01 | −1.38 | −2.18 | −1.68 |
| beyond atoms | 3.47 | 1.77 | 1.78 | **1.43** |
| 25 pairs of isomers | 2.63 | 1.43 | 1.52 | **0.63** |
| 5 multireference molecules | 7.78 | 3.00 | **2.50** | 4.38 |
| 155 molecules without these, C₂, BN and Be₂ | 4.06 | 2.13 | 2.39 | **1.66** |
| of these, 30 with a short C–C bond | 4.17 | 3.15 | 4.01 | **1.11** |
| of these, the other 125 | 4.03 | 1.89 | 2.00 | **1.79** |

- The density matrix helps where the semilocal fits fail. The mean error of the 30 molecules
  with a short C–C bond goes from −4.01 in the semilocal refit to −0.87. For the other 125 the
  gain is small.
- Compared molecule by molecule, it lowers the error by 0.13 ± 0.08 on the left-out molecules
  and by 0.73 ± 0.19 on the 155 of W4-17. The first difference is not significant.
- The penalty on the mesh error helps the semilocal functional on molecules like the fitted
  ones, by 0.49 ± 0.09, but not on W4-17, where it is worse than the pilot by 0.26 ± 0.11.
- The molecules are still bound too weakly. With the averaged density matrix the largest errors
  are C₂ (−16.0), BN (−11.3), O₃ (−10.9), HClO₄ (−10.5), SF₆ (−10.0) and PF₅ (−7.3). O₃, SF₆ and
  PF₅ are worse than with r²SCAN.

Every calculation in these tables converges.

**Cost.** Energy and potential of one self-consistency step, closed shells, def2-TZVP, one
thread of an M2 Pro, processor time relative to libxc's r²SCAN without the Coulomb part: N₂
2.6 for the semilocal functional and 3.9 with the averages, butane 1.7 and 5.2. The averages thus
cost a factor of 1.5 and 3.0. The machine was busy, so these are rough numbers.

**Limits.**

- W4-17 was not fitted, but it is no longer an independent test of this input: the input was
  chosen after studying the errors on W4-17.
- `λ` was not chosen again. The weight 0.1 was chosen on nine left-out molecules.
- Noncovalent interactions, open-shell molecules and GMTKN55 have not been run.
- `make_acha_uks` and `experiments/check_bounded_mgga.py --scf` do not support the averaged
  density matrix, so the 24 systems of that check have not been run with it.
- The checkpoints are not in the repository.

To build the tables, add `--averaged-density-matrix` to `build_reaction_tables.py`; the fit
then uses the input, and needs an `--atom-cache` file of its own. The script still makes
28 × 32 × 32 nodes for the semilocal functional. The finer mesh of the semilocal refit was set
in Python.

### Independent test: reaction barriers

The fits contain atomization energies only, and barriers played no part in choosing the
averaged density matrix. Barriers therefore test both refits independently.

- **CRBH20** ([Yu, Sarrami, O'Reilly and Karton](https://doi.org/10.1016/j.chemphys.2015.07.005)):
  20 cycloreversions of heterocyclic rings, ten with oxygen and the same ten with sulfur.
  W1-F12 and W1w reference energies and geometries from
  [ACCDB](https://github.com/peverati/ACCDB).
- **RDB7** ([Spiekermann, Pattanaik and Green](https://doi.org/10.1038/s41597-022-01529-6),
  [data](https://zenodo.org/record/6618262)): almost 12,000 reactions of H, C, N and O with up
  to seven heavy atoms. 50 forward barriers were drawn at random, at most one per starting
  molecule and none with a structure of GMTKN55. The references are CCSD(T)-F12a/cc-pVDZ-F12
  energies without vibrations, from the published outputs; the barriers in the published table
  include zero-point energies. They range from 37 to 133 kcal/mol.

None of the 140 structures is among the 730 fitted molecules. Before the run on RDB7 we
required the averaged density matrix to beat both r²SCAN-D3 and the semilocal refit by more
than twice the standard error of the difference. It does.

Self-consistent in def2-QZVP with D3(BJ), errors in kcal/mol; every calculation converges:

| CRBH20, 20 barriers | r²SCAN-D3 | pilot | semilocal refit | with averaged density matrix |
| --- | --- | --- | --- | --- |
| mean absolute error | 6.29 | 8.35 | 7.57 | **2.31** |
| mean error | −6.29 | −8.35 | −7.57 | −2.31 |
| largest error | −8.06 | −9.96 | −9.58 | −3.69 |

| RDB7, 50 random barriers | r²SCAN-D3 | semilocal refit | with averaged density matrix |
| --- | --- | --- | --- |
| mean absolute error | 4.54 | 3.96 | **1.90** |
| median absolute error | 4.47 | 3.88 | **1.49** |
| mean error | −4.30 | −3.90 | −1.43 |
| largest error | −14.70 | −8.84 | −5.68 |
| 35 transition states with `T1` ≤ 0.02 | 3.72 | 3.31 | **1.60** |
| 15 transition states with `T1` > 0.02 | 6.46 | 5.45 | **2.60** |

- Reaction by reaction on RDB7, the averaged density matrix lowers the error by 2.05 ± 0.24
  against the semilocal refit (44 of 50 improve) and by 2.64 ± 0.43 against r²SCAN-D3 (40 of
  50). On CRBH20 the differences are 5.25 ± 0.13 and 3.98 ± 0.22, over the ten pairs of rings.
- The semilocal refit is not reliably better than r²SCAN-D3: 0.59 ± 0.33 better on RDB7, not
  significant, and 1.27 ± 0.23 worse on CRBH20.
- Barriers are still too low on average, the usual sign of missing nonlocal exchange.
- `T1` of the coupled-cluster calculation warns of multireference character. The averaged
  density matrix helps in these transition states, unlike in the five multireference molecules
  of W4-17.

**Limits.** All reactions are neutral, closed-shell and small, and CRBH20 has one type only. 50
reactions fix the error on RDB7 to a few tenths of a kcal/mol. The pilot was not run on RDB7. For CRBH20,
r²SCAN's closed-shell solutions of all 20 transition states are stable (def2-SVP), and a finer
grid changes two barriers checked by less than 0.1; neither was checked for RDB7. The 50
reactions, and others with the same starting molecules, are kept out of later fits.

## Accuracy of the approximations

In kcal/mol of atomization energy unless noted.

| Approximation | Compared with | Largest deviation |
| --- | --- | --- |
| r²SCAN-D3 energies computed here | published with the data; all 730, after a constant per element | 0.05 |
| def2-QZVP | aug-cc-pV5Z; H₂O, N₂, CO, F₂, HCN | 0.63 |
| def2-QZVP | def2-QZVPPD; CH₃COOH, CH₃SO₂Cl, SiH₃OPH₂ | 0.13 |
| def2-TZVPP, not used | def2-QZVPPD; the same three | 1.99 |
| fitted Coulomb energy | exact integrals; H₂O, N₂, CO, HCN | 0.10 |
| grid level 3 | level 5; all eight | 0.06 |
| coarse grid for self-consistency | tight calculation; total energy of all eight | 0.004 |
| mesh instead of grid | direct evaluation; `δE` of metal-rich molecules, smooth functional | 0.13 |
| mesh instead of grid | direct evaluation; left-out molecules, all 730, this fit | 7.87 (0.96 on average) |
| gain of self-consistency, second order | change by self-consistency; left-out molecules, all 730, this fit | 2.25 (0.34 on average) |
| axis of symmetry in atoms | grid level 5; `E_x` and `E_c` of He–Ar | 0.021 mEh (Ar 0.033) |

## Test with known reference values

Reference data of another functional test the code, since a meta-GGA can reproduce them. 69
molecules of H, C, N, O, F, Si, P, S and Cl with up to five heavy atoms received the
atomization energies of TPSS. In four-fold cross-validation on fixed densities, read from
the tables, without the atomic term and the wall, the error falls from r²SCAN's 4.18
kcal/mol to 0.84, 0.46, 0.30 and 0.28 for `λ` = 0.1, 0.01, 0.001 and 0.0001. The kernel
estimate gives 0.07.

## Running it

```bash
D=work/tae25
PYTHONPATH=src python scripts/download_tae25.py --split valid --output-dir $D
# tables of every molecule and atom
PYTHONPATH=src python scripts/build_reaction_tables.py \
  --molecules $D/msr-acc_tae25_valid.zip --work-dir $D/tables --output $D/valid.pt
# the fit, with cross-validation
PYTHONPATH=src python scripts/fit_reactions.py --dataset $D/valid.pt \
  --atom-cache $D/atoms.pt --output stage2.pt
# self-consistent errors of left-out molecules, and a check on 24 atoms and small molecules
PYTHONPATH=src python scripts/evaluate_reactions.py --checkpoint stage2.pt --left-out \
  --dataset $D/valid.pt --tables $D/tables --output errors.pt
PYTHONPATH=src python experiments/check_bounded_mgga.py --scf --checkpoint stage2.pt
```

On an Apple M2 Pro the tables of 730 molecules take about an hour with three processes
and 220 MB, one cross-validated fit about 40 minutes on one core, and the self-consistent
check of all molecules 80 minutes with two processes.

Only closed-shell molecules can be tabulated. An interrupted build continues where it
stopped.
