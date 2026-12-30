# Changelog

## Unreleased

### Stage 2: fitting reaction energies
- First fit of `bounded-mgga` to near-exact reaction energies: 730 atomization energies
  of MSR-ACC/TAE25's validation file ([results, equations and checks](docs/stage2_reaction_energies.md)).
  On left-out molecules the self-consistent mean absolute error is 1.53 kcal/mol,
  against 6.91 for r2SCAN-D3; after one constant per element 1.40 against 2.04; between
  isomers 1.66 against 2.23.
- First independent test, the 163 closed-shell molecules of W4-17: 2.39 kcal/mol,
  against 4.37 for r2SCAN-D3.  Molecules with multiple bonds are bound too weakly.
  Open shells and GMTKN55 have not been run.
- Corrected: these errors were first given as 1.10, 1.11, 1.61 and 2.49 kcal/mol.  The
  learned energy was then read from the descriptor mesh, whose interpolation error the fit
  had learned to exploit.  It is now evaluated at the points of the grid.
- `BoundedMetaGGA(averaged_density_matrix=True)`, off by default: both networks also read
  each spin's density matrix averaged over the length of the exchange hole
  (`attn_dft.averaged_density_matrix`).  Not exact exchange.  An exchange-correlation step
  takes 1.5 (N₂) to 3 times (butane) as long.
- Refits on finer tables with `--resolution-weight 0.1`, self-consistent: 0.92 kcal/mol for
  the semilocal functional and 0.79 with the averaged density matrix on 100 left-out
  molecules, against the pilot's 1.42; 2.60 and 1.89 on W4-17, against 2.39.  W4-17 was
  used in choosing the new input.  Multireference molecules get worse with it.
- First tests on reaction barriers, none of them fitted, self-consistent: 20 cycloreversions
  (CRBH20) and 50 random reactions of RDB7.  With the averaged density matrix the errors are
  2.31 and 1.90 kcal/mol, against 6.29 and 4.54 for r2SCAN-D3 and 7.57 and 3.96 for the
  semilocal refit.  Barriers are still too low on average.
- `fit_reactions.py --only-fold` and `--molecular-gain`; `build_reaction_tables.py
  --averaged-density-matrix` and `--orbitals-from`.
- `scripts/build_reaction_tables.py`, `scripts/fit_reactions.py` and
  `scripts/evaluate_reactions.py`: tables of every system, the fit with cross-validation,
  and self-consistent errors of left-out reactions.
- `attn_dft.response`: what a functional gains by finding its own density, to second
  order, as one table per system.  The fit adds it to the energies on r2SCAN's densities.
  Without it the fit prefers functionals whose errors are small on fixed densities and
  about half as large again once self-consistent (1.42 and 2.07 kcal/mol).
- `attn_dft.stability`: whether fast oscillations of the orbitals lower the energy of a
  meta-GGA, so that it has no minimum.  The first fits did this: small errors on fixed
  densities, and self-consistent energies that kept falling with the basis.  The fit now
  carries a wall against it, and `experiments/check_bounded_mgga.py --scf` prints the
  electrons concerned and the energy gained by self-consistency.
- `attn_dft.descriptor_mesh`, `attn_dft.reaction_tables`: a closed-shell molecule
  becomes weights on a fixed mesh in `(r_s, s, α)`, about 100 kB, within 0.13 kcal/mol
  of the direct evaluation for a smooth functional.  For the fitted one the difference is
  0.96 on average and 7.9 at most; `fit_reactions.py --resolution-weight` penalizes it,
  which the pilot did not use yet.  Free atoms are kept on about a thousand points around their
  symmetry axis.  D3(BJ) dispersion energies are added with r2SCAN's parameters
  (`pip install dftd3`).
- `attn_dft.reaction_fit`: Levenberg-Marquardt with geodesic acceleration on all 802
  parameters, one-sided terms, and an estimate of how well a smooth meta-GGA correction
  of any form predicts left-out reactions.
- Test with TPSS atomization energies of 69 molecules as references: molecules left out
  of the fit are predicted to 0.3 kcal/mol, against 4.2 for r2SCAN, with
  energies read from the tables.
- Fixed: `validate_reaction_dataset` refused grids with negative weights, which
  PySCF's pruned grids have at levels 0, 2 and 3.
- `scripts/train_acha.py --architecture bounded-mgga`.

### Phase A: r2SCAN-anchored production functional
- New default architecture `bounded-mgga` (`attn_dft.bounded_mgga.BoundedMetaGGA`).
  Untrained it is r2SCAN: within 3e-14 Eh of libxc on H₂O, N₂, CO, OH, O₂ and
  NO, and within 5e-10 on LiH, Li and H.  Training moves it only inside fixed
  walls:
  - exchange per spin, `F_σ = F^r2 / (1 + (1 − F^r2/U)(e^{−δ} − 1))`, which is
    `U σ(logit(F^r2/U) + δ)`: `0 < F ≤ U(s_σ)`, the bathtub bound of a
    normalized hole no deeper than the exponentially averaged spin density;
    then the per-spin Lieb–Oxford cap 1.758;
  - correlation `e_c = e_c^r2 exp(D G_c tanh net / (1 + (s/4)^4))`, `D = 1`;
  - the learned correlation never takes `e_xc` below `min(w_∞, e_x + e_c^r2)`.
  Both gates vanish to fourth order in the gradient, so the uniform gas, μ and
  β hold for any parameters; single-orbital exchange stays r2SCAN's.  Tested
  for random parameters: uniform gas, one and two electrons, all bounds, spin
  swap, uniform scaling of exchange, the high-density limit of correlation
  (γ to 10⁴), T_c ≥ 0, float32, and finite potentials at vacuum edges.
- `attn_dft.r2scan`: r2SCAN in PyTorch, matching libxc 7 pointwise: energies to
  1e-13 and potentials to 1e-11 of their largest value.  Three constants take
  libxc's digits (β, χ∞, and 2.363 for the paper's 2.3631).
- Network 16 × 2 by default (`DEFAULT_NETWORK`): fitted from r2SCAN to SCAN with
  three seeds, 16 × 1 let correlation absorb 9 mEh of exchange error; 16 × 2 closed
  ~85 % of the exchange gap through exchange.  Energy and potential cost
  2.6 µs per point on one thread in float64 and 1.6 in float32, against 17
  for `semilocal-ac`.  Grid error at level 4 for random parameters: within
  0.05 mEh on benzene (r2SCAN 0.04).
- `semilocal-ac` and `hole` remain loadable; checkpoints record the architecture.
- Stage 1 rebuilt for `bounded-mgga` ([equations and results](docs/stage1_reference_energies.md)):
  Hartree–Fock exchange and exact correlation of the atoms He–Ar, fitted
  separately per electron, with the cations Li⁺–Ar⁺ held out, and a penalty
  that keeps atomization energies at r2SCAN's. Over three seeds the RMS error
  of `E_x + E_c` falls from 14.3 to 5.4 mEh on fitted species and from 18.1 to
  9.5 on the cations; three unseen molecules' atomization energies move by 1.4
  kcal/mol on average. Without the penalty ten molecules moved by 4–39
  kcal/mol. Fractional spin is now a diagnostic.
- `scripts/pretrain_exact_conditions.py` takes `--seed` (it never set one, so
  no earlier Stage 1 run was reproducible) and `--case-cache`.
- README and `docs/methods.tex` now describe `bounded-mgga`.  The paper's main
  text and title are new.  The derivations of `hole` and `semilocal-ac` moved to
  appendices, after one that says why they were replaced.
- `experiments/check_bounded_mgga.py` measures the conditions in the paper's
  Table II and compares exact exchange with the wall `U(s)`.
  `experiments/benchmark_libxc.py` now times `bounded-mgga`.
- Limits found on the way: `U(s)`, the pointwise Lieb–Oxford cap and the
  strong-coupling floor are model constraints, not theorems.  `T_c ≥ 0` is not
  guaranteed, though none of 100 random parameter sets violates it for He or H⁻.
- Fixed: the Stage 1 functionals collapsed self-consistently for Li and Be⁺.  The
  learned terms read `α`, whose derivative grows as `n_σ^{-5/3}` in a tail, so `v_τ`
  fell below −1, where the kinetic energy operator changes sign.  They now read
  `(τ − τ_W)/(τ_unif + 0.3 τ_W)`, each spin's inputs to the correlation carry its
  share of `τ_unif`, and the learned correlation fades at large `s`.  All three
  retrained functionals converge for 24 systems in two bases and both precisions
  (`experiments/check_bounded_mgga.py --scf`).  With noise of 0.3 on every weight 138
  of 144 runs converge, against 99 before.  The untrained functional is unchanged.
  Parameters trained before this change are refused: run Stage 1 again.
- Fixed: self-consistent runs in float32, for all three architectures.  They
  stopped at the first Fock matrix, because `∂α/∂n` was formed through
  `(τ/n^{5/3})/n^{5/3}`, which overflows below n ≈ 1e-17.  The invariants are now
  evaluated from `|∇n|/n`, `τ/n` and `n^{-1/3}`, and the float32 vacuum floor is
  1e-15.  Grid weights that round to zero in float32 (benzene has some on every
  grid) no longer raise an error, the energy is summed over the grid in float64,
  and `conv_tol` defaults to 1e-7 in float32.  With `bounded-mgga`, energies
  agree with float64 to 3 µEh, except for C, O and F atoms, which scatter by 6
  to 22 µEh in any precision.  The two older architectures agree as closely
  untrained, but with perturbed parameters their float32 energies come out up to
  1.1 mEh lower (N₂, NO, H₂O), as they did before this change.  Use float64 for
  them.
- Fixed, in every precision and architecture: where a spin channel holds one
  orbital, `α_σ` is zero up to rounding, and a clamp dropped its derivative at the
  half of the grid points where rounding made it negative.  Energies and occupied
  levels were right.  Virtual levels of He, H₂ and Li came out 0.01–0.08 Eh too
  low; they now match libxc's r2SCAN.
- Fixed, in float64 too: noise in a density matrix can make one spin density
  slightly negative in a tail, and the potential of `bounded-mgga` was then NaN.
  Li stopped from a starting guess with errors of 1e-9.  A negative spin density
  now counts as zero, as in libxc.
- Corrections to two entries below.  In the older architectures the bound on the
  network output, not the constraint rows, limits the gradient coefficient of
  exchange.  The finite high-density limit holds for `hole` only: in
  `semilocal-ac`, `E_c` diverges logarithmically for every parameter value.

### Changed (Phase 1 of the November 2026 review)
- The learned terms are gated by `(1 − θ)` only; the energy blend's `G` already
  removes them at the uniform gas.  The second-order gradient coefficient of
  exchange, previously frozen at 0.050 for every parameter value, is now
  learnable.
- Exchange-only mode imposes `e_x^σ ≤ 0` (the energy moment of the
  non-positive exchange hole).  This keeps the learnable gradient coefficient
  in roughly `[−4, 1.2]`; exact is 0.1235.
- Correlation deviations carry `r_s/(1 + r_s)`, so their energy stays bounded as
  the density is compressed (finite high-density limit).
- The default `nonlocal_mode` is `local`; neither nonlocal block has yet been
  shown to help.
- Exchange-only mode skips the unused correlation encoder and heads: about 12%
  faster per grid point for `SemilocalACFunctional`.

### Cheaper constraint layer
- Same functional, same numbers: energies agree with the previous version to
  1e-13 Eh and potentials to 3e-11 (relative) on N₂ and OH, for the untrained
  model and for randomized parameters.
- The same-spin prior is the Fermi element plus `A ×` a fixed null direction,
  so its values on the 48 positivity rows are two constant vectors.  The two
  `[N, 48] × [48, K]` contractions per spin channel that recomputed them, and
  the masked clip over all 48 rows, become one affine expression and a gather
  over constant index sets.
- The soft feasible step and the averaged-density ratio `sinh(z)/z` form their
  first derivatives in the forward pass (closed forms, checked against
  autograd to 1e-13 and 1e-9).  The first backward pass is one multiply;
  second derivatives (the coupling-constant curve penalty) come from autograd
  on the reference expressions, so they are exact.  Without gradients the
  plain expressions run.
- Exchange-only mode no longer builds the opposite-spin on-top value, cusp
  ratio, equality rows and seed that it discarded; its `cusp_residual` is 0.
- `RadialHoleResult.min_pair_factor` is computed on first access, still
  directly from the final coefficients.
- New derived buffers are non-persistent: the state dict is unchanged and a
  checkpoint written before this change loads strictly.
- Energy plus potential, N₂/def2-SVP (`experiments/benchmark_libxc.py`, both
  versions run alternately on the same, loaded machine): one thread
  37.2 → 18.4–19.2 µs per point, six threads 16.6–21.9 → 9.7–9.8; forward
  only 16.7–18.9 → 9.7–10.4.  H₂O SCF 9.4–10.9 → 6.0–6.5 s on one thread,
  same energy and the same seven cycles.  The remaining cost is spread over
  the network, the step and the ratio; no single item dominates.

### Narrower default network
- The default network is two hidden layers of 32 (was 3 × 128; `train_acha.py`
  defaulted to 3 × 256).  Fitted pointwise to SCAN's energy density on N₂,
  H₂O, CH₄, HF and C₂H₂ for 400 steps, 2 × 32 and 2 × 64 matched 3 × 128 (mean
  |ΔE_xc| 15.0 and 22.1 against 26.5 mEh, one seed each); one hidden layer
  underfit (110–122 mEh).
- Energy plus potential, N₂/def2-SVP: 41.9 → 21.2 µs per point on one thread,
  19.7 → 9.0 µs on six; H₂O/def2-SVP SCF 11.2 → 3.1 s (PBE 0.3 s).
- Below this width the cost no longer falls: the constraint machinery is a
  floor of about 15 µs per point on one thread, so 10× SCAN needs a cheaper
  constraint layer, not a narrower network.

### Real two-electron densities and the averaged-density bound (Phase 1)
- Stage 1 adds He, H⁻ and H₂ (R = 1.4011) at their Hartree–Fock densities
  (aug-cc-pVQZ, PySCF grid level 2; skipped without PySCF).  For a
  two-electron singlet `E_x = −E_H/2` at any density, so the targets
  `−E_H/2 + E_c` (conventional `E_c`: −42.04, −39.82, −40.85 mEh) are exact up
  to the HF-versus-exact density difference.  Stage 1 also fits the model's
  exchange to `−E_H/2` (`exchange_weight=1.0`).  `E_c` is reported for them.
  - After 300 epochs: correlation −43.2, −41.8, −45.2 mEh (untrained −112,
    −74, −95).
  - The exchange errors (−4.9, −6.9, −2.4 mEh) do not move, and cannot: with
    the hydrogenic mean pinned, `F(s)` shifts these energies by at most 0.65,
    0.68 and 0.32 mEh.  The single-orbital exchange error is structural for a
    semilocal `F(s)` at `α = 0`.
  - The monotonicity penalty acts on the small hydrogenic grids only; on the
    HF grids its second derivatives made an epoch 25× slower.  Stage 1 now
    costs about 0.8 s per epoch.
- Same-spin positivity is pair-density positivity against a semilocal
  averaged density, `ḡ ≥ 1 − sinh(z)/z`, `z = 2 s_σ k_F u` (the exponential
  tangent to `n_σ`), and `g″(0) ≥ −(4/3) s²`.  It reduces to `ḡ ≥ 0` at
  `s = 0`.  The exact hydrogen exchange hole, which the local bound excluded
  beyond 1 bohr (by 5.7× at 3 bohr, 565× at 6), now satisfies it at every
  radius.  `min_pair_factor` reports the margin above this bound.

### Single-orbital exchange and AC monotonicity (Phase 1, items 1 and 4)
- Exchange is learnable where a spin channel holds one orbital
  (`α_σ = 0`): `F(s) = F₁ + R Σ_j tanh(c_j)/4 (t^j − m_j)`, `t = s/(1+s)`,
  with `m_j` the hydrogenic means.  Every hydrogenic density, and every
  two-electron hydrogenic singlet, stays exact for any parameters (to
  `1e−9` Eh in the tests); `F` stays in `[1.0325, 1.2993]`, the upper end being
  the bathtub bound.  Previously `F = F₁` was frozen over all of He and H₂ and
  31–41% of the XC weight of H₂O and N₂.  New submodule
  `LocalRadialHoleTransport.single_orbital`, zero-initialized.
- `attn_dft.adiabatic`: the functional's own `W_λ = ∂_λ[λ² E_xc[n_{1/λ}]]`
  from density scaling (exact: flat at `E_x` for pure exchange), and a
  monotonicity penalty.  The untrained functional is monotone; random
  parameters of size 2 broke it in 2 of 36 curves.  Stage 1 applies the penalty
  on He and H⁻ (`monotonicity_weight=1.0`), at about 6× the epoch cost.
- `exchange_deviation_scale` is now a model-config key and a `train_acha.py`
  flag.

### Adiabatic connection and Stage 1 (Phase 1, items 4, 5 and 7)
- Removed the λ-curve head (`lambda_nodes`, `lambda_head`,
  `attn_dft.lambda_curve`).  Only one scalar of its outputs reached the energy,
  and in paired seeds it tied an attention-free control at 3.2× the training
  cost.  A checkpoint with `lambda_nodes > 0` is now refused with a clear
  message.
- Removed the three-point (ISI) anchor and descriptor.  Its weak-coupling slope
  is −0.075 Eh per electron at every `r_s` (16–55% too little correlation for
  0.5 ≤ r_s ≤ 10), hard blending worsened atomization energies 34.2 → 44.8
  kcal/mol, and the learned weight stayed near zero.  The interpolation field
  now has seven inputs; `isi_mixing` is gone, so older `semilocal-ac`
  checkpoints do not load.
- Stage 1 fits fractional spin jointly with two-electron singlets He and H⁻
  (doubly occupied hydrogenic 1s, exact exchange `−5ζ/8`, exact `E_c`).  The
  two have identical semilocal variables but need −65 and −40 mEh of
  correlation.  Over 300 epochs, fractional spin alone drove `E_c(He)` from
  −114 to −193 mEh (exact −42); the joint fit gives −46.
  `pretrain_exact_conditions.py` prints `E_c(He)` and `E_c(H⁻)` before and
  after.  The parameter-independent `x = 0` fractional-spin case is dropped.
- C¹ instead of C⁰: the minimum in `w_∞^eff` and the clamp of the Φ anchor
  are rounded over a narrow window and equal the hard versions outside it.
  `α ≥ 0` stays a clamp: it is exact and only removes rounding.

### Hole constraints (Phase 1, item 2)
- Same-spin contact: zero slope is now an exact equality (the pair density of
  two same-spin electrons starts at `u²`), and with `g(0) = g′(0) = 0` the
  contact curvature row `Σ C_k B″_k(0) ≥ 0` is imposed; `B″_k(0)` is analytic
  for every basis family.
- Positivity nodes cluster at contact (`x_m = 24 t_m²`).  On a dense grid of
  6001 points the untrained same-spin hole is non-negative everywhere (was
  −0.022 at x ≈ 0.29) and random parameters leave `ḡ ≥ −8e−4` (was −0.38).
  `tests/test_hole_constraints.py` checks this on every run.
- Opposite-spin correlation sign: `C^os·μ ≤ 0`, i.e. `e_c^os ≤ 0` (random
  parameters gave `E_c = +3 Eh` for N₂).
- The same-spin scale is fixed at `ℓ_σ = 1`.  A learned `ℓ_σ` only stretched
  the learned correction, which the multi-width basis already spans, and the
  prior `1 − f(ℓx)²` lies in the basis only at `ℓ = 1`: its least-squares fit
  went to `ḡ = −0.70` at `ℓ = 0.61` and moved the prior energy by up to 15%.
  The same-spin prior is now the Fermi element exactly, and its equality rows
  and null-space projector are constants.  The `scale_head` parameter is gone
  (`opposite_scale_head` remains), so older checkpoints of the hole model do
  not load.
- Consequence: the untrained hole is exact Slater exchange, so its gradient
  coefficient is 0, not the 0.050 previously reported; that value was the 2.4%
  fit error of the old seed.
- Fixed: `fermi_hole_shape_factor` clamped `x³` at `1e−8` and returned
  `f ≈ 0.01` instead of 1 for `1e−3 ≤ x < 2e−3`; it now switches to a
  four-term series below `x = 0.05` (error < `1e−13`).
- Speed: 37.2 → 26.8 µs per point for energy plus potential (−28%), −34% in
  the exchange sub-model, from the constant same-spin prior and projector.

### Performance (Phase 1, item 8)
Every change below is an exact rewrite: energies agree with the previous code
to `4e-15` Eh and potentials to `7e-12` relative, and SCF energies to `1e-10` Eh.
- Exact operations in the model: closed-form 2×2 Gram solves instead of batched
  LAPACK, integer powers by repeated squaring in the feasible step, one cube
  root per density in the invariants, and invariants computed once and shared
  with the exchange sub-model.  Single thread: 42.3 → 37.4 µs per point for
  energy plus potential (−12%), and −16% in the exchange sub-model.
- PySCF adapter: AO values are evaluated once per SCF and reused while they fit
  in half of `mol.max_memory`.  The XC matrix needs two matrix products per spin
  instead of thirteen.  A pointwise model (`model.pointwise`, true without a
  nonlocal block) is evaluated in blocks of `block_size` points (default
  16384), so memory scales with the block, not the grid.  Benzene/def2-SVP SCF:
  peak memory 9.5 → 2.3 GB, wall time 15–30% lower.
- `grid_functional_derivatives(..., block_size=...)` exposes the same blocked
  evaluation; it is ignored for nonlocal models.

The remaining cost is about 40% network and 60% constraint machinery (the
analytic Fermi-hole seed at 48 nodes per spin and the feasible step), roughly
40× libxc SCAN per point.  Reaching the review's 10× target needs a
modelling decision: a narrower network, a float32 network, or a tabulated
seed.

## 0.1.0 — first public release

Research code: a trainable functional core. No trained parameters are released
and no benchmark accuracy is claimed.

### Added
- Constraint-exact local XC hole (`ACHARadialHoleFunctional`) and the
  adiabatic-connection functional built on it (`SemilocalACFunctional`, default).
- Optional nonlocal blocks: the atom-centred AttF block of Kulaev et al.
  (AI4X 2026) and a measure-weighted density attention.
- PySCF self-consistent adapter (`make_acha_uks`), three-stage training scripts,
  MSR-ACC/TAE25 data preparation, and a CPU benchmark against libxc
  (`experiments/benchmark_libxc.py`).
- Apache-2.0 licence, `CITATION.cff`, and CI on Python 3.10 and 3.12.

### Fixed before release (November 2026 review)
- Negative quadrature weights of PySCF's pruned grids are kept; grids are
  checked against `Tr[DS]`.
- No NaN potentials for randomized parameters.
- `Φ` is anchored on correlation, so correlation is not clamped to zero in
  single-orbital regions.
- One-electron exchange is exact for every hydrogenic density (a `1 − G` blend
  leak cost `0.125·Z` mEh).
- The two-electron SCE co-motion map is the optimal anti-monotone map.
- The one-electron indicator and the positivity step are smooth.
- Checkpoints and datasets load with `weights_only=True`; the full unpickler
  needs `--trust-checkpoint`.
- Documentation states which conditions are exact theorems and which are model
  constraints, and credits prior work by name.

### Known limitations
See the Limitations sections of `README.md` and `docs/methods.tex`.
