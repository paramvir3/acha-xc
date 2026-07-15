# Physics Equation Audit

Audit date: 2026-07-05.

## v3 Corrective Audit

The recommended path is now `ACHALowRankFunctionalCore`, not dense v2
transport. Its checked statements are deliberately narrower:

- Pair marginals are enforced per coupling-constant quadrature node in fixed
  integer-spin sectors and checked after Sinkhorn iteration.
- Fractional-spin and fractional-electron ensembles are rejected; no incorrect
  finite-grid pair count is silently interpreted as an ensemble theorem.
- The direct grid operator uses physical off-diagonal `1/r` values and a
  volume-equivalent uniform-sphere self-cell average. This has exact discrete
  coordinate scaling, but is not claimed to be an exact continuum Becke-cell
  integral.
- In PySCF, v3 uses `E_xc = E_pair - E_H` and `V_xc = V_pair - J`, so the
  Hartree subtraction is the host physical Coulomb matrix.
- The correct cusp condition is `g'_lambda(0) = lambda g_lambda(0)`. The code
  tests the averaged slope `sum_q w_q lambda_q g_lambda_q(0)` and does not
  claim that low-rank transport alone proves the post-normalization continuum
  cusp.
- Low-rank transport and latent attention avoid dense pair storage. The direct
  Coulomb contraction remains `O(N_grid^2)` time; a validated RI/FMM backend is
  still required for a speed claim against production semilocal implementations.

## Source Basis

- `235_Distance_weighted_self_att.pdf`
- `398_Towards_Data_Driven_Nonloc.pdf`
- `BOOK=dft_an_advanced_course.pdf`
- Skala paper and public implementation notes
- Perdew-style DFT constraints used as design criteria: exact spin scaling,
  uniform-density exchange recovery, XC-hole charge conservation, and correct
  long-range noncovalent behavior

## Verdict

The package now has two ACHA-XC generations. `ACHAFunctionalCore` is v1: a
constrained enhancement backbone plus a normalized attention residual to the
coupling-constant-averaged exchange-correlation hole. `ACHAXCHoleFunctionalCore`
is v2: a spin-resolved pair-density-first functional.

The backbone implements the spin-density Slater exchange prefactor

```text
e_CE(r_i) =
-3/4*(6/pi)^(1/3)
* (rho_up_i^(4/3) + rho_down_i^(4/3))
* F_theta(r_i)
```

with `0 < F_theta < 2`. The shared enhancement branch is evaluated in both
spin orders and averaged, giving exact spin-label symmetry by construction.

The new ACHA residual-hole term implements

```text
Delta h_ij = g_i * (A_plus_ij - A_minus_ij)
```

where each attention distribution is normalized with the molecular quadrature:

```text
sum_j w_j A_plus_ij = sum_j w_j A_minus_ij = 1.
```

Therefore

```text
sum_j w_j Delta h_ij = 0
```

for every source grid point `i`, up to floating-point precision. This is the
central physical improvement over a free neural pair correction: the model may
redistribute the residual XC-hole shape, but it cannot change the integrated
residual-hole charge.

The v2 pair-density object implements

```text
Gamma[i,s,j,t] = w_i w_j Pbar^{s t}(r_i,r_j)
```

with spin-block marginals

```text
sum_j Gamma[i,s,j,t] = w_i n_{i,s} (N_t - delta_{s,t}).
```

The XC hole is derived, not freely predicted:

```text
h_xc^{s t}(r_i,r_j) = Gamma[i,s,j,t] / (w_i w_j n_{i,s}) - n_{j,t}.
```

Therefore

```text
sum_j w_j h_xc^{s t}(r_i,r_j) = -delta_{s,t}
sum_{t,j} w_j h_xc^{s t}(r_i,r_j) = -1
```

for every positive-density source grid point, up to floating-point precision.

## Fixes Made In This Audit

1. Added `NormalizedResidualHoleAttention`, which constructs the residual
   XC-hole correction as a signed difference of two positive weighted attention
   distributions.

2. Changed residual-hole row normalization from a denominator offset to exact
   division by the quadrature row norm, with explicit validation that each row
   contains positive quadrature weight. For well-defined positive quadrature
   rows, this makes `sum_j w_j A_ij = 1` exact rather than slightly biased
   below one.

3. Added `ACHAFunctionalCore`, with total energy

   ```text
   E_xc = E_CE + lambda_h E_hole + alpha E_HF_x + E_disp.
   ```

4. Corrected the ACHA result bookkeeping so `semilocal_xc_energy` is the
   constrained-enhancement energy only. The nonlocal residual-hole contribution
   is returned separately as `hole_residual_energy`.

5. Updated the README and methods manuscript to make ACHA, not the older
   constrained-only core, the main documented method and PySCF checkpoint path.

6. Added tests for weighted residual-hole normalization, zero residual-hole
   charge, the pair-energy formula, zero-residual initialization, invalid
   quadrature/cutoff handling, ACHA spin-swap invariance, finite gradients, and
   ACHA energy-component assembly.

7. Added `SpinResolvedPairDensityTransport` and `ACHAXCHoleFunctionalCore` as
   v2. This constructs a positive spin-resolved pair mass with exact discrete
   marginals, pair symmetry, same-spin diagonal exclusion, a derived full XC
   hole, exact same-spin uniform-gas Fermi exchange-hole baseline,
   range-separated SR/LR Coulomb channels, LSDA/PZ81 uniform-gas energy
   calibration, and one-electron self-interaction cancellation.

8. Added tests for v2 spin-block marginals, pair symmetry, nonnegativity,
   same-spin on-top exclusion, spin-resolved and total hole charges,
   one-electron `E_xc=-E_H`, uniform-gas LSDA recovery, spin-swap invariance,
   strict positive quadrature validation, finite gradients, and full-grid
   autograd `v_xc` derivatives against finite differences.

9. Added the no-QMC v2 physics tightening: explicit fractional-spin hole-charge
   targets, an analytic opposite-spin UEG cusp prior, exact zero initialization
   of both pair and cusp residual gates, optional screened pair support, and a
   generalized-KS AO matrix assembly utility for PySCF-style integrations.

## Equation-by-Equation Comparison

| Source or design equation | Implementation | Status |
| --- | --- | --- |
| 2025 Eq. (2): `E_xc = integral rho eps_xc dr + alpha E_x^HF` | `integrate_xc_energy` | Matches. |
| 2025 Eq. (3): `a_i = [D_i * SoftMax(q_i K^T/t)] V` | `DenseDistanceWeightedSelfAttention` | Matches the dense tensor equation. |
| 2025 distance kernel `f(d)=exp(-0.5 d^3)`, `R_attn=2.3` Bohr | `exp_cubic_distance_kernel`, default cutoff 2.3 | Matches. |
| 2025 per-atom windowing and normalization speedup | Not in dense block | Deliberate omission; requires atom-grid ownership metadata. |
| 2025 input features `x1`, `x2`, `x3` | `preprocess_2025_features` | Matches with numerical clamps. |
| 2025 printed kinetic denominator with a minus sign | Optional `published_minus` mode | Exposed literally, but not default because it is singular at `zeta=0` and spin-label asymmetric. |
| 2025 stable kinetic denominator | Default `stable_plus` | Physics-corrected default, aligned with the 2026 plus denominator. |
| 2025 postprocessing `eps_xc=f_sigma+f_beta` | `paper2025_postprocess` | Matches. |
| 2026 Eq. (1): hybrid form | `integrate_xc_energy`, B3LYP branch assembly | Matches the energy form. |
| 2026 Eq. (2): dense nonlocal integral | `NonlocalIntegralAttention` | Matches. |
| 2026 Eqs. (3)-(5): random Fourier/linear attention | Not implemented | Deliberate omission; paper reports SCF instability for this route. |
| 2026 Eqs. (6)-(13): AttF downsample/gate/upsample | `AtomCenteredFactorizedAttentionBlock` | Scalar-output specialization, symmetry-correct for scalar XC densities. |
| 2026 Appendix A exchange features | `preprocess_2026_exchange_features` | Matches with clamps. |
| 2026 Appendix A correlation features | `preprocess_2026_correlation_features` | Matches after the previous audit's epsilon-placement correction. |
| 2026 Appendix B bounded output `2/(1+exp(-x/2))` | enhancement branch decoders | Matches. |
| 2026 Appendix B B3LYP enhancement equations | `enhanced_b3lyp_energy_density` | Matches conventional B3LYP coefficient form. |
| Skala constrained scalar prefactor | `constrained_enhancement_energy_density` | Matches the spin-density Slater prefactor. |
| Skala spin-order invariant feature evaluation | `preprocess_constrained_enhancement_features` plus branch averaging | Matches the symmetry principle. |
| Skala nonlocal message-passing layer | Replaced by attention/AttF plus ACHA residual-hole attention | Deliberate non-message-passing design choice. |
| Skala weighted reaction loss | `skala_weighted_reaction_energy_loss` | Matches the weighted reaction-energy form. |
| Adiabatic-connection XC-hole energy | `NormalizedResidualHoleAttention.energy` | Implemented as a finite-grid residual pair integral with softened Coulomb kernel. |
| Residual-hole zero-charge condition | `weighted_normalize_rows` and `delta_hole` construction | Enforced exactly for positive quadrature rows. |
| Full spin-resolved pair-density marginals | `SpinResolvedPairDensityTransport` | Enforced by block Sinkhorn normalization. |
| Pair-density positivity | `SpinResolvedPairDensityTransport.pair_mass` | Enforced by positive scores and diagonal scalings. |
| Pair symmetry | `pair_mass == pair_mass.permute(2,3,0,1)` | Enforced by symmetric same-spin normalization and transposed opposite-spin blocks. |
| Same-spin on-top Pauli exclusion | same-spin diagonal mask | Enforced exactly on the quadrature diagonal. |
| Full derived XC-hole charge | `hole_charge`, `total_hole_charge` | Enforced by pair-density marginals. |
| One-electron self-interaction cancellation | v2 pair-density energy | Gives `E_xc=-E_H` with the same softened Coulomb kernel. |
| Uniform electron gas energy limit | `spin_lda_xc_energy_density` plus v2 uniform correction | Recovers spin LSDA exchange plus PZ81 correlation when `s=0` and `alpha=1`. |
| Same-spin uniform-gas exchange-hole shape | `ueg_same_spin_exchange_factor` | Uses exact Fermi-hole factor `1-[3j1(k_F u)/(k_F u)]^2`. |
| No-QMC opposite-spin cusp prior | `ueg_opposite_spin_cusp_prior_factor` | Analytic positive prior with `dg/du|_0=g(0)` before Sinkhorn normalization; not a fitted QMC pair-distribution model. |
| Fractional-spin hole-charge target | `hole_charge_targets_from_spin_masses` | Makes the integer-spin theorem's domain explicit; for `0<N_sigma<1`, same-spin target is `-N_sigma`. |
| Sparse screened pair transport | `forward_sparse_energy` | Edge-list Sinkhorn with chunked independent Hartree subtraction; complete support matches dense scalar pair energy. |
| Self-consistent grid derivative | `grid_functional_derivatives` | Computes full-grid nonlocal autograd derivatives for `rho`, `grad rho`, and `tau`. |
| Generalized-KS AO matrix | `assemble_gks_xc_matrix` | Implements the meta-GGA AO matrix from `v_rho`, `v_grad_rho`, and `v_tau`. |
| PySCF generalized-KS SCF callback | `make_acha_uks` | Supplies `J+V_xc` to PySCF UKS while PySCF handles damping, DIIS, density updates, and convergence. |

## Physics Constraints Checked

- Uniform-density exchange anchor: `F_theta=1` recovers spin-polarized Slater
  LDA exchange density.
- Spin-label symmetry: constrained enhancement and ACHA residual-hole energies
  are spin-swap invariant when spin symmetrization is enabled.
- Residual-hole charge conservation: each row satisfies
  `sum_j w_j Delta h_ij = 0`.
- Long-range correction: `LearnedDampedDispersion` has an explicit damped
  pairwise `R^-6` tail.
- Translation and rotation invariance: tested for the scalar atom-centered
  block.
- Low-density stability: logs, fractional powers, denominators, and spin
  polarization are clamped.
- Differentiability: functional forward/backward tests verify finite gradients.
- v2 pair-density constraints: block marginals, pair symmetry, nonnegativity,
  same-spin diagonal exclusion, integer-spin spin-resolved hole charges,
  explicit fractional-spin charge targets, one-electron cancellation,
  uniform-gas LSDA recovery, no-QMC opposite-spin cusp-prior slope, exact
  baseline initialization, and spin-swap invariance.
- v2 self-consistency route: full-grid autograd derivatives are finite and
  match a central finite difference for `v_rho`; AO matrix assembly matches a
  direct tensor calculation.

## Remaining Limitations

- This is not yet a trained production functional and cannot honestly be said
  to surpass Skala before large-scale training and held-out self-consistent
  benchmarks.
- ACHA-XC v1 enforces zero residual-hole charge, not every exact condition on
  the full physical XC hole.
- ACHA-XC-Hole v2 enforces the finite-grid pair-density constraints and full
  hole charge in integer-spin sectors, and it includes the exact same-spin UEG
  exchange-hole factor. Fractional-spin ensembles are now explicit targets, not
  covered by the integer-spin theorem.
- The opposite-spin prior is an analytic no-QMC cusp prior, not a fitted QMC
  pair-distribution parameterization. The learned cusp residual is not a proof
  of the continuum spherical-average cusp after Sinkhorn normalization.
- The current hole and pair-density implementations can screen pair support,
  but the returned pair tensors are still dense and scale as `O(N_grid^2)` in
  memory.
- The AttF block is a compact scalar specialization of the 2026 AttF equations,
  not the full Skala equivariant message-passing stack with `lmax=3`, multiple
  nonlocal layers, and symmetric contraction.
- The dispersion module is trainable and physically long-ranged, but it is not
  a full D3(BJ), VV10, or many-body dispersion implementation.
- The generalized-KS AO matrix assembly is implemented and tested, but a full
  production PySCF SCF driver with damping/DIIS is still required for real
  self-consistent benchmarks.
