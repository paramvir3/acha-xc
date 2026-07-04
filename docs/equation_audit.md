# Physics Equation Audit

Audit date: 2026-07-04.

## Source Basis

- `235_Distance_weighted_self_att.pdf`
- `398_Towards_Data_Driven_Nonloc.pdf`
- `BOOK=dft_an_advanced_course.pdf`
- Skala paper and public implementation notes
- Perdew-style DFT constraints used as design criteria: exact spin scaling,
  uniform-density exchange recovery, XC-hole charge conservation, and correct
  long-range noncovalent behavior

## Verdict

The primary code path is now `ACHAFunctionalCore`: a constrained
enhancement backbone plus a normalized attention residual to the
coupling-constant-averaged exchange-correlation hole.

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

5. Updated the README and PRX-style methods file to make ACHA, not the older
   constrained-only core, the main documented method and PySCF checkpoint path.

6. Added tests for weighted residual-hole normalization, zero residual-hole
   charge, the pair-energy formula, zero-residual initialization, invalid
   quadrature/cutoff handling, ACHA spin-swap invariance, finite gradients, and
   ACHA energy-component assembly.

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

## Remaining Limitations

- This is not yet a trained production functional and cannot honestly be said
  to surpass Skala before large-scale training and held-out self-consistent
  benchmarks.
- The ACHA residual enforces zero residual-hole charge, not every exact
  condition on the full physical XC hole. In particular, it does not yet
  enforce all cusp constraints, full exchange-hole negativity, or a standalone
  total \(-1\) hole normalization independent of the constrained backbone.
- The current residual-hole implementation is dense and scales as
  `O(N_grid^2)`.
- The AttF block is a compact scalar specialization of the 2026 AttF equations,
  not the full Skala equivariant message-passing stack with `lmax=3`, multiple
  nonlocal layers, and symmetric contraction.
- The dispersion module is trainable and physically long-ranged, but it is not
  a full D3(BJ), VV10, or many-body dispersion implementation.
- A production PySCF adapter must return the nonlocal functional derivative
  `v_xc`; post-SCF energy evaluation alone is not sufficient for a real SCF
  functional.
