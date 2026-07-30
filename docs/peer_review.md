# Peer Review: ACHA-XC — Pair-Density and Residual-Hole Attention XC Functionals

> **Status (2026-07-31): addressed.** This review was acted on in full. The
> recommendation of §7.1 — replace grid-pair transport with a local radial hole —
> was implemented as **ACHA-XC v4** (`src/attn_dft/radial_hole.py`,
> `ACHARadialHoleFunctional`). All six blocking items and all twelve
> "should fix" items are resolved; see `docs/equation_audit.md` for the
> item-by-item table and §4–§6 below for the measurements that motivated each
> change. Two additional defects were found while implementing the fixes: the
> same-spin Pauli diagonal leaking into the energy contraction (§5.2, confirmed
> and fixed), and an `eps`-floor artefact making the LSDA reference non-zero in
> vacuum (found during v4 validation; it produced −154 Ha instead of −0.29 Ha
> for a hydrogen atom on an unbounded radial grid). The review text below is
> left unchanged as the record of the original assessment.

**Reviewer role:** electronic structure / DFT + machine learning
**Material reviewed:** `docs/methods.tex` (2117 lines), `docs/equation_audit.md`, `README.md`, the
full `src/attn_dft` package (v1 / v2 / v3 cores), `scripts/`, and `tests/` (62 tests, all passing).
**Recommendation:** *Major revision.* The scientific ambition and the honesty of the
documentation are both above average for this kind of preprint. But the model the manuscript
**recommends** (v3, `ACHALowRankFunctionalCore`) violates two constraints that are not optional
for a functional benchmarked on atomization energies — **size consistency** and the **uniform
electron gas limit** — and it does so *structurally*, not as a training deficiency. The path to
beating Skala runs through v1/v2 ideas plus a different hole representation, not through v3 as
built.

Every quantitative statement below was measured by running this code. Scripts are reproducible
from the commands quoted inline.

---

## 1. Summary verdict

| Aspect | Assessment |
| --- | --- |
| Physical framing (AC hole, pair density as the learned object) | **Strong.** Correct instinct, correct literature lineage. |
| Novelty | **Moderate.** Real but narrower than the manuscript implies; see §3. |
| Mathematical derivations | Mostly correct; several manuscript↔code mismatches (§6). |
| v1 (`ACHAFunctionalCore`) | Sound, size-consistent, conservative. Underrated by the authors. |
| v2 (`ACHAXCHoleFunctionalCore`) | Best physics content in the repo. Anchored to LSDA + exact Fermi hole. Cost-limited. |
| v3 (`ACHALowRankFunctionalCore`) — *the recommended model* | **Not viable as specified.** Three independent blocking defects (§4.1–§4.3). |
| Code quality | Good: readable, typed, validated inputs, honest docstrings. |
| Test suite | Passes, but only exercises 5–20-point toy grids. Blocks below are all invisible to it. |
| Claim "can surpass Skala" | Not supportable today. §7 gives a concrete route that could. |

**The single most important sentence in this review:** v3's XC energy for two fragments at 5000
bohr separation differs from the sum of the fragment energies by **+645 kcal/mol**, and the error
does not decay with distance.

---

## 2. What is genuinely good

I want to be explicit about this, because the defects below are severe and I do not want them to
obscure real contributions.

1. **Learning the pair density instead of an energy density is the right target.** Constraining
   `Γ ≥ 0` and enforcing the marginal `Σ_j Γ_{iσ,jσ'} = m_{iσ}(N_{σ'} − δ_{σσ'})` gives the
   `−1` hole normalization *by construction* rather than by penalty. This is a genuinely better
   inductive bias than DM21/Skala-style energy-density regression, and it is executed correctly
   in v2.

2. **The `V_xc = V_pair − J` PySCF construction (Eqs. 74–75) is elegant and correct.** I verified
   the logic in `pyscf_interface.py:291-329`: for a one-electron system `E_pair = 0` exactly and
   `V_pair = 0` exactly, so `E_elec = Tr(Dh) + E_coul + E_xc = Tr(Dh)` and `F = h`. The
   self-interaction cancels against the *same* `J` matrix the host uses, not against an
   approximation of it. That is a nicer solution than the usual SIC machinery. Keep this idea.

3. **`MeasurePreservingLatentAttention` (`attention.py:173-223`) is the best module in the repo.**
   Folding `log(w_i n_i)` into the softmax logits makes the attention output invariant to
   quadrature refinement — the correct fix for the well-known pathology that grid attention is
   not a continuum operator. Cost is `O(N L)`. This should be a headline contribution; the
   manuscript buries it in one equation.

4. **v2's same-spin baseline uses the exact UEG Fermi-hole factor** `g_x = 1 − [3j₁(k_F u)/(k_F u)]²`
   with the correct small-`x` series, and the Sinkhorn step is then a *small* correction because
   the UEG factor already nearly satisfies the sum rule. That is exactly how a physics prior
   should be used.

5. **Honest documentation.** `docs/equation_audit.md` states limitations that many papers would
   hide (e.g. "the implemented coupling-constant cusp is a correct pre-transport target and
   regression test", "cannot honestly be said to surpass Skala"). The `published_minus` kinetic
   denominator being exposed but non-default, with the singularity documented, is exemplary
   scholarship.

6. **v1 is size-consistent to machine precision** (measured: `4.4e-16 Ha` for two fragments at
   50–5000 bohr). Its zero-charge residual `Σ_j w_j Δh̄_ij = 0` is a *per-row* sum rule with a
   *local* amplitude, which is precisely why it survives fragmentation. The authors deprecated
   the model that got this right.

---

## 3. Novelty assessment

**What is new:** (a) enforcing finite-grid pair-density marginals by Sinkhorn diagonal scaling
inside a differentiable XC functional; (b) quadrature-measure-preserving attention as a
grid-invariant nonlocal operator; (c) the `V_xc = V_pair − J` host-Coulomb cancellation route.
I am not aware of these three appearing together elsewhere.

**What is not as new as claimed:**

- *Learning the XC hole* is a long line: Ernzerhof–Perdew model holes, Becke–Roussel, and more
  recently machine-learned hole models. The manuscript should position against these explicitly;
  currently the only cited lineage is two attention papers plus Skala.
- *Coupling-constant quadrature over λ* (Eq. 60) is standard adiabatic-connection practice.
- *Attention over grid points* is DM21/Skala-adjacent; the specific novelty is the measure
  weighting, which is under-sold.
- The residual-hole zero-charge trick (Eq. 22, `A⁺ − A⁻` with weighted row normalization) is a
  neat construction but is the *weakest possible* hole constraint: it constrains a residual
  around an unspecified implicit backbone hole, and the manuscript is right that this is not the
  physical `−1` normalization.

**Positioning advice:** the paper currently reads as three generations stacked chronologically.
Restructure it as *one* method with ablations. Reviewers will read "v1, v2, v3, and also two
reproduction baselines" as a lack of commitment.

---

## 4. Blocking defects

### 4.1 — v3 is size-inconsistent by ~650 kcal/mol (fatal)

**Measurement.** Fragment A (N↑=N↓=2, 60 grid points), fragment B (N↑=N↓=1, 60 points), separated
by R:

```
R = 50   bohr:  E(A)+E(B) = -2.226630   E(A+B) = -1.223771   error = +629.3 kcal/mol
R = 500  bohr:  E(A)+E(B) = -2.226630   E(A+B) = -1.200209   error = +644.1 kcal/mol
R = 5000 bohr:  E(A)+E(B) = -2.226630   E(A+B) = -1.197853   error = +645.6 kcal/mol
```

The error **saturates** rather than decaying — it is a genuine violation of size consistency, not
a residual interaction. v1 in the same test: `+4.4e-16 Ha`.

**Root cause (structural, not trainable away).** `low_rank.py:325,341-342` sets the Sinkhorn row
targets from the *global* electron counts:

```python
target      = spin_masses[spin] * torch.clamp(counts[spin] - 1.0, min=0.0)
row_target  = spin_masses[0] * counts[1]
```

For `i ∈ A` the correct target is `m_i(N_σ^A − 1)`; the code imposes `m_i(N_σ^{A∪B} − 1)`. The
transport therefore places pair mass between A and B, and the intra-fragment hole is diluted —
the Fermi–Amaldi delocalization error, imposed by construction. Because the interfragment Coulomb
kernel `1/R → 0`, that transported mass contributes no energy, so `E_pair` is systematically too
small and `E_xc = E_pair − E_H` too positive, by an amount that depends on the total system size.

A second, independent source: `MeasurePreservingLatentAttention` normalizes its softmax over the
*whole* grid, so the features of A depend on B at any separation.

**Why this is disqualifying for the stated goal.** The training target is MSR-ACC/TAE25 total
atomization energies — the single observable most sensitive to size consistency. Fitting a
size-inconsistent functional to atomization energies produces a model that memorizes an
`N`-dependent offset. It will not transfer, and it cannot be compared to Skala.

**Fix.** Do not impose a global `N`-dependent marginal. Options, in increasing order of merit:
(i) impose the marginal on a *screened* neighborhood so that the effective `N` is local
(this is what v2's `pair_cutoff` path already does, and it is why v2 is less affected);
(ii) drop the pair-mass formulation for a **per-point hole normalization** (§7.1), which is
manifestly local and therefore size-consistent by construction.

---

### 4.2 — v3 provably cannot represent the uniform electron gas (fatal)

**Theorem.** For any strictly uniform spin density on a grid with no atoms, `E_xc^{v3} = −E_H/N`
for **every** parameter value θ.

*Proof.* Uniform `n_σ`, `∇n = 0`, uniform `τ` ⇒ the 7-dim feature vector `x_i` is identical at
every grid point ⇒ `encoder(x_i) = h` for all `i`; the latent attention softmax has identical
logits and identical measure at every point, so its output is also `i`-independent ⇒
`Φ_{q,i,p} = φ_p` for all `i`. Hence `K_q^{σσ'}(i,j) = |φ|²` (constant), and the same-spin kernel
is `|φ|²(1 − δ_ij)`. Sinkhorn scaling of a constant matrix to marginals `m_i(N_σ' − δ)` returns
exactly `Γ_{ij} = m_i m_j (N_{σ'} − δ_{σσ'})/N_{σ'}` — the *uncorrelated* product. Summing the
blocks gives `E_pair = E_H(N−1)/N`, so `E_xc = E_pair − E_H = −E_H/N`. ∎

**Confirmation.** 4³ bohr box, `N↑ = N↓ = 4`, `r_s = 1.24`:

```
LSDA (Slater + PZ81) reference   E_xc = -3.39438 Ha
v3, seed 0                       E_xc = -1.87338 Ha   (+44.8 %)
v3, seed 1                       E_xc = -1.87338 Ha   (+44.8 %)   <- seed-independent, as proved
v3, seed 2                       E_xc = -1.87338 Ha   (+44.8 %)
v2, same box                     E_xc = -3.39438 Ha   (exact, by its LSDA blend)
```

The seed-independence is the fingerprint of the theorem: the network has **zero influence** on
the uniform limit.

v2 got this right via `U(1 − Q₁)[E_LSDA − E_pair]` (Eq. 55) and the exact UEG exchange baseline.
v3 deleted both. `coupling_constant_cusp_prior` is still *defined* in `low_rank.py:84` but is
**never called by v3's forward pass** — the "cusp diagnostics" `cusp_on_top` / `cusp_slope`
returned at `low_rank.py:365-366` are recomputed analytically from `r_s` and are completely
independent of the model. They test the prior, not the functional. The manuscript's claim "V3
evaluates and tests this correct no-data target" (§2.5) is therefore misleading and should be
struck or rewritten.

**Fix.** Restore an explicit LDA anchor. The cleanest form: parameterize
`Γ = Γ^{UEG-baseline} · exp(G(s,α) · L_θ)` with `G → 0` in the uniform limit, exactly as v2 does
(Eq. 44). This costs nothing and makes the UEG limit exact for all θ.

---

### 4.3 — `E_xc = E_pair − E_H` on a Becke grid loses ~10–6000 kcal/mol to quadrature error

v3 evaluates the *entire* electron–electron interaction by point quadrature of `1/|r−r'|` and then
subtracts a number of the same magnitude. For H₂O the Hartree energy is 46.9 Ha; chemical accuracy
in `E_xc` (1 kcal/mol = 0.0016 Ha) demands `3×10⁻⁵` *relative* accuracy in that quadrature.

**Measurement** (H₂O/def2-SVP, exact AO `E_H` = 46.892870 Ha; grid value from
`PhysicalCoulombOperator.hartree`):

| grid | pruning | N_pts | N_elec error | `E_H(grid) − E_H(AO)` |
| --- | --- | --- | --- | --- |
| level 0 | nwchem (PySCF default) | 2 328 | −3.8e−03 | **+5948.76 kcal/mol** |
| level 0 | none | 2 296 | −5.8e−03 | −161.58 |
| level 1 | nwchem | 10 128 | −5.3e−05 | −49.03 |
| level 1 | none | 14 360 | −5.7e−05 | −35.14 |
| level 2 | nwchem | 21 952 | −1.8e−06 | **+438.62** |
| level 2 | none | 33 640 | −2.3e−06 | −17.01 |
| level 3 | nwchem | 33 704 | +2.5e−07 | **+580.57** |
| level 3 | none | 52 856 | +2.6e−07 | −8.50 |
| level 4 | nwchem | 59 680 | +5.7e−08 | +39.84 |
| level 4 | none | 105 184 | +5.9e−08 | **−7.67** |

Three observations, all bad:

1. **The unpruned sequence converges far too slowly** — −35, −17, −8.5, −7.7 kcal/mol. At level 4
   (105k points) we are still ~5× above chemical accuracy and the convergence has stalled. The
   integrand `1/|r−r'|` is singular; Becke quadratures are designed for smooth `ρ·ε_xc`, not for
   this.
2. **With PySCF's default pruning the error is catastrophic and non-monotonic** (+5949, −162,
   +439, +581, +40). Pruning strips angular points in the core, where the `6/(5R_i)` self-cell
   term is largest. `build_pyscf_frozen_density_dataset.py` and `make_acha_uks` both use the
   default pruned grid — the code as shipped is on the catastrophic branch.
3. The electron count converges beautifully (`10⁻⁷`) while the Coulomb energy does not. So grid
   quality checks based on `∫ρ` — which is what `_integer_spin_counts` does — give **no**
   information about the error that actually matters.

**Additional structural problem with the cell diagonal.** `cell_averaged_coulomb_diagonal` models
each Becke cell as a *sphere* of volume `w_i`. Real Becke cells are highly anisotropic angular
shells, and the weights span 13 orders of magnitude on a real grid (measured for LiH: `4.1e−11`
to `8.8e+02`), so `R_i = (3w_i/4π)^{1/3}` and hence `6/(5R_i)` ranges over ~4 orders. The sphere
model is not a controlled approximation here.

**Fix.** Never compute `E_H` on the grid. Two clean routes:
(a) Keep the `V_pair − J` idea but make `E_pair` a *difference* object from the start: write
`E_xc = ½ Σ_σσ' ∬ [P̄ − n n] / |r−r'|`, and note that `P̄ − n n = n_σ(r) h̄(r,r')` is short-ranged
and integrable — evaluate **that** on the grid, never the two large pieces separately. This alone
removes the cancellation.
(b) Better: go to the relative-coordinate hole (§7.1), where the `u`-integral is done analytically
and there is no pair quadrature at all.

---

## 5. Serious but non-blocking defects

### 5.1 Rank 24 cannot represent an exchange hole

The v3 pair mass is `Γ = diag(a) ΦΦᵀ diag(b)` — exactly rank ≤ R. Diagonal scalings cannot raise
rank. I computed the SVD of the *exact* same-spin UEG pair density on a real-space grid
(`n_σ = 0.05`, `k_F = 1.44`):

```
rank  1: relative Frobenius error 1.28e-01
rank  4:                          1.11e-01
rank 12:                          8.29e-02
rank 24:                          5.69e-02      <- the shipped default
rank 64:                          1.78e-02
```

and the rank required for 1% accuracy grows linearly with electron number:

| box (bohr) | N_σ electrons | rank for 1% |
| --- | --- | --- |
| 4 | 3.2 | 40 |
| 6 | 10.8 | 82 |
| 8 | 25.6 | 143 |
| 10 | 50.0 | 221 |

i.e. `R ≈ 4–8 × N_elec`. This is expected: the exchange hole is band-limited at `2k_F`, so its
numerical rank is `∝ V k_F³ ∝ N`. **A fixed rank of 24 is adequate for roughly three electrons.**
And these are best-case SVD truncations — a nonnegative rank-R factorization from a softplus MLP
does strictly worse. If you keep the low-rank route, `rank` must scale with `N_elec`, and the
manuscript's `O(NR)` claim then becomes `O(N·N_elec)`.

### 5.2 Genuine bug: the same-spin Pauli diagonal is enforced in Sinkhorn but not in the energy

Manuscript Eq. (63) defines `K_q^{σσ}(i,j) = (1 − δ_ij) Σ_p Φ_{ip}Φ_{jp}`, and
`LowRankCouplingConstantTransport._same_matvec` (`low_rank.py:219-221`) correctly subtracts the
diagonal during Sinkhorn. But the energy contraction
`PhysicalCoulombOperator.low_rank_bilinear` (`coulomb.py:112-135`) sums over **all** `(i,j)`
including `i = j`, weighted by the largest kernel entry `K_ii = 6/(5R_i)`:

```
code low_rank_bilinear      = 1323.82506556
manuscript definition (K_ii=0) = 872.01344563
spurious diagonal included  =  451.81161993   (51.8 % of the correct term)
```

The claimed finite-grid Pauli on-top condition `Γ_{iσ,iσ} = 0` (Eq. 21 / Eq. 63) is therefore
**not** satisfied by the energy. The magnitude is grid-dependent (`∝ Σ_i w_i^{5/3}`), which means
it also introduces a grid-dependent bias that training will silently absorb. Fix: pass a
`subtract_diagonal: bool` to `low_rank_bilinear` and subtract `Σ_i (Σ_p L_ip R_ip) K_ii` for
same-spin blocks. No test currently covers this — `test_low_rank_v3.py` has 5 tests, none of which
inspects `Γ_ii`.

### 5.3 The stage-1 "exact condition" pretraining is vacuous *and* actively wrong

`make_analytic_condition_cases` (`stages.py:37-92`) builds two cases, both on **8 collinear points
spanning 2.4 bohr**:

```
kind=one_electron  N_up=1.000 N_down=0.000  target E_xc=-1.007157 Ha  max|grad rho|=0  (rho varies by 1.2)
kind=uniform_gas   N_up=1.000 N_down=1.000  target E_xc=-2.013940 Ha  max|grad rho|=0
```

- The **one-electron** case is a tautology: v3 returns `E_pair = 0` and `E_xc = −E_H` *by
  construction* in the `N_σ ≤ 1` sector (`low_rank.py:325`, `target.sum()==0 → continue`). The
  target is computed with the same operator. Loss ≡ 0, gradient ≡ 0. It trains nothing.
- The **"uniform gas"** case is not a uniform gas. It is a 1-D chain of 8 points with
  `N↑ = N↓ = 1`, and its target is the LSDA energy *density* integrated over a formal volume of
  1 bohr³. Fitting v3's finite two-electron pair energy on a line to a thermodynamic-limit LSDA
  number injects a systematically wrong bias. Given §4.2, the loss is also unminimizable — the
  model's uniform-limit answer is θ-independent — so the optimizer will push the encoder into
  whatever unrelated direction reduces the residual.
- Both cases pass `grad_rho = 0` while `rho` varies over the grid. That is not a density; it is
  an inconsistent input triple `(ρ, ∇ρ, τ)`. Any α/s-dependent gate sees garbage.

Recommendation: delete this stage or replace it with real analytic densities — hydrogenic 1s
(`E_xc = −E_H` exactly, on a 3-D radial grid), He/H⁻ Hylleraas-quality pair densities, and a
*periodic* UEG cell with the Ewald-corrected finite-size energy.

### 5.4 Unrolled Sinkhorn differentiation

`_sinkhorn` runs 300 iterations (`sinkhorn_iterations=300` default) inside the autograd graph, per
λ-node per spin block: 3 nodes × 3 blocks × 300 = **2700 unrolled matvec pairs per molecule**.
Memory is `O(iterations × N × R)` and the gradient path through a converged fixed point is
numerically ill-conditioned. Standard fix: run the iterations under `torch.no_grad()`, then
differentiate one final iteration (or use the implicit function theorem / Danskin's envelope).
At the optimum the scalings are a fixed point, so the one-step gradient is exact to first order.
This is a large, cheap win.

Also: `_sinkhorn` raises `RuntimeError` when the marginal tolerance `2e-6` is not met. In a
training loop over thousands of molecules, one hard density kills the run. Make this a per-sample
skip with a logged counter, not an exception.

### 5.5 `float32` defaults are incompatible with the method

`build_pyscf_frozen_density_dataset.py:50` defaults `--dtype float32`; `train_acha.py` has **no**
dtype flag and builds models in torch's default `float32`. Meanwhile
`pretrain_exact_conditions.py:39` builds the model in `float64`. Given §4.3's cancellation of
`E_pair` (tens of Ha) against `E_H`, `float32` (≈`10⁻⁷` relative) gives ~`10⁻⁵`–`10⁻⁴` Ha noise per
operation before any accumulation over `10⁵` grid points. Make `float64` the only supported dtype
for v2/v3, and add a `--dtype` flag to `train_acha.py`/`evaluate_acha.py`.

### 5.6 Wall time

Measured end-to-end (forward + backward), v3 with `rank=12`, `hidden=32`:

```
N =  500  1.41 s     N = 1000  0.96 s     N = 2000  1.85 s     N = 4000  7.16 s
```

The `O(N²)` regime is clearly entered by N=2000–4000. Extrapolating to a production
level-4 unpruned grid (105k points) gives roughly `(105000/4000)² × 7.2 s ≈ 1.4 hours` **per
molecule per energy+gradient evaluation**. Times ~20 SCF iterations, times thousands of molecules,
times 1000 epochs. The manuscript's Limitations section says "a validated RI or FMM implementation
is required for large-grid runtime claims" — that understates it: without it, **the method cannot
be trained at all** on TAE25, let alone benchmarked. §7.1 removes the `N²` entirely.

---

## 6. Equation-level audit: manuscript ↔ code discrepancies

| Manuscript | Code | Issue |
| --- | --- | --- |
| Eq. (58) `L = η G_i G_j [...]` | `pair_density.py:737` `pair_gate = sqrt(G_i G_j)` | Code uses the **geometric mean**, manuscript the product. Both vanish in the UEG limit, but they are different functionals. |
| Eq. (58) η_pair "trainable scalar initialized exactly to zero" | `pair_density.py:746` `clamp(η, 0, 1)` | The clamp is undocumented, and see §6.1 below. |
| Eq. (63) `K^{σσ}(i,j) = (1−δ_ij)ΣΦΦ` | `coulomb.py:112` sums `i=j` | **Bug**, §5.2. |
| Eqs. (69–70) "V3 evaluates and tests this correct no-data target" (cusp) | `low_rank.py:359-366` | The reported `cusp_on_top`/`cusp_slope` are analytic functions of `r_s` only, with **no dependence on θ or on Γ**. They are not a test of the model. |
| Eq. (2) `ζ = (ρ↓−ρ↑)/ρ` | `features.py:50` matches; `energy.py:83` uses `(ρ↑−ρ↓)/ρ` | Sign inconsistency between two modules. Harmless today (only even functions of ζ are used) but a trap. Also, `(ρ↑−ρ↓)/ρ` is the standard convention — the manuscript should adopt it. |
| Eq. (55) v2 uniform-limit blend | Present in v2 only | The manuscript never states that **v3 has no uniform-gas limit at all**. This must be added to §Limitations, or better, fixed. |
| Eq. (13) `A_ij = D_ij · softmax(s_ij)` | `attention.py:117-119` matches | Faithful to the 2025 paper, but note this operator has **no quadrature weights** — its value changes under grid refinement, so it is not a continuum functional. The manuscript should say so where the operator is defined, not only implicitly. |
| Eq. (94) `Δh_i = W↑ SiLU(W_post M_i) exp(−ρ_i)` | `attention.py:337` matches | `exp(−ρ)` takes the exponential of a **dimensionful** quantity (ρ has units bohr⁻³). This breaks uniform coordinate scaling `ρ_λ(r) = λ³ρ(λr)` and makes the block basis/unit dependent. Replace with a dimensionless gate, e.g. `exp(−c r_s^{-3}/ n_ref)` → really just a function of `s`, `α`, or `ζ`. |
| §Limitations | — | Does not mention size consistency (§4.1), the UEG failure (§4.2), the Coulomb quadrature error (§4.3), or the rank limitation (§5.1). All four must appear. |

### 6.1 Dead-gradient gates in v2

`pair_density.py:697-698` initializes `pair_residual_scale = 0` and `cusp_residual_scale = 0`, then
uses `torch.clamp(param, min=0.0, max=1.0)`. `clamp_min` backward passes gradient only where
`x ≥ min`. Starting exactly at the boundary, the first update that pushes the parameter negative
**permanently kills its gradient** — the residual branch is then frozen at zero for the rest of
training, silently. The whole neural correction can die on step 1. Use
`residual_scale = sigmoid(raw)` with `raw` initialized to a large negative value, or
`softplus(raw)`, or simply `raw²/(1+raw²)`. Same pattern in `_lambda_eff` (`pair_density.py:799`).

### 6.2 Feature conditioning

`preprocess_constrained_enhancement_features` feeds `log(|ρ↑|+ε), log(γ_uu+ε), log(τ↑+ε), …`
directly into `nn.Linear`. Measured on a real H₂O grid (level 3, N = 32 614):

```
feature       min     max    mean     std
log rho_up  -16.12   4.94   -6.33    5.60
log g_uu    -16.12  15.12   -7.92    7.07
log g_tot   -16.12  16.51   -6.91    7.52
full-vector norm: mean 20.5, max 42.6

first Linear pre-activation:  std = 5.53, max|·| = 26.75   (healthy init ≈ 1)
same encoder, standardized inputs:  std = 0.63, max|·| = 4.60
d(output)/d(input) magnitude:  raw 8.7e-01   standardized 6.3e+00   (7x larger)
```

`ResidualMLP` applies LayerNorm *after* the MLP, so nothing normalizes the input. The first layer
sits in the SiLU saturation regime and the effective input sensitivity is ~7× smaller than it
should be. Also: 2.9 % of grid points are pinned at the `ε = 10⁻⁷` floor — and those points carry
**63.8 % of the total quadrature volume**, so a large fraction of the attention tokens are literally
identical constant vectors.

Two fixes, both mandatory:
1. Standardize inputs (fixed, precomputed mean/std — not BatchNorm).
2. Better: **use dimensionless descriptors**. `(r_s, ζ, s, α)` — or `(x = ρ^{1/3}, ζ, s, α)` — instead
   of raw logs of dimensionful quantities. This is not cosmetic: a functional whose enhancement
   factor depends only on dimensionless invariants satisfies the **uniform coordinate scaling**
   constraint `E_x[ρ_λ] = λE_x[ρ]` *exactly*. As written, ACHA violates it. This is one of the
   design choices that most distinguishes Skala-class functionals.

### 6.3 Other observations

- `energy.py:120`: `F_θ ∈ (0, 2)` via `2/(1+e^{−z/2})`. The relevant physical bound is the
  Lieb–Oxford constraint `F_xc ≤ 2.273`. Use 2.273, and state it as an enforced exact constraint —
  free credibility.
- `model.py:783` / `model.py:652`: for v3 and sparse-v2, `energy_density = ones_like(ρ) · E/Σw`, i.e.
  the XC energy is smeared **uniformly over the whole grid, including vacuum**. This field is only
  reported, not used in the SCF, but any downstream consumer (visualization, energy-density
  analysis, a `ρε_xc`-based integrator) would be badly misled. Return `None` instead.
- `pyscf_interface.py:327`: `vxc = v_pair - vj...` is computed and then never used (`veff = v_pair`).
  Dead code; delete or assert consistency.
- `training.py`: `split_reactions` splits by reaction index only. For TAE25 that is nearly a
  per-molecule split, which is fine, but there is no *composition* or *scaffold* holdout, and no
  test set distinct from the validation set that is evaluated every epoch. `train_acha.py` also
  saves **only the final epoch** — no best-checkpoint selection, no early stopping.
- The Skala-weighted loss `Σ (ΔE−ΔE_ref)²/(10⁻⁴ + |ΔE_ref|)` (Eq. 100) applied to *total*
  atomization energies weights large molecules ~`√N_atoms` more strongly than small ones. Consider
  additionally normalizing per atom or per bond, and report both.

---

## 7. How to actually build something that could beat Skala

Skala is a meta-GGA-level functional with learned nonlocal ingredients, trained on TAE25-scale
high-accuracy atomization data, and it hard-enforces uniform scaling, spin scaling, the UEG limit,
size consistency, and Lieb–Oxford. To beat it *on its own data* you cannot win by having a bigger
network on the same objective. You have to be better on something structural. Here is the route I
would take, in order.

### 7.1 Replace global pair transport with a local model hole in relative coordinates

This is the single change that fixes §4.1, §4.2, §4.3, §5.1 and §5.6 simultaneously.

Represent the coupling-constant-averaged hole in **relative coordinates**, expanded in a radial
basis with a locally-determined length scale:

```
h̄^{σσ'}(r, u)  =  −n_{σ'}(r) Σ_{k=1}^{K} c_k^{σσ'}(r) φ_k(u / λ_σ(r)),
      λ_σ(r) = 1 / k_{Fσ}(r) · ℓ_θ(s, α, ζ),          k_{Fσ} = (6π²n_σ)^{1/3}
```

where `φ_k` is a fixed nonnegative radial basis (Gaussians, or better `u²e^{−βu}`-type shapes with
the right small-`u` behaviour) and the coefficients `c_k(r)` come from your attention stack.

**Sum rule becomes a per-point linear constraint.** With
`I_k^{(2)} = 4π ∫₀^∞ u² φ_k(u) du`, normalization `4π∫u² h̄ du = −δ_{σσ'}` reads

```
n_{σ'}(r) λ_σ(r)³ Σ_k c_k^{σσ'}(r) I_k^{(2)}  =  δ_{σσ'}
```

— one scalar linear equation in `c`. Project `c` onto that affine subspace in closed form
(`c ← c + (target − aᵀc) a/‖a‖²`). Exact, differentiable, `O(NK)`, **no Sinkhorn at all**, and —
crucially — **manifestly local**, hence size-consistent by construction.

**The energy integral becomes 1-D and analytic.** With `I_k^{(1)} = 4π ∫₀^∞ u φ_k(u) du`,

```
E_xc = ½ Σ_{σσ'} ∫ dr n_σ(r) ∫ 4π u h̄^{σσ'}(r,u) du
     = −½ Σ_{σσ'} Σ_i w_i n_{iσ} n_{iσ'} λ_{iσ}² Σ_k c_{k,i}^{σσ'} I_k^{(1)}
```

**There is no pair quadrature, no `1/r` singularity, no `E_H` subtraction, and no `O(N²)`.**
Cost is `O(N · K)` — genuinely semilocal-like, so the speed claim against Skala becomes defensible.
This is the Ernzerhof–Perdew / Becke–Roussel model-hole framework with a learned shape; the novelty
is that your attention stack supplies `c_k(r)` from *nonlocal* context, which model holes have
never had.

Exact conditions then become trivial to impose:

| Constraint | How |
| --- | --- |
| Hole normalization | affine projection above — exact, per point |
| Same-spin on-top (Pauli) `h̄^{σσ}(r,0) = −n_σ(r)` | choose the basis so `Σ_k c_k φ_k(0) = 1`; one more linear constraint |
| Negativity `h̄ ≥ −n_{σ'}` (⇔ `P̄ ≥ 0`) | `c_k ≥ 0` via softplus + the normalization projection |
| Opposite-spin cusp `∂_u ḡ^{↑↓}|₀ = Σ_q w_q λ_q g_{λ_q}(0)` | one linear condition on `Σ_k c_k φ'_k(0)` — and this time it is a real, post-construction condition, not a diagnostic |
| **UEG limit exact for all θ** | `c_k = c_k^{UEG}(r_s, ζ) + G(s,α)·Δc_k(θ)` with `G(0,1) = 0` |
| **Uniform coordinate scaling exact** | `λ_σ ∝ 1/k_{Fσ}` and `c_k` depends only on dimensionless invariants |
| **Spin-scaling of exchange** | build the `λ→0` exchange part per spin from `n_σ` alone |
| Lieb–Oxford | bound the resulting pointwise `F_xc ≤ 2.273` |
| Size consistency | automatic — everything is a function of `r` and `u` |

### 7.2 Win where Skala is weak, not where it is strong

Skala's training signal is dominated by main-group thermochemistry (atomization energies). Its
architecture is a semilocal + learned-nonlocal enhancement factor with **no explicit hole**, so it
inherits the standard failures of that class: fractional-charge (delocalization) error, and
fractional-spin (static correlation) error. Those are exactly the errors that an explicit,
normalized, *coupling-constant-resolved* hole is positioned to fix. That is your differentiator —
not a lower TAE25 MAE.

Concretely, add to the objective:

1. **Fractional-charge linearity (PPLB).** For each species, evaluate at `N`, `N±δ` via fractional
   occupations and penalize curvature:
   `L_frac-q = Σ ∫₀¹ |∂²E/∂N²|² dN`, or the simpler
   `|E(N+δ) + E(N−δ) − 2E(N)|²` at several δ. Straight-line `E(N)` between integers is the
   condition; it kills delocalization error and fixes barrier heights and charge-transfer.
2. **Fractional-spin constancy.** `E[N↑ = 1−x, N↓ = x]` must be constant. This is the static
   correlation condition; it is what makes H₂ dissociate correctly. Note that v3 currently
   *rejects* fractional spin (`_integer_spin_counts`) — with the §7.1 formulation the hole is
   defined pointwise and fractional spin is well posed, so you can train on it.
3. **A real UEG anchor.** Periodic UEG cells at several `r_s` with the exact QMC energies as
   targets, using Ewald, not an 8-point 1-D chain.
4. **Explicit size-consistency regularizer during training** (cheap insurance):
   `|E_xc(A···B @ 100 Å) − E_xc(A) − E_xc(B)|²`.

If you deliver a functional with Skala-comparable TAE25 accuracy *plus* near-exact fractional
charge/spin behaviour, that is a stronger paper than a 5 % MAE improvement — and it is a claim
that a hole-based method can credibly make and an enhancement-factor method cannot.

### 7.3 Self-consistency in the loop

Frozen-density training on PBE0 densities optimizes `E_xc[ρ_PBE0]`, which is only variationally
meaningful at that density. Skala reports self-consistent numbers. Plan for a third stage that
back-propagates through a small number of SCF iterations (or uses the standard implicit
differentiation of the SCF fixed point). Your `grid_functional_derivatives` +
`assemble_gks_xc_matrix` machinery is already the hard part; the missing piece is the implicit
gradient `dE/dθ` through the converged density, which for a variational functional reduces to the
explicit partial derivative (Hellmann–Feynman) — a fact worth stating in the manuscript, since it
makes stage 3 much cheaper than it looks.

### 7.4 Benchmarking discipline

The README's ordering is good. Add:
- W4-17 atomization + **GMTKN55 WTMAD-2**, since that is the number the field compares.
- Report the **grid sensitivity** of every number (level 3 vs 4 vs 5). Given §4.3 this is not
  optional.
- Report an explicit **size-consistency table** (§4.1) and a **UEG table** (§4.2). If a functional
  cannot state these, reviewers will assume the worst.
- Never report a frozen-density number next to a self-consistent Skala number without labeling.

---

## 8. Prioritized action list

**Must fix before any accuracy claim**

1. Size consistency of v3 (§4.1) — currently ~645 kcal/mol. Blocking.
2. Uniform-gas limit of v3 (§4.2) — currently θ-independent and 45 % wrong. Blocking.
3. Grid Coulomb quadrature / `E_pair − E_H` cancellation (§4.3). Blocking.
4. Same-spin diagonal leak in `low_rank_bilinear` (§5.2) — a real bug with a 3-line fix.
5. `float64` everywhere for v2/v3; add `--dtype` to `train_acha.py` (§5.5).
6. Delete or rebuild stage-1 "exact conditions" (§5.3).

**Should fix**

7. Move to the relative-coordinate hole (§7.1) — subsumes 1, 2, 3 and the `O(N²)` cost.
8. Dimensionless, standardized features (§6.2); enforces uniform scaling for free.
9. Implicit/no-grad Sinkhorn differentiation while Sinkhorn remains (§5.4).
10. Replace `clamp` gates with `sigmoid`/`softplus` (§6.1).
11. `exp(−ρ)` → dimensionless gate (§6 table).
12. Add tests on **realistic** grids: size consistency, UEG limit, grid-level stability of `E_xc`,
    `Γ_ii = 0`, and a `∫ h̄ du` check on a molecular density. The present 62 tests pass in 1.5 s
    because every one of them runs on a ≤20-point grid; none of the six blocking issues above is
    detectable there.

**Manuscript**

13. Add §4.1–§4.3 and §5.1 to Limitations, or fix them and say so.
14. Remove the claim that v3 "evaluates and tests" the cusp condition (§6 table).
15. Fix the Eq. (58) `G_iG_j` vs `√(G_iG_j)` mismatch, and the ζ sign convention.
16. Restructure as one method + ablations rather than three chronological generations.
17. Position against the model-hole literature (Ernzerhof–Perdew, Becke–Roussel), not only against
    the two attention papers and Skala.

---

## 9. Closing assessment

The core scientific idea — learn a *constrained, normalized, coupling-constant-resolved
exchange–correlation hole*, and get the sum rules by construction rather than by penalty — is a
good idea and is, in my judgement, the most promising direction in ML-DFT right now precisely
because it is the direction that can address the errors enhancement-factor functionals cannot.
v2 embodies that idea reasonably well. v3, which the manuscript recommends, traded the physics
anchors (UEG baseline, LSDA limit, exact Fermi hole) for a global low-rank transport that is
size-inconsistent, cannot represent the uniform gas at any parameter value, cannot represent an
exchange hole at rank 24, and requires a Hartree-energy quadrature two to three orders of
magnitude more accurate than a Becke grid delivers. That is a step backwards, and it should be
retracted as the recommended path.

The good news is that the fix is not incremental — it is a *simplification*. Moving the hole into
relative coordinates with a per-point radial normalization removes the Sinkhorn layer, removes the
`N²` Coulomb contraction, removes the `E_pair − E_H` cancellation, makes size consistency and the
UEG limit exact by construction, and reduces the cost to genuinely semilocal scaling. It also
turns the cusp condition from an untested diagnostic into an enforceable constraint. That version
of this paper, trained with fractional-charge and fractional-spin conditions alongside TAE25,
would be a serious contender.
