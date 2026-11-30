# Originality Audit and Novelty Review — ACHA-XC v4

> **Status (November 2026).** Historical record of an earlier review. The defects it lists were addressed in later commits; see the README and `git log` for the current state.

> **Status (2026-07-31): acted on.** The physics defects of Part 2 are fixed and
> verified — pair-density positivity (§2.1), the deviation scaling (§2.2), the
> diverging length scale (§2.3), the Lieb–Oxford constant (§2.5), the pair-symmetry
> gap (§2.9) and the manuscript/code divergence (§2.8). The attribution problems of
> Part 1 are addressed: the manuscript now carries a 26-entry bibliography and cites
> the atom-centered attention block as a specialization of prior work. Two further
> defects were found while implementing the fixes: the analytic seed's pseudo-inverse
> was being solved in the module dtype, which returns noise in single precision at a
> Gram condition number of 5e10; and the hard positivity projection alone made
> training fragile, which a soft feasibility penalty repairs. Outstanding: the formal
> prior-art search, and fractional-charge linearity. The text below is unchanged as
> the record of the original assessment.

**Scope.** Two questions: (1) does this work copy code, equations or ideas from
others without attribution? (2) if not, where is the novelty actually thin, and
how should the equations be improved?

**Method.** Read the shipped package (14 modules, 3052 lines), the manuscript
(`docs/methods.tex`, 2740 lines), `docs/equation_audit.md`, and the git history;
grepped for third-party headers, vendored source and licence notices; and probed
the functional numerically for physical defects the constraint set does not
cover. Everything quantitative below was measured by running the code.

**Limitation you must close yourself.** I assessed novelty against my own
knowledge of the DFT and ML-DFT literature. I did **not** run a formal prior-art
search (Google Scholar / Web of Science / arXiv full-text). Before any novelty
claim goes into a submission, that search has to be run — particularly on
"constraint-projected model exchange-correlation hole", "machine-learned XC
hole", and "neural model hole normalization". My analysis narrows where to look;
it does not substitute for the search.

---

## Part 1 — Did we copy anything?

### 1.1 Verdict

**No evidence of plagiarism in the code.** But **the manuscript has an
attribution problem serious enough to sink it in review**, and one shipped
module is an unattributed reimplementation of someone else's architecture.

| check | finding |
| --- | --- |
| Verbatim third-party source vendored into the repo | **None found.** No file carries a foreign licence header, copyright notice, or a style discontinuity. |
| `Copyright` / `SPDX` / "Adapted from" / "Based on" markers | **Zero occurrences** across `src/`, `tests/`, `scripts/`. |
| Third-party libraries | `torch`, `e3nn` — both declared in `pyproject.toml` and used as libraries, not copied. Correct practice. |
| Citations in the 14-page methods manuscript | **Zero.** No `\cite`, no `\bibliography`, no `\thebibliography`, no references section. |
| Equations transcribed from other papers *by their equation number* | **Yes, several** — see §1.3. |
| Shipped code reimplementing a published architecture | **Yes, one** — see §1.2. |

The distinction that matters: nothing here is *stolen*. Almost everything is
*standard*, and standard work must be cited. A methods paper that writes down
Perdew–Zunger correlation, the Lieb–Oxford bound, Kato's cusp condition, the
uniform-gas Fermi hole, Slater exchange, Becke grids and the adiabatic
connection — and cites none of them — reads as if those are the authors'. That
is the finding to act on.

### 1.2 The one shipped module that is someone else's architecture

`AtomCenteredFactorizedAttentionBlock` (`src/attn_dft/attention.py`) is the only
nonlocal block v4 ships. Its own docstring says:

> "2026 AttF-style atom-centered factorized attention... The block follows the
> downsample-gate-upsample structure of **Eqs. 6-13**."

The source is Kulaev *et al.*, AI4X 2026 (https://openreview.net/forum?id=mC818000qd),
whose Eqs. (6)-(13) define the AttF block this class reimplements. *(Resolved: it is
now cited by name in `attention.py` and in the manuscript, `\cite{Kulaev2026}`.)*

This must be fixed before publication or release. Concretely: cite the paper by
author and DOI in both the docstring and §"Atom-Centered Factorized Attention"
of the manuscript, and state precisely what you changed (you specialize the
tensor product to scalar outputs at `lmax=2`, and you replaced their `exp(-rho)`
damping — see §2.4). Reimplementing a published block with credit is normal and
fine. Reimplementing it without credit is not.

### 1.3 Equations transcribed from other papers by equation number

The manuscript still contains passages such as:

- "The 2025 **appendix** prints a denominator with a minus sign" (line 1603)
- "Following the **2025 paper equation**, the distance factor..." (line 1815)
- "The dense nonlocal integral operator implemented from the **2026
  formulation**" (line 1851)
- "**Appendix A, Eqs. A3-A5**", "**Appendix B, Eqs. A15-A16**" (feature sections)
- "the weighted reaction-energy objective used in the **Skala supplement**"

These reference other authors' equation numbering directly. Citing a paper's
appendix by number while never naming the paper is the worst of both worlds — it
proves derivation without giving credit.

### 1.4 Concordance: what actually originates elsewhere

Nothing in this table is a criticism of the science. It is the citation list the
manuscript is missing. Verify each reference yourself; I am working from memory,
not a database.

| Equation / idea in ACHA-XC | Origin |
| --- | --- |
| `e_x = -(3/4)(6/π)^{1/3} Σ n_σ^{4/3}` | Dirac (1930); Slater (1951) |
| Fermi hole `1 - [3j₁(k_F u)/(k_F u)]²`, moments `3π/2`, `9/4` | Textbook UEG exchange hole (Parr & Yang; Dreizler & Gross) |
| `ε_c^{PZ81}(r_s, ζ)`, both branches, spin interpolation | Perdew & Zunger, PRB **23**, 5048 (1981), fitting Ceperley & Alder QMC (1980) |
| Coupling-constant average `∫₀¹ dλ`, hole formulation of `E_xc` | Harris & Jones (1974); Langreth & Perdew (1975); Gunnarsson & Lundqvist (1976) |
| **Model hole in relative coordinates `h(r,u)` with per-point normalization** | **Becke & Roussel (1989); Ernzerhof & Perdew (1998); Henderson–Janesko–Scuseria (2008).** This is the framework v4 sits in — decades old |
| Kato cusp `∂g_λ/∂u\|₀ = λ g_λ(0)` | Kato (1957); pair-density form Kimball (1973) |
| Reduced gradient `s`, iso-orbital indicator `α = (τ-τ_W)/τ_unif` | SCAN: Sun, Ruzsinszky & Perdew, PRL **115**, 036402 (2015) |
| Gate `1 - exp[-c(s²+(α-1)²)]` recovering the UEG | Same lineage (SCAN-type interpolation) |
| Local Lieb–Oxford bound `F_xc ≤ 2.273` | Lieb & Oxford, IJQC **19**, 427 (1981); pointwise use follows PBE/SCAN |
| Uniform coordinate scaling `E_x[n_γ] = γE_x[n]` | Levy & Perdew, PRA **32**, 2010 (1985) |
| Fractional-spin constancy / fractional-charge linearity | Perdew, Parr, Levy & Balduz, PRL **49**, 1691 (1982); Cohen, Mori-Sánchez & Yang, Science **321**, 792 (2008) |
| Sinkhorn diagonal scaling *(v2/v3, now removed)* | Sinkhorn & Knopp (1967); Cuturi (2013) |
| Pair density as an optimal-transport object *(v2/v3, now removed)* | Buttazzo, De Pascale & Gori-Giorgi (2012); Cotar, Friesecke & Klüppelberg (2013) — **the SCE/OT-DFT literature. v3 reinvented a known connection without knowing it.** |
| Neural XC functionals trained on reaction energies | DM21: Kirkpatrick *et al.*, Science **374**, 1385 (2021) |
| Constrained-enhancement prefactor, weighted reaction loss, TAE25 protocol | Skala: Luise *et al.*, arXiv:2506.14665 (2025) |
| Atom-centered factorized attention block | Kulaev, Protsenko, Ryabov, Guda, Burnaev & Vanovskiy, "Towards Data-Driven Nonlocal Density Functionals: Deep Learning DFT with Attention to approach Chemical Accuracy", AI4X 2026, https://openreview.net/forum?id=mC818000qd, Eqs. (6)-(13) — cited |
| Distance-weighted attention over grid points (dense reproduction removed; idea behind the density-mode block) | Kulaev, Protsenko, Ryabov, Guda, Burnaev & Vanovskiy, "Distance weighted self-attention for nonlocal density functional approximation by artificial neural network", AI4X 2025, https://openreview.net/forum?id=WCKeq3QW3k — cited |
| Real spherical harmonics, `lmax=2` | `e3nn` (Geiger & Smidt) — dependency, correctly used |
| Multicenter quadrature | Becke (1988) |
| Implicit / one-step differentiation of a fixed point | Standard (OptNet, deep declarative networks) |

### 1.5 What survives as genuinely yours

After subtracting everything above, three things remain that I could not trace
to prior art:

1. **Sum rules as pointwise *linear* constraints, imposed by closed-form affine
   projection, with the neural residual confined to the null space.** Classical
   model holes enforce normalization by solving a nonlinear equation for one
   shape parameter per point (Becke–Roussel) or by analytic construction
   (PBE hole). Casting charge + on-top + cusp as simultaneous linear rows in a
   unit-charge basis, so that `Π₀ = I − Aᵀ(AAᵀ)⁻¹A` makes constraint violation
   *structurally impossible* for any network output, is — as far as I know —
   new in this field. This is the strongest idea in the work.

2. **The LSDA anchor via a null-space direction with a closed-form amplitude**
   (Eq. `v4_anchor_amplitude`). Making `G = 0 ⟹ E = E_LSDA` an algebraic
   identity rather than a fitted limit, while every sum rule still holds, is
   a neat trick I have not seen.

3. **Quadrature-measure-preserving attention** (`log(w_i n_i)` folded into the
   softmax logits), which makes a grid attention operator invariant under grid
   refinement. *Note: this module was deleted in the v4-only cleanup.* It was
   arguably your most transferable contribution and it is now only in git
   history — see §2.7.

Point 1 is a real contribution and is defensible. But be precise in how you
claim it: **the novelty is the constraint-enforcement mechanism, not the hole
model.** A referee who knows Becke–Roussel and Ernzerhof–Perdew will react badly
to any phrasing that implies representing `h(r,u)` in a radial basis is new.

---

## Part 2 — Critical review of the science

These are new findings from this audit, not carried over from the previous
review. Several concern code I wrote; I state them plainly.

### 2.1 The pair density is not constrained to be non-negative — **critical**

`P^{σσ'}(r, r+u) ≥ 0`, equivalently `g ≥ 0`, equivalently
`h̄^{σσ'}(r,u) ≥ −n_{σ'}`, is not a refinement — it is the definition of a pair
density. v4 enforces charge, on-top and cusp exactly and **does not enforce
this at all**.

Measured, evaluating the hole on its own radial basis:

```
randomized parameters:   min g_ss = -262.5    min g_ud = -271.1
after analytic pretraining:  min g_ss = -2.99    min g_ud = -13.30
```

The pretrained value is the one that matters: this is not a pathological corner,
it is the model you get after the training recipe in the README. The
opposite-spin **on-top** value `ḡ^{↑↓}(r,0) = −13.3` is a negative on-top pair
density, which is meaningless.

This is a regression against v2, which had `Γ ≥ 0` by construction (Sinkhorn on
positive scores). In moving to a linear representation to gain exact sum rules,
positivity — which had been free — was lost, and nothing replaced it. The
symptom shows up in the energy too: over 12 random parameter sets the XC
**energy density reaches +0.92 Eh/bohr³**. The Lieb–Oxford cap bounds `e_xc`
from below only; nothing bounds it from above, and a positive XC energy density
in the hole gauge is a direct signature of an unphysical hole.

**Root cause** (§2.2) and **fixes** (§3.1).

### 2.2 Unit-charge normalization does not bound the hole — **critical**

Every basis function satisfies `4π∫x²B_k dx = 1`, which is what makes the charge
rule the elegant `Σ_k C_k = −δ_σσ'`. But unit *charge* says nothing about unit
*peak*. Measured peak values:

```
k= 0 fermi           max|B| = 0.017
k= 4 gaussian  β=12  max|B| = 7.465
k=11 slater    β= 6  max|B| = 8.594
k= 5 shell     β=0.15 max|B| = 0.003
                       ratio = 3359x
```

So the uniform coefficient bound `deviation_scale = 0.35` permits pointwise hole
excursions that differ by three and a half orders of magnitude depending on
which basis function the network loads. A coefficient of 0.35 on the sharp
Slater element produces `|h(0)| ≈ 3.0/λ³`, which for typical `λ` dwarfs `n_σ`.
The bound is meaningless as written. This is the mechanism behind §2.1.

### 2.3 Coefficients diverge at full spin polarization — **serious**

`λ_σ = ℓ_σ/k_{Fσ}` diverges as `n_σ → 0`, and the cusp target
`κ n λ_σ⁴` diverges with it:

| `n_↓` | `λ_↓` | `max\|C^{du}\|` |
| --- | --- | --- |
| 1e-1 | 0.68 | 0.45 |
| 1e-3 | 3.56 | 1.51 |
| 1e-6 | 35.7 | 3.7e3 |
| 1e-10 | 76.8 | 3.9e4 |

The energy stays finite because the channel carries weight `n_↓ → 0`, so this is
not visible in `E_xc`. It is visible in `∂E_xc/∂n_↓`: the derivative that goes
into the Kohn–Sham potential is a product of a diverging coefficient and a
vanishing weight, evaluated in floating point. Spin-polarized radicals and
stretched bonds — exactly the systems you want to be good at — sit in this
regime. Expect erratic SCF behaviour.

Note also that `1/k_{Fσ}` of the *source* spin is the wrong length scale for the
opposite-spin *correlation* hole in the first place; the physical scale there is
set by `r_s` (or the Thomas–Fermi screening length), not by the source spin's
Fermi wavelength.

### 2.4 The cusp constraint is a modelling assumption, not the exact condition

The manuscript is honest that the prior for `g_λ(0)` is not exact, but the
logical status deserves sharper statement. The exact result is

```
∂_u ḡ|₀ = Σ_q w_q λ_q g_{λ_q}(0),      ḡ(0) = Σ_q w_q g_{λ_q}(0)
```

The code imposes `∂_u ḡ|₀ = κ ḡ_model(0)` with `κ` from the analytic prior. This
is exact only if the model's on-top value happens to equal the prior's. Since
`ḡ(0)` is deliberately left free to be learned, the constraint actually asserts
that *the λ-resolved shape of `g_λ(0)` follows the prior even when its magnitude
does not*. That is a defensible interpolation, but it is an assumption, and it
is testable: compare against exact `⟨g_λ(0)⟩` for He and H₂ from full-CI. Do
that before claiming the cusp is "enforced".

### 2.5 Lieb–Oxford constant is the loose 1981 value

`LIEB_OXFORD_FACTOR = 2.273` corresponds to `C_LO = 1.68`, the constant Lieb and
Oxford proved in 1981. The best known numerical bound is `C_LO ≈ 1.6358`
(Chan & Handy), giving `F_xc ≤ 2.215`. Using the looser value is *safe* but
leaves a real constraint unexploited. Also state explicitly in the manuscript
that applying the bound **pointwise** is a strictly stronger condition than the
integral theorem — a sufficient condition, the same choice SCAN makes — because
as written a reader may think you are imposing the theorem itself.

### 2.6 The spherical average is an unflagged approximation

`h̄(r,u)` is the *spherically averaged* hole. That is exact for the energy —
the Coulomb kernel is isotropic, so only the spherical average contributes — and
that argument should be stated explicitly in §Representation, because a referee
will ask. What is genuinely lost is that the model cannot represent hole
anisotropy, which matters for the *potential* (`v_xc` sees the density
variation) and for any future property beyond the energy. Say so.

### 2.7 The measure-preserving attention was deleted

`MeasurePreservingLatentAttention` — the `O(N L)` global attention with
`log(w_i n_i)` in the logits, invariant under grid refinement — was removed in
the v4-only cleanup because v4 uses only the local atom-centered block. Judged
purely as dead code that was right. Judged as scientific strategy it is a loss:
it was the most transferable idea in the repository, and v4 now has **no
long-range mechanism at all** in the hole. Dispersion is left entirely to the
`R^{-6}` module, which the manuscript itself calls minimal. Restore it as an
optional global-context branch, or state clearly that v4 is short-ranged by
construction.

### 2.8 Manuscript and code have diverged badly

Of 2740 manuscript lines, roughly **1600 (58%) document code that no longer
exists**: v1/v2/v3 (lines 137–990), the feature-preprocessing sections for
deleted descriptors (1486–1725), dense attention (1748–1877), the 2025
functional (1878–1974) and the B3LYP-enhancement functional (2170–2243).

That is a problem beyond tidiness. Those deleted sections are precisely the most
derivative material in the document — the transcribed appendix equations of
§1.3. As it stands the manuscript's largest single component is uncited
reproduction of other people's equations for software that is no longer shipped.
Cut them. Keep only the v3 no-go propositions, which justify the v4 design.

### 2.9 Smaller equation-level points

- **Basis conditioning is fine.** `cond(AAᵀ)` is 14 (same-spin) and 250–550
  (opposite-spin) across `λ ∈ [0.1, 5]`. The `1e-12` ridge is not doing load-bearing
  work. No action needed — I checked because the projection would be fragile if it were.
- **The basis is not orthogonalized and its completeness is untested.** Twelve
  functions with hand-picked exponents. Show a convergence study: does `E_xc`
  change when `K` doubles? Right now `K = 12` is asserted, not justified.
- **`exchange_only` silently changes the anchor** from LSDA to Slater exchange
  and disables two channels. That is correct and necessary for scaling
  exactness, but it means `exchange_only=True` is a different functional, not an
  ablation switch. Rename or document prominently.
- **No constraint ties the four spin channels to pair symmetry.** `P^{σσ'}(r,r')
  = P^{σ'σ}(r',r)` relates the `ud` hole at `r` to the `du` hole at `r'`. v4
  parameterizes them independently and never checks consistency. v2 enforced it.
  Worth at least a diagnostic.

---

## Part 3 — Concrete improvements

### 3.1 Enforce positivity without losing linearity (fixes §2.1–§2.2)

Do **both**:

**(a) Normalize the deviation directions by sup-norm.** Replace the raw
null-space projection with directions rescaled so that a unit coefficient means
a unit fractional change in the hole:

```
B̃_k(x) = B_k(x) / max_x |B_k(x)|
```

so that `ΔC` bounded by `deviation_scale` bounds `|Δh|/n` uniformly across the
basis. This alone removes the 3359× spread and makes `deviation_scale` a
physically meaningful knob. It costs nothing — it is a rescaling of the basis
with a compensating rescaling of the moments.

**(b) Add a positivity projection.** After the affine projection, the physical
constraint is `Σ_k C_k B_k(x) ≥ −n_{σ'} λ³` for all `x`. Evaluated on a fixed
quadrature `{x_m}` this is a finite set of *linear inequalities*, so the exact
object is a projection onto the intersection of an affine subspace and a
polyhedron. Two practical routes:

- *Cheap and differentiable:* one Dykstra iteration — project onto the
  inequalities, then back onto the affine set — and report the residual
  violation as a diagnostic. Not exact, but it removes the gross violations.
- *Exact:* a small differentiable QP (`K = 12`, ~40 inequality rows) per grid
  point. `OptNet`-style implicit differentiation makes this tractable; it is
  `O(N K³)` which is still linear in grid size.

A third option worth considering, which makes positivity structural: represent
the *pair factor* rather than the hole,

```
ḡ^{σσ'}(r,u) = [Σ_k a_k φ_k(x)]²
```

so `g ≥ 0` by construction, and impose the sum rule on the resulting `h`. The
cost is that the sum rule becomes *quadratic* in `a` — you would trade the
closed-form projection for a small Newton solve per point. Given that the
closed-form projection is the paper's main novelty, I would keep the linear form
and pay for positivity with (a) + (b).

### 3.2 Fix the diverging length scale (fixes §2.3)

Use a bounded, physically motivated scale that does not diverge with `n_σ → 0`:

```
λ_σ = ℓ_σ / (k_{Fσ} + c k_TF),    k_TF = (4 k_F/π)^{1/2}
```

or simply `λ_σ = ℓ_σ / (k_{Fσ} + a/r_s)`. Both keep `λ` finite as one spin
channel empties. For the opposite-spin channel specifically, use an `r_s`-based
correlation length rather than the source spin's Fermi wavelength — it is the
physically correct scale and it removes the divergence at the same time.

Then add a regression test on the `ζ → 1` limit asserting coefficients stay
`O(1)` and `∂E/∂n_↓` stays finite. This is exactly the class of bug that only a
limit test catches.

### 3.3 Add the constraints that are still missing

Ranked by expected benefit per unit effort:

1. **Fractional-charge linearity (PPLB).** `E(N)` piecewise linear between
   integers. This is the delocalization error, and it drives barrier heights and
   charge transfer — where enhancement-factor functionals are weakest and where
   an explicit hole should win. Requires fractional occupations, so it belongs in
   the SCF stage, not the frozen-density stage.
2. **Opposite-spin on-top bound** `0 ≤ ḡ^{↑↓}(r,0) ≤ 1`, a single linear
   inequality per point — trivially added by §3.1(b) and directly fixes the
   −13.3 measured above.
3. **Pair symmetry diagnostic** between the `ud` and `du` channels (§2.9).
4. **Large-`u` decay.** Nothing currently forces `h → 0` faster than the
   slowest basis exponent. Check the asymptotics of the learned hole.

### 3.4 Publication hygiene

1. **Add a bibliography.** Every row of §1.4 becomes a citation. This is not
   optional.
2. **Name and cite the AttF source paper** in the docstring and the manuscript.
3. **Delete the 1600 manuscript lines describing removed code** (§2.8).
4. **Frame the novelty claim as the constraint mechanism**, explicitly
   positioned against Becke–Roussel and Ernzerhof–Perdew model holes, not
   against "nobody has learned a hole before".
5. **Acknowledge the OT-DFT connection** for the removed v2/v3 — the Sinkhorn
   pair-density route rediscovered the strictly-correlated-electron / optimal
   transport formulation. Citing Gori-Giorgi *et al.* turns an
   embarrassment into a competent literature-aware remark.
6. **Run the prior-art search** described at the top of this document.

---

## Summary

Nothing was stolen. The code is original work and the third-party dependency is
handled correctly. But the manuscript cites nothing while transcribing standard
DFT results and another group's appendix equations, and it ships a
reimplementation of a published attention block identified only by equation
number — that combination would be read as an attribution failure by any
referee, and it is the single most urgent thing to fix.

On the science: the constraint-projection mechanism is a real contribution and
worth defending, but it currently buys exact sum rules at the cost of a
physically invalid pair density — `g` reaches `−13` in the *pretrained* model,
and the XC energy density can go positive. That is not a tuning problem; it is a
missing constraint, and §3.1 says how to add it without giving up the linear
projection that makes the method attractive in the first place. Fix positivity
and the diverging length scale, add the citations, cut the stale manuscript
sections, and this becomes a defensible paper.
