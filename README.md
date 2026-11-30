# ACHA-XC

**Adiabatic-Connection Hole Attention Exchange-Correlation Functional**

A neural exchange-correlation functional that learns the coupling-constant-averaged
XC hole in **relative coordinates**, `h(r, u)`, expanded in a fixed unit-charge
radial basis with network-predicted per-point coefficients.

In that representation every exact condition becomes a **pointwise linear
constraint**, imposed by closed-form projections, and the integral over `u` is
analytic — no pair quadrature, no softened Coulomb kernel, no Hartree
subtraction. Cost is `O(N_grid · K)` with `K = 13`.

This is a trainable functional core, not a trained production functional.
Accuracy claims require training on high-level reference data and held-out
self-consistent benchmarks.

## Exact conditions

Verified in `tests/test_radial_hole_v4.py` and `tests/test_semilocal_ac.py`
with **randomized parameters** — these hold for any `θ`, not just at
initialization. 202 tests total.

| condition | residual |
| --- | --- |
| uniform-gas (LSDA) limit | `0` |
| size consistency, 50–5000 bohr | `≤ 2e-16 Eh` |
| hole charge `4π ∫ u² h du = -δ_σσ'` | `≤ 5e-12` |
| same-spin Pauli on-top `h(r,0) = -n_σ` | `≤ 1e-11` |
| coupling-averaged cusp ratio | `≤ 9e-15` |
| pair-factor positivity `ḡ(r,u) ≥ 0` relative to the local density, at the 47 constraint nodes (a model constraint, not exact `P ≥ 0`) | `≥ -1e-14` at the nodes |
| **opposite-spin on-top `0 ≤ g(0) ≤ 1`** | satisfied |
| exchange uniform scaling `E_x[n_γ] = γ E_x[n]` | `≤ 1e-14` rel., including a hydrogenic density's tail |
| local Lieb–Oxford per spin, `e_σ ≥ −C_LO n_σ^{4/3}` | enforced; implies the total bound at every `ζ` |
| single precision | float32 agrees with float64 to `1e-4` rel. with active heads |
| spin-label symmetry | `0` |
| **spin scaling `E_x[n↑,n↓] = ½(E_x[2n↑]+E_x[2n↓])`** | `≤ 1.7e-16` rel. |
| fractional charge `E_xc[f·n_1s] = -f²·5Z/16` | **not satisfied by the production model** (`f^(4/3)`, up to `46 mEh`); `0.003 mEh` only with `use_hartree_endpoint=True`, a test configuration valid for at most one electron per spin |
| **one-electron `E_xc[n_1s^Z] = -5Z/16`** | `≤ 1e-14 Eh` for every hydrogenic density, independent of the parameters |
| **one-electron correlation `E_c[n_1s] = 0`** | `≤ 1e-14` rel. |
| AC bounds `w_∞^eff ≤ e_xc ≤ w_0` | by construction; `w_∞` is the point-charge-plus model value, not an exact pointwise bound |
| **vacuum contributes nothing to `E_xc`** | `≤ 1e-12 Eh` |
| local Lieb–Oxford `0 ≤ F_xc ≤ 2.215` | enforced (two-sided C¹ cap) |
| pair symmetry in local form, `ḡ^{↑↓}(r,u) = ḡ^{↓↑}(r,u)` | exact by construction (the nonlocal `P^{σσ'}(r,r') = P^{σ'σ}(r',r)` is out of reach of a local hole) |

Cost, 200k grid points, forward + backward: **18.6 s**.

## Method

With `λ_σ = ℓ_σ / k_Fσ` and every basis function normalized to unit charge:

```text
hole charge     sum_k C_k                        = -delta_ss'
Pauli on-top    sum_k C_k b_k                    = -ell^3/(6 pi^2)
cusp ratio      sum_k C_k [b'_k - kappa lam b_k] = kappa n lam^4
energy          e_xc = 1/2 sum_s (n_s/lam_s)[C^ss.mu + chi_sbar C^{s sbar}.mu]
```

### Where attention enters, and where it must not

The nonlocal block builds a message for each grid point from the atoms within a
4 bohr cutoff, and that message feeds the **correlation branch only**.

It cannot enter the scaling branch. That branch drives the hole scale `ℓ` and
the same-spin exchange shape, which together carry `E_x[n_γ] = γ E_x[n]`; the
message measures distances in bohr against a fixed cutoff and is therefore not
covariant under `n_γ(r) = γ³n(γr)`. Feeding it to the scaling branch violated
that condition by **6%**, with the rest of the model exact to `1e-16`.

Making the cutoff dimensionless instead (`x = k_F|r − R_A|`) would restore
covariance but destroy size consistency: `k_F → 0` in the density tail, so every
atom in the system would fall inside the cutoff of every vacuum point.
Confining the message to correlation keeps both properties, and is where
nonlocality physically belongs — exchange is a one-body-density-matrix object
whose semilocal model is already scaling exact.

So attention learns exactly one thing: **how the XC hole should deviate from its
analytic semilocal prior, given the arrangement of nuclei nearby.** Every
deviation still passes through `Π₀`, so it can never break hole charge, on-top
or cusp; the line search keeps it positive; and `G(s,α)(1−θ₁)` switches it off
entirely at the uniform gas and in one-electron regions. Attention lives in the
null space of the exact conditions.

Two caveats worth stating plainly. It attends to **atoms, not to the density**,
so `E_xc` depends explicitly on nuclear positions and is not a pure functional
of `n` — consistent for a fixed molecular framework, but not universal. And it
has **never been trained**: every number here comes from analytic conditions and
randomized parameters.

**What "attention" means here, precisely.** The atom-centred block keeps the
name of the paper it comes from, but it has no softmax and no query–key
products: it is a grid→atom→grid message pass with learned radial filters and
spherical harmonics, i.e. one equivariant message-passing layer. Genuine
softmax attention appears twice. The **density attention** of
`--nonlocal-mode density` attends, from each grid point, over the electrons
within 4 bohr (below). The coupling-constant transformer acts within each grid
point: its tokens are all functions of `(h, η)` at that point, so it can see
nothing a network with `Q+1` outputs on `(h, η)` cannot, and it is tested
against an attention-free control (`--lambda-head mlp`).

### Density attention: exact, local, density-only

For each head, with queries, keys and values from the local embedding and
`μ_j = w_j n_j` the electrons in grid cell `j`,

```text
A_ij = μ_j · (1 − u_ij²/r_c²)³ · exp(q_i·k_j/√d − γ_h u_ij²)       (u < r_c = 4 bohr)
o_i  = Σ_j A_ij v_j / (ε + Σ_j A_ij)                                (ε = 1e-6 electrons)
```

the quadrature of a two-point integral over the density. Measured, with
weights small enough that nothing saturates and a block contributing
−8.8e-2 Eh:

| property | residual |
| --- | --- |
| arbitrary translation | `2.2e-16 Eh` |
| rotation | `4.4e-16 Eh` |
| size consistency, 1500-point fragments | `6.7e-16 Eh` |
| translated N₂ on its own PySCF grid | `1e-9` rel. (grid rounding) |
| position gradient vs finite differences | `≤ 1e-6` |

It replaces a Nyström factorization through anchors on a lattice fixed in
space, which was not translation invariant: 5.8e-5 Eh (0.04 kcal/mol) on N₂,
6.1e-5 Eh in the same test. The weights `μ_j` make it converge with the grid,
which a softmax over raw grid points does not; the envelope is a polynomial in
`u²`, `C²` at the cutoff and smooth at the self-pair; the sink sends the output
smoothly to zero in vacuum; no nuclear positions enter. The price is cost:
`O(N·N_c)` with `N_c` the points within 4 bohr — 44% of all pairs for N₂ — so
on a CPU one forward pass takes 7.6 s against 2.3 s for the old block (N₂,
level 3, float64). It is meant for a GPU.

### What `ℓ` is, and is not

`ℓ` is **not** the width of the same-spin hole. The prior is
`ḡ = 1 − f(ℓx)²` with `x = u/λ` and `λ = ℓ/k_F`, so the argument is
`ℓx = ℓ(u k_F/ℓ) = k_F u` — **`ℓ` cancels identically**. The prior is the same
function of the physical separation `u`, with the same energy, for every `ℓ`
(verified: the energy moment agrees to ten decimals across a factor of ten
in `ℓ`).

What `ℓ` sets is the length scale of the *learned correction*. This is
deliberate: it makes the uniform-gas limit hold for **any** `ℓ`, so the network
can never break it by driving the width. Nothing is lost — the width of the
*total* hole is still free, expressed through a correction that can move weight
from small to large `u` at fixed charge and on-top value.

But it does mean **`ℓ` cannot calibrate an energy**: in a one-electron region
the correction is gated off and only the `ℓ`-independent prior survives. The
one-electron calibration therefore uses a null-space direction (a difference of
two shell Gaussians, with zero charge, zero on-top and zero cusp) instead.

The opposite-spin `λ_os` is different and genuinely physical: its cusp target
`κ n λ_os⁴` carries the density explicitly.

> `(ℓ, ΔC)` has a soft flat direction — a stretched correction with reduced
> amplitude is nearly the same hole as an unstretched one with larger
> amplitude. Watch `transport.scale_saturation(result)`; if
> `saturated_fraction` climbs while the loss plateaus, raise
> `--scale-weight-decay`.

### Spin scaling, and what each branch may read

Exchange is diagonal in spin, so it decomposes exactly:

```text
E_x[n↑, n↓] = Σ_σ E_x^σ[n_σ]     (equivalently  = ½(E_x[2n↑] + E_x[2n↓]) )
```

That forces the architecture. **A same-spin channel may read only its own spin.**
It is fed `(s_σ, α_σ)` with `α_σ = (τ_σ − τ_W,σ)/τ_unif,σ`, and its hole scale,
shape deviation and one-electron calibration are gated by spin-resolved gates.
The **correlation branch** keeps the total-density `s`, `α`, `r_s`, `ζ` — correct
there, because opposite-spin correlation is not a one-spin object.

Two further steps were needed for the relation to hold *exactly*:

- **The uniform-gas blend is applied per channel.** A single
  `e = G·e_hole + (1−G)·e_anchor` multiplies an energy already summed over
  channels by a total-density gate, and no such product decomposes:
  ```text
  e = Σ_σ [ G_σ e^σσ + (1−G_σ) e_x^S,σ ] + [ G e^os + (1−G)(e_anchor − e_x^S) ]
  ```
  The uniform-gas limit is untouched — every gate vanishes there and this
  collapses to `e_anchor` identically.
- **Lieb–Oxford is capped per spin**, as `½·LO(2e_σ, 2n_σ)` — by the
  spin-scaling relation itself this is the same enhancement bound applied to one
  spin, and no weaker than the total cap.

> The strong-coupling bound `e_xc ≥ w_∞` is irreducibly a total-density
> statement and **cannot** be spin-resolved. In exchange-only mode it is
> redundant — the AC functional consuming `w_0` imposes it on the interpolated
> energy — so it is skipped there.

Result, against a spin-Slater control returning exactly zero: **≤ 1.7e-16** over
four parameter draws and three densities, from **4.7** before.

### Assembly

Coefficients are assembled as `C = C_prior + G(s,α) · Π₀[ΔC_θ]`, where
`Π₀ = I − Aᵀ(AAᵀ)⁻¹A` is the null-space projector — the neural term can never
break a sum rule. `C_prior` is built so its energy density is exactly
`e_x^Slater + n ε_c^PW92` (Perdew–Wang 1992, matching libxc's `LDA_C_PW_MOD`
to 4e-12), which makes the uniform-gas limit an architectural
guarantee rather than a training outcome.

### One-electron exactness

`E_xc[n_1s] = -E_H` is now **structural**, not trained. The hole scale `ℓ`
cannot be the calibration knob: with `ḡ = 1 - f(ℓx)²` and `x = u/λ`,
`λ = ℓ/k_F`, the argument is `ℓx = k_F u`, so **ℓ cancels identically**. The
knob is instead a null-space direction — a difference of two shell Gaussians,
which has zero charge, zero on-top value and zero cusp.

The target is one universal constant. Since `∫n^{4/3} = (27π/64)π^{-4/3} Z`,

```text
E_x^Slater[n_1s^Z] = -(81/256) 6^(1/3) π^(-2/3) Z = -0.2680375 Z
F_1 = (5/16) / 0.2680375 = (80/81) 6^(-1/3) π^(2/3) = 1.1658816
```

`Z` cancels, because both energies are linear in `Z` under `n^Z(r) = Z³n¹(Zr)`.
Imposing `F_1` therefore makes *every* hydrogenic one-electron density exact at
once. Everything the network drives — the hole **scale** as well as the shape
deviation — is gated by `(1 - θ₁)`, so the result does not depend on the
parameters.

On the hydrogen 1s density (exact = −5/16 Eh):

| functional | error |
| --- | --- |
| SCAN, TPSS | 0.00 mEh (exact by construction) |
| **ACHA-XC** (hole and AC) | **0.000 mEh** (exact to rounding) |
| PBE | 0.58 mEh |
| M06-L | −3.55 mEh |
| LDA | 22.3 mEh |

The construction fixes the hole's energy *moment* exactly, and that is enough:
the energy is exact to rounding for every hydrogenic density and every
parameter value. An earlier version reported a **0.125 mEh** residual and called
it structural. It was a leak. The uniform-gas blend
`e = G_σ e_hole + (1 − G_σ) e_x^Slater` keeps `1 − G_σ = e^{-4(1+s²)}` of
*uncalibrated* Slater exchange even where `α_σ = 0`. That cost `0.125·Z` mEh for
every hydrogenic density, and the same in every single-orbital channel. The
blend gate now opens fully in single-orbital channels,
`G̃_σ = 1 − (1 − G_σ)(1 − e^{-(α_σ/0.1)²})`, which differs from `G_σ` by less than
`4e-44` at the uniform gas.

Both used to be weaker. The semilocal invariants were computed with densities,
`τ` and `τ_unif` clamped at `1e-7` — absolute scales, reached below `n ≈ 1e-5`
in every tail — so `α` tended to 1 instead of 0 there and reopened the network
(spread up to 3e-4 mEh between draws, 5.7e-3 between grids), the Lieb–Oxford cap
replaced the tail exchange by `0.074 e_x^LDA`, and uniform scaling held to 4e-5.
They are now exact ratios, `α = τ/τ_unif − (5/3) s²/d_s(ζ)`, on the true
densities down to a precision-dependent vacuum floor. The hole model also leaked
`(1 − G)` of the LSDA correlation into one-electron densities (−0.023 mEh in H);
its correlation is now multiplied by `1 − θ`, exactly zero for one electron and
`< 4e-44` from one at the uniform gas.

### Fractional charge: broken semilocally; `v_H` repairs it only for one electron

Piecewise linearity of `E(N)` requires `E_xc[f·n_1s] = -f²U[n_1s]`, but
`e_x^Slater[f·n] = f^(4/3) e_x^Slater[n]`, and `U[f·n] = f²U[n]` is nonlocal.
**No functional of `n^(4/3)` can satisfy it** — the semilocal error reaches
`46 mEh` at `f = (2/3)^(3/2)`.

The fix is not exact exchange. A one-electron density has a rank-one density
matrix, so its exchange hole is exactly `-n(r')` and

```text
w_0(r) = -n(r) v_H(r) / 2
```

Because `v_H` is **linear** in the density, `-½(fn)(f v_H) = -f²(½ n v_H)` —
exactly the exponent required. Supplying `v_hartree` therefore makes fractional
charge exact:

| f | with `v_H` | exact `-f²U` | without (`f^(4/3)`) |
| --- | --- | --- | --- |
| 0.25 | −0.019531 | −0.019531 | −0.049216 |
| 0.50 | −0.078124 | −0.078125 | −0.124016 |
| 1.00 | −0.312497 | −0.312500 | −0.312500 |

**46 mEh → 0.003 mEh** for these one-electron densities.

**This endpoint is off by default (`use_hartree_endpoint=False`), and it must
stay off for any system with more than one electron per spin.**

- **Why it fails for many electrons.** `−½ Σ_σ n_σ v_H[n_σ]` assumes the
  same-spin hole is `−n_σ(r')`, which integrates to `−N_σ` rather than `−1`. Its
  `α`-only gate fires in the core of every atom, where one orbital dominates,
  and there it places N₂ 3.7 Eh below LSDA. No semilocal indicator can tell that
  a system as a whole holds one electron.
- **Why it is not free.** An SCF code builds the Coulomb matrix in the AO
  basis, not `v_H` on the XC grid. The grid potential costs `O(N_grid·N_ao²)`
  integrals. Used self-consistently, it would also need its own term in the Fock
  matrix.

The dataset builder therefore stores `v_hartree` only with `--hartree-potential`,
and the production functional does not read it. **For the production model,
fractional charge follows `f^(4/3)`.**

### Adiabatic-connection interpolation

A second functional represents the *shape* of the coupling-constant curve
rather than `E_xc` directly:

```text
e_xc = w_inf_eff + [w_0 - w_inf_eff] * Phi,   Phi = 2/(1 + sqrt(1+a)) in (0,1)
```

`w_0` is the λ→0 endpoint (exchange). `w_∞` is the λ→∞ strictly-correlated-electron
limit from the point-charge-plus model: `−0.89593/r_s` per electron in production,
the Wigner calibration. Because `Phi` is a sigmoid, `w_∞^eff ≤ e_xc ≤ w_0` holds
identically.

The lower bound is a model statement, not an exact pointwise condition.
Monotonicity of `W_λ` gives `W_∞ ≤ E_xc` only for the exact, nonlocal `W_∞`, and
in every density tail the exact conventional-gauge energy density falls below
`−1.44 n^{4/3}`.

The network predicts one bounded scalar field, which is also what makes the result
distillable to closed form.

Two variants ship:

| class | `w_0` | cost | fractional charge |
| --- | --- | --- | --- |
| **`SemilocalACFunctional`** | the model's own exchange hole | `O(N)`, **production** | `f^(4/3)` (the `v_H` endpoint is a test configuration; see above) |
| `ACInterpolationFunctional` | Fock exchange | hybrid, reference only | exact to `1e-11 mEh` |

The semilocal variant measures **3.2 µs/grid point** at N = 32768 and needs no
orbitals beyond the meta-GGA variables.

```python
from attn_dft import SemilocalACFunctional

model = SemilocalACFunctional(
    hidden_dim=128, num_layers=3,
    nonlocal_mode="attf",      # atom-centred and fast; "density" is exact
                               # density-only attention, several times slower on CPU
    lambda_nodes=8,            # >0: transformer over the coupling constant
)
out = model(rho_up=..., rho_down=..., ...)   # same signature as the hole model
out.xc_energy          # scalar; use model.energy(...).total_xc_energy for the
                       # standard XCResult wrapper used by the training scripts
out.phi                # the interpolation field, in (0, 1)
out.lower_bound_residual   # e_xc - w_inf_eff, >= 0 by construction
out.correlation_strength   # eta = (w_0 - w_inf)/|w_0|
```

### Three-point interpolation

The shape already carries the correct `λ^(-1/2)` strong-coupling tail, so
matching its coefficient to the zero-point term **determines** `a` outright:

```text
a = ((w_0 - w_inf) / w'_inf)^2 ,    w'_inf = (3/4)(4π/3)^(1/2) n^(3/2) = 1.535 n^(3/2)
```

Both endpoints *and* the leading approach to the strong-coupling one are then
satisfied together. `w'_inf` follows from the point-charge-plus model: Gauss's
law inside a uniformly charged sphere gives a purely harmonic well, so
`ω = (4πn/3)^(1/2)` and the 3-D zero-point energy is `(3/2)ω` per electron;
by Hellmann–Feynman `W'_∞` is half of it, `(3/4)ω`. The `n^(3/2)` exponent is fixed
independently by uniform scaling.

> This is the gradient-free coefficient `C = 1.535` of the Seidl–Perdew–Kurth
> point-charge-plus model (PRA 62, 012502 (2000)). An earlier version used the
> full zero-point energy and was a factor of two too large.
>
> The omitted gradient term matters for atoms: for a hydrogenic He density
> `C∫n^{3/2} = 1.59`, against the SCE value of `0.62`. It enters only as a
> *descriptor*, never as an imposed constraint, so it can cost accuracy but can
> never violate an exact condition.

### A transformer over the coupling constant

With `lambda_nodes > 0` the scalar head is replaced by a transformer that
predicts the whole curve `W_λ` on a Gauss–Legendre grid, with **both exact
endpoints as frozen input tokens** — the network is never asked to produce them,
so it cannot violate them.

```text
W_λq = w_0 - (w_0 - w_inf) S_q ,   S_q = Σ_{p≤q} s_p ,   s ~ softmax over Q+1 logits
```

The extra logit absorbs the remainder, so `s_p > 0` and `Σ s_p < 1`. Hence for
**any** parameters: `S_q` is non-decreasing so `∂W_λ/∂λ ≤ 0` (what
Hellmann–Feynman plus the variational principle require); `w_inf ≤ W_λ ≤ w_0`;
and `W_0 = w_0`. Not clipping — the parametrization.

The output is a *difference* of two quadratures on identical nodes, so the rule's
error cancels identically and the uniform-gas limit stays exact in closed form.
Cost: 3.56 → 6.69 µs/grid point.

**Measured against an attention-free control.** Every token is a function of
`(h, η)` at one grid point, so the attention can see nothing a network with
`Q+1` outputs on `(h, η)` cannot. `--lambda-head mlp` keeps everything else
identical and replaces only the token mixing. Three paired seeds, same protocol
as the on-top ablation, held-out atomization MAE in kcal/mol:

| | transformer | MLP control | transformer − MLP |
| --- | --- | --- | --- |
| held-out, best epoch | 40.63 ± 0.53 | 40.32 ± 0.79 | +0.31 ± 0.22 |
| held-out, final epoch | 41.00 ± 0.54 | 40.69 ± 0.90 | +0.31 ± 0.22 |
| head parameters | 11 074 | 6 602 | |
| CPU time per run | 2217 s | 692 s | |

The transformer wins in 0 of 3 seeds: a tie (t = 1.4) at 68% more parameters
and 3.2× the training cost. Seven training reactions cannot exclude an
advantage at scale, but on the data seen so far the attention over the coupling
constant earns nothing. `experiments/ablate_lambda_head.py` reproduces it.

Both arms sit near 40 kcal/mol, about twice the 22.79 of the on-top ablation
above under the same protocol. That number predates the spin-resolved exchange
and later changes; which of them moved it is not isolated. This revision's
corrections are not the cause: from the same seed, the code before and after
them gives 44.408 vs 44.411 kcal/mol after seven epochs.

Full derivations, and the machine-learning architecture in full detail:
[`docs/methods.tex`](docs/methods.tex).

## The on-top pair density

The opposite-spin channel was seeded with `g_λ(0) = 1 − λ(1 − g_*)`,
`g_* = 1/(1+r_s)`. Measured against **exact full-CI** on-top pair densities
`g_os(0) = 2P(r,r)/n(r)²`:

| system | exact | `1/(1+r_s)` | ratio |
| --- | --- | --- | --- |
| He | 0.7048 | 0.4634 | 1.52 |
| H₂ (Rₑ) | 0.5464 | 0.3754 | 1.46 |
| H₂ (2Rₑ) | 0.3616 | 0.3260 | 1.11 |
| H₂ (4 a₀) | **0.1671** | 0.3169 | **0.53** |

~50% too small at equilibrium — and **the sign reverses at dissociation**. At
4 a₀ the exact on-top collapses toward 0.01 as the electrons localize on
separate atoms, while a function of `r_s` alone returns 0.32 and rises. That
collapse *is* static correlation, and no local function of `n` can see it.

### The fix, and where it belongs

`Φ` and the coupling average are the same kind of object — dimensionless, in
`(0,1)`, → 1 uncorrelated, → 0 strongly correlated:

```text
<g(0)> = ∫₀¹ g_λ(0) dλ = 1 − (1 − g_*)/2 = (2 + r_s)/[2(1 + r_s)]
```

so `<g(0)>` is a candidate **anchor** for `Φ`, not just a descriptor. Taken
literally it is a function of `r_s` and adds nothing; the content is the
nonlocal correction, supplied through the embedding that carries the attention
message. It joins the anchor with its own learned weight:

```text
logit Φ_anchor = logit Φ_UEG + G[ m_isi ΔISI + m_ot Δ_ontop ],   m = 2σ(p) − 1
```

with every `p` initialized to zero, so an untrained model is exactly the
anchored one.

`Φ_anchor` carries **correlation, not the total**: `e_anchor = w_0 + (1 − θ♯) e_c^PW92`,
the model's own exchange plus PW92 correlation, which is LSDA at the uniform gas.

An earlier anchor reproduced `e_xc^LSDA` itself. That anchor clamps wherever the
calibrated exchange is deeper than LSDA, which covers all of He and H₂ and every
1s core. There the untrained energy was `min(e^LSDA, w_0)`, correlation was zero
over 43–87% of a molecule's XC energy, and the head's gradients were attenuated
by about `1e-6`.

> **Placement matters.** Attaching `g(0)` to the exchange sub-model leaves it
> inert — correctly, since `w_0` is by definition the λ→0 *exchange* endpoint
> while the on-top factor is a *correlation* quantity. In this construction
> correlation lives entirely in `Φ`.

### Measured, three paired seeds

Held-out atomization MAE (kcal/mol), CCSD(T)/cc-pVDZ set, 7 reactions training
/ 3 held out, 20 epochs, identical except whether the head trains:

| seed | learned | frozen | difference |
| --- | --- | --- | --- |
| 0 | 15.76 | 43.70 | −27.94 |
| 1 | 37.30 | 46.82 | −9.52 |
| 2 | 15.32 | 45.17 | −29.85 |
| **mean** | **22.79** | **45.23** | **−22.44** |

3/3 seeds, mean −22.44 ± 6.48, paired *t* = −3.5 — **14× the frozen arm's seed
spread**.

> **On paired seeds.** A single run's held-out error on this set ranges from 11
> to 217 kcal/mol depending only on initialization. Two earlier comparisons in
> this project were reported as improvements and retracted, both because they
> rested on single runs. No claim here rests on fewer than three paired seeds.
> `experiments/ablate_ontop_anchor_ac.py` is the harness.

> **Caveat on the ablations above (November 2026).** Both ablation tables
> predate the Phase 0 fixes: the anchor of `Φ` (which clamped on molecules)
> and the quadrature weights (negative weights were dropped, biasing the
> held-out atomization energies by +3 to +6 kcal/mol). They also rest on
> UCCSD(T)/cc-pVDZ labels, which lie 6–34 kcal/mol below the basis-set limit,
> on 20 optimizer steps, and on the best epoch evaluated on the held-out set.
> On those labels, untrained SCAN at the same densities scores 18.4 kcal/mol,
> and the untrained functional after Phase 0 scores 20.6. The tables record
> what was run; they cannot rank functionals.

## How training works

Three stages. Each solves one part of the problem, and none differentiates
through the SCF loop.

**Stage 1 — conditions with no data.** Hydrogenic and uniform-gas densities,
whose XC energy is a formula. Conditions that hold *by construction* are
verified, not fitted — optimising an identity only injects noise. The one
genuinely fitted condition is fractional-spin constancy.

**Stage 2 — reaction energies at a fixed density.** A conventional functional
(B3LYP by default) supplies densities and orbitals. Everything except XC is
computed once from that density and stored as `base_energy`, so

```text
E_total = E_base + E_xc[n; theta]
```

with all parameters in the second term. One forward pass per molecule, no SCF.
The loss is on **reaction** energies, because wavefunction references are far
more accurate for differences than for absolutes.

**Stage 3 — the model's own densities.** Stage 2 never asks the model to produce
a good density, so an energy error can quietly cancel a density error. Writing
`E(theta) = E[n_theta; theta]`:

```text
dE/dtheta = (dE/dtheta)|_n  +  ∫ (dE/dn)(dn/dtheta)
```

At self-consistency the Kohn–Sham solution makes E **stationary** against
exactly the density variations orbital rotations can generate, so the second
term vanishes. Converge the SCF, freeze the density, differentiate w.r.t. the
parameters. **One SCF plus one ordinary backward pass — not one per iteration.**
Exact only at convergence, so unconverged species are discarded.

### What the network actually predicts

Very little. In the AC form it emits one number per grid point — the
interpolation field `Φ ∈ (0,1)` — plus a few bounded corrections (hole shape,
hole width, on-top factor, anchor mixing weights). Every one passes through a
sigmoid or tanh and is multiplied by gates that vanish where the physics is
known. **Exact limits are imposed; only the interpolation between them is
learned.**

## Cost

Time in ms, 4 atoms, grid refined 4k → 64k; exponent is the log-log slope.

| configuration | 4k | 16k | 64k | exponent |
| --- | --- | --- | --- | --- |
| radial hole, local | 51 | 132 | 492 | 0.83 |
| radial hole, atom attention | 83 | 250 | 815 | 0.83 |
| interpolation, local | 49 | 158 | 687 | 0.95 |
| interpolation, λ-transformer | 78 | 253 | 819 | 0.87 |
| interpolation, density anchors\* | 116 | 400 | 1511 | 0.95 |

**Linear in the grid** — the same complexity class as any semilocal functional.
Exponents below 1 are fixed-cost amortisation, not sublinear work. That does
**not** mean the matrix algebra dominates: on a CPU, for H₂O/def2-SVP on a
level-3 grid and with a network much smaller than the production one, the
functional and its derivative take **99%** of the SCF time.

\* The density-anchored block has been replaced by the exact density attention
above, which is `O(N·N_c)` rather than `O(N·M)`: on a CPU one forward pass for
N₂ takes 7.6 s against 2.3 s. The atom-centred mode remains the fast option. The
functional derivative is autograd, accounting for **53–69%** of an SCF step; a
hand-coded potential would recover most of that and is not attempted here.

## Install and test

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Use `float64`. The model solves small linear systems pointwise and the radial
basis Gram matrix is conditioned at ~5e10, so a single-precision solve returns
noise rather than a hole. Scripts default to `float64` and expose `--dtype`.

The analytic buffers are derived from a float64 master basis and cast once, so
they no longer depend on the ambient default dtype; `.float()` and `.double()`
rebuild them rather than widening round-off.

## Minimal forward pass

```python
import torch
from attn_dft import ACHARadialHoleFunctional

torch.set_default_dtype(torch.float64)
n = 64
model = ACHARadialHoleFunctional(hidden_dim=128, num_layers=3, nonlocal_mode="attf")

out = model(
    rho_up=torch.rand(n) + 0.2,
    rho_down=torch.rand(n) + 0.2,
    grad_rho_up=torch.randn(n, 3) * 0.05,
    grad_rho_down=torch.randn(n, 3) * 0.05,
    tau_up=torch.rand(n) + 0.1,
    tau_down=torch.rand(n) + 0.1,
    grid_positions=torch.randn(n, 3),
    quadrature_weights=torch.rand(n) * 0.1 + 0.05,
    atom_positions=torch.zeros(1, 3),
)
out.total_xc_energy.backward()
```

Inspect the hole and its constraint residuals:

```python
result = model.transport(rho_up=..., rho_down=..., grad_rho_up=...,
                         grad_rho_down=..., tau_up=..., tau_down=...,
                         quadrature_weights=...)
result.hole_charge          # [N, 4] -> (-1, -1, 0, 0) exactly
result.same_spin_on_top     # [N, 2] -> -n_sigma exactly
result.cusp_residual        # [N]    -> 0 exactly
result.coefficients         # [N, 4, K] radial-basis coefficients
```

## Dataset format

Frozen-density molecular records and reaction targets:

```python
dataset = {
    "molecules": {
        "mol_id": {
            "base_energy": torch.tensor(...),        # non-XC total-energy terms, Eh
            "rho_up": torch.tensor([N]),
            "rho_down": torch.tensor([N]),
            "grad_rho_up": torch.tensor([N, 3]),
            "grad_rho_down": torch.tensor([N, 3]),
            "tau_up": torch.tensor([N]),
            "tau_down": torch.tensor([N]),
            "grid_positions": torch.tensor([N, 3]),  # Bohr
            "quadrature_weights": torch.tensor([N]), # Bohr^3
            "atom_positions": torch.tensor([A, 3]),  # Bohr
            "atomic_numbers": torch.tensor([A]).long(),
            "v_hartree": torch.tensor([N]),          # optional; Hartree potential
                                                     # on the grid, in Hartree.
                                                     # Read only by models built with
                                                     # use_hartree_endpoint=True.
        },
    },
    "reactions": [
        {"stoich": {"reactant_id": -1.0, "product_id": 1.0},
         "reference_energy": torch.tensor(...)},     # Eh
    ],
}
```

`base_energy` holds the one-electron, Hartree and nuclear terms evaluated on the
parent density, but not the parent XC energy, so that
`E_total = E_base + E_xc,theta`.

## Preparing MSR-ACC/TAE25 data

The public archives provide geometries and reference atomization energies but no
grid densities, so those are generated locally with PySCF.

```bash
PYTHONPATH=src python scripts/download_tae25.py --output-dir work/tae25

PYTHONPATH=src python scripts/prepare_tae25_reactions.py \
  --input work/tae25/msr-acc_tae25_train.zip \
  --index work/tae25/train_index.jsonl \
  --reactions work/tae25/train_reactions.json

python -m pip install pyscf

PYTHONPATH=src python scripts/build_pyscf_frozen_density_dataset.py \
  --index work/tae25/train_index.jsonl \
  --output work/tae25/acha_tae25_train.pt \
  --basis def2-qzvp --grid-level 5
```

The parent functional defaults to **B3LYP**, which is what Skala uses for its
pre-training densities; the reference *energies* remain the high-level labels,
so the parent supplies densities and orbitals only. Override with `--parent-xc`
if you have a reason to.

Repeat for the validation split with identical parent functional, basis and grid
settings. The parent functional supplies densities and orbitals only; the labels
are the high-level reference reaction energies.

## Training

**Stage 1 — analytic conditions.** Hydrogenic 1s densities on a 3-D spherical
quadrature. Conditions exact by construction are *verified*, not fitted —
optimizing an identity can only inject noise — so this stage now fits **only
fractional-spin constancy**; the uniform-gas and one-electron limits are checked
and reported. All cases are generated in process from analytic densities, so no
reference data is needed. Exact two-electron SCE energies from the co-motion
function are available on the same footing (`attn_dft.sce`).

The model is chosen **once, in Stage 1**. Every checkpoint records its full
configuration, and every later stage rebuilds the model from the checkpoint it
is given, with a strict weight load (`attn_dft.checkpoints`). Architecture flags
passed to a later stage alongside `--init-checkpoint` are ignored, and the
configuration actually used is printed.

```bash
PYTHONPATH=src python scripts/pretrain_exact_conditions.py \
  --output acha-xc-0.1.pt --epochs 400 --hidden-dim 128 --num-layers 3 \
  --architecture semilocal-ac --nonlocal-mode attf --lambda-nodes 8
```

`--architecture semilocal-ac` is the default and the production functional. It
does not read `v_hartree`; see the fractional-charge section. `--nonlocal-mode attf` is the atom-centred nonlocal
block, which is exactly translation and rotation invariant and fast.
`--nonlocal-mode density` is the density attention: equally exact, a functional
of the density alone, and several times slower on a CPU. `--lambda-nodes 8` enables the
coupling-constant transformer. `--deviation-scale` means different things for the two
architectures (the bound on the logit of `Phi` for `semilocal-ac`, default 4.0;
the fractional pair-factor change for `hole`, default 0.35), so leave it unset
unless you mean to change it.

**Stage 2 — frozen-density reaction energies.**

```bash
PYTHONPATH=src python scripts/train_acha.py \
  --dataset work/tae25/acha_tae25_train.pt \
  --validation-dataset work/tae25/acha_tae25_valid.pt \
  --output acha-xc-tae25.pt \
  --init-checkpoint acha-xc-0.1.pt \
  --epochs 1000 --batch-size 8 --patience 100 --loss weighted
```

The best-validation checkpoint is written alongside the final one with a `.best`
suffix; `--patience` enables early stopping.

**Stage 3 — the model's own self-consistent densities.** Each epoch re-solves
the Kohn–Sham equations for every species with the current model and takes one
step on the reaction-energy error at the converged densities. At convergence
`dE/dθ = ∂E/∂θ|ρ`, so no backpropagation through the SCF is needed. Molecules
are rebuilt from the Stage 2 records (nuclear charges, positions, charge,
multiplicity, basis).

```bash
PYTHONPATH=src python scripts/train_stage3_scf.py \
  --dataset work/tae25/acha_tae25_train.pt \
  --validation-dataset work/tae25/acha_tae25_valid.pt \
  --init-checkpoint acha-xc-tae25.pt.best \
  --output acha-xc-tae25-scf.pt --epochs 20 --grid-level 3 --conv-tol 1e-9
```

`--refresh-every k` reuses each set of densities for `k` steps. That is cheaper,
but the gradient is then evaluated at a density that is no longer
self-consistent, so `k = 1` (the default) is the only exact choice.

Evaluate (frozen density):

```bash
PYTHONPATH=src python scripts/evaluate_acha.py \
  --dataset work/tae25/acha_tae25_valid.pt \
  --checkpoint acha-xc-tae25.pt.best
```

Before this revision `evaluate_acha.py` always built the hole model and never
loaded the checkpoint's weights, so the numbers it printed were those of an
untrained functional. Any result obtained with the old script should be
discarded. The whole chain above is now run as a test,
`tests/test_pipeline_end_to_end.py`, on a real PySCF dataset.

## Self-consistent use

```python
from pyscf import gto
from attn_dft import make_acha_uks

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="sto-3g", spin=0)
mf = make_acha_uks(mol, model, grid_level=3, damping=0.2, diis=True)
energy = mf.kernel()
```

The adapter evaluates the full molecular grid at each SCF step; splitting it into
independent blocks would change the nonlocal functional derivative.

It keeps every nonzero quadrature weight, including the negative ones that
PySCF's default NWChem pruning produces at grid levels 2–3. Dropping them, as
earlier versions did, made H₂O integrate to 10.10 electrons and shifted E_xc by
up to 81 mEh. Each grid is checked against `Tr[DS]`. PySCF retains
the SCF loop, Coulomb build, damping, DIIS and convergence checks.

## Benchmark discipline

Report in this order: unit tests, frozen-density training loss, frozen-density
held-out MAE, post-SCF single-point MAE, self-consistent convergence rate and
MAE, then comparisons against standard functionals on the same splits. Never
compare a frozen-density correction to a fully self-consistent functional
without labelling it post-SCF.
