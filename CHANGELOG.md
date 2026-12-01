# Changelog

## Unreleased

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
