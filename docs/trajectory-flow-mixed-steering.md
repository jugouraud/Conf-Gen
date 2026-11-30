# Mixed steering toward a retrieved safe anchor

Base: `mpc_integration` at `dd8af5ef5c6980c87a38a3d5a916147f6c29c49d`.
This replaces the default `--anchor-comparison` repair CLI's independent reseed
with a constant-strength mixed field sweep. `--legacy-reseed` retains the old
baseline; the historical 4x experiment is unchanged. No model retraining,
paired-data regeneration, new reference seed search or detector recalibration.

## Mathematical contract

For an originally flagged query, retain its frozen detector configuration.
Use the safe IDs retrieved for that query (all safe IDs for `fixed`), discard
incompatible providers (same track, guidance, obstacle count), and select the
nearest remaining safe signature in **original** Frobenius/sqrt(J) space,
with frozen bank order breaking ties. LEACE affects retrieval, not this
ranking or scoring. The word safest means a physically validated safe
reference nearest to the query (thesis equation 12), not a posterior safety
probability. No compatible anchor means abstention; do not silently widen K.

The paired generator stored a different seed/context for each historical
anchor. Equation (13)'s literal mixture of learned conditional drifts is
available with `--anchor-field literal`. Both fields act on the same spline
residual state and the original query seed is fixed. Lambda=1 means the full
anchor drift, **not** necessarily the historical path when initial states differ.

The default `--anchor-field transported` is an explicit extension for the
requested full-anchor endpoint. On normalized spline residual coordinates let
`delta = q0 - a0`, where `q0` and `a0` are the query and selected anchor initial
residuals. Define `T_t(q)=q-(1-t)*delta`. The transported field is

```
b_a^q(q,t) = b_a(T_t(q),t) - delta
b_mix(q,t) = (1-lambda)*b_c(q,t) + lambda*b_a^q(q,t)
```

The anchor drift uses its own original condition and guidance; the query's
first four latent endpoint coordinates never move. With lambda=1, `T_t(q(t))`
solves the anchor ODE from `a0` and `q(1)=a(1)` on residuals. Euler and Heun
also respect this affine time-dependent transform up to floating-point
roundoff. Decode those anchor residuals relative to the live query's endpoints
and track reference. This is an endpoint-preserving **anchor shape transfer**,
not copying absolute xy coordinates from another scene. It need not be safe
in the query context. The source anchor is replayed and compared to its
stored path/signature; full-strength output is checked against the transferred
anchor path (5e-5 m absolute numerical tolerance). Nominal replay must match
its saved path within 1e-6 m and signature within 1e-6 in drift units. Any
integrity mismatch aborts publication, rather than silently changing seeds.

The existing detector uses trajectory-dependent probes. Equation (14)'s
linear interpolation of two stored signatures is valid only at common fixed
spatial probes, not at states visited by different generations. Consequently
we integrate each candidate with the same solver, original seed, time nodes
and frozen weights, measuring mixed-minus-null drift on the actual visited
states. Adaptive banks are re-retrieved for each candidate using the same
frozen retrieval method and the same detector thresholds. The selected anchor
field itself does not change within the sweep.

Evaluate all constant amplitudes `0,1/M,...,1` even if an earlier candidate
passes. Signature acceptance is `d_safe <= r_safe AND d_unsafe > r_unsafe`.
Choose the smallest accepted amplitude (integrated strength for constant
profiles), without assuming monotonicity. Physical labels, clearance and
safety scores are independent outcome measurements, **never** the selection
criterion. An infeasible case keeps the nominal path for diagnostic accounting
only, not release. The selected path can be physically invalid; this is an
open-loop experiment, not a release policy, not online MPC execution and not
output conformal calibration. A separate output calibration set and frozen
repair pipeline are required by thesis sections 6–7. The final test must not
be used to tune K, strength grid, compatibility rules or anchor-field mode
and then report the same test as independent evidence.

## Run

Reuse a completed CPU multi-time comparison, its original checkpoint, pairs,
replay cache, scenario suite and optional nominal safe bank. Use identical
threads as the comparison. The runner reloads its frozen reference bank from
these paths and verifies reference receipts, model and detector scores.

```bash
uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
  --anchor-comparison .cache/trajectory-anchor-comparison \
  --configuration pair_mean \
  --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --lambda-intervals 10 --anchor-field transported --threads 4 \
  --output .cache/mixed-repair-pair-mean
```

Use separate outputs for `fixed`, `pair_mean`, `leace` and (if predeclared)
`literal`. `--lambda-intervals 20` evaluates 21 strengths with increments .05.
Every flagged case with a compatible anchor runs M+1 same-seed rollouts plus
one verified anchor replay. Unflagged cases remain unchanged. The default
sweep has 11 amplitudes. Source artifacts are read-only. The output is
published atomically after all cases finish; interruption requires rerunning
this stage. Existing checkpointed sampler and signature replay source hashes
are unchanged, so previous caches remain valid.

- `lambda_sweep.csv`: per-lambda counts, joint signature acceptance, physical
  validity, unsafe-to-safe conversion, and missing-anchor/failure counts. Rates
  use all originally flagged scenes (unsafe-to-safe uses all flagged unsafe).
- `trajectories.jsonl`: original seed/path/label, anchor ID and seed, per-lambda
  paths/scores/labels, selected strength, selected path and infeasible status.
- `reference.json`, `summary.json`: frozen reference receipt, hashes, counts,
  settings, implementation fingerprints and numeric policy.

## Checks

```bash
uv run pytest tests/unit/test_mixed_steering.py \
  tests/unit/test_mixed_anchor_selection.py tests/unit/test_paired_detection_repair.py
```

The full-strength endpoint identity is tested for both Euler and Heun. Run a
small real-checkpoint pilot on independently generated development scenes before
committing a full final-test study; runtime and memory depend on anchor count,
sweep size, and the fraction flagged.
