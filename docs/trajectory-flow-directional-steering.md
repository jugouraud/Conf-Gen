# LEACE paired directional steering (open-loop diagnostic)

Freeze the existing CPU multi-time detector comparison, checkpoint, reference
pairs, replay cache, K, thresholds and solver. The repair mode is independent
of the detector configuration: use the same `--configuration` as the baseline.
No detection source, stored signature or threshold is modified.

For each flagged query, transform the raw signature and the matched development
pair midpoints with the already fitted LEACE eraser. Retrieve K nearest paired
midpoints by FP64 Euclidean distance (stable pair-order ties). Safe-only nominal
anchors may still contribute to detection but cannot supply a repair direction.
With beta > 0 in projected Euclidean units, normalize exp(-(d_i-min(d))/beta)
and average the original, unprojected safe-minus-unsafe signature differences.
The `directional_leace_nearest` mode retrieves only the closest paired
midpoint under exactly the same projection and distance. Its correction is
that pair's raw safe-minus-unsafe difference, with weight 1. It does not use
beta or change detector K. Both modes use the same stable tie break and
exclude unpaired safe-only anchors. No geometry/guidance matching or foreign
anchor replay enters retrieval.

Use the original query seed, context, guidance and actual integration grid.
Interpolate the correction at the stored solver-node times (not evenly spaced
fractional row indices). Apply b(x,t)+lambda*u(t) on standardized residuals;
immutable endpoint metadata must have zero correction. Lambda=1 applies the
whole correction, not anchor reconstruction. Observe the repaired signature
on the actual accepted states and score it with the original detector; choose
only the smallest joint-signature-accepted strength, never physical labels.
Physical outcomes and failed rollouts are counted separately, including all
flagged cases in denominators. Pair IDs, distances and weights are saved. The summary records repair K
(1 for nearest, detector K for weighted) and beta (null for nearest).

```bash
uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
  --anchor-comparison .cache/trajectory-anchor-comparison \
  --configuration leace --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --lambda-intervals 10 --anchor-field directional_leace --directional-beta 1.0 \
  --threads 4 --output .cache/directional-leace-repair
```

For the single-pair baseline, change only the repair mode and output:

```bash
uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
  --anchor-comparison .cache/trajectory-anchor-comparison \
  --configuration leace --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --lambda-intervals 10 --anchor-field directional_leace_nearest \
  --threads 4 --output .cache/directional-leace-nearest-repair
```

Use the exact original thread count and detector configuration for comparisons
with literal/transported steering, writing separate output directories. Beta=1
is an unvalidated starting convention, not an optimized temperature. The
existing runner evaluates the comparison's final_test cohort; if its outcomes
have already informed method design, treat it as exploratory only. Freeze the
mode, beta, K and grid before a fresh held-out study. No output conformal
coverage, context disentanglement, physical improvement or speedup is claimed.
Pairs use different seeds, so differences are not pure causal safety effects.
The existing nominal detector thresholds are not a repaired-output certificate.

```bash
uv run pytest tests/unit/test_directional_steering.py \
  tests/unit/test_mixed_steering.py tests/unit/test_mixed_anchor_selection.py \
  tests/unit/test_trajectory_adaptive_anchors.py tests/unit/test_paired_detection_repair.py \
  tests/integration/test_trajectory_anchor_comparison.py
```

## Common-state guidance contrasts

The original development pairs use the same scene and guidance with distinct
seeds. At a common state their drift difference would be identically zero.
For each original pair, qualify a new counterfactual on its saved safe seed:
validate the saved guided path with the nominal validator, resample with
nominal guidance using that same seed/context/solver, and keep only guided-safe
and nominal-unsafe outcomes under the SAME nominal validator. Nominal must
have no passing-side requirement. No test outcome participates. The frozen
original pair midpoint remains the retrieval key, not a new contrast midpoint.
The original failed member ID identifies the retrieval pair, not the new
counterfactual. Per-query reference seeds and contrast guidance are recorded.

Retrieve the nearest eligible original pair or up to detector K eligible pairs
using the same LEACE Euclidean ranking and weights. Abort if none qualify;
record the eligible count. At every solver evaluation, including Heun predictor
states, add lambda times the weighted difference between guided and nominal
conditional drifts evaluated on the exact same current query latent and time,
with each pair's fixed reference scene context used for both evaluations.
The null response cancels; no stored drift interpolation or anchor replay is
used during the query sweep. Query context, guidance, seed, endpoint metadata,
detector and selection rule are unchanged. A positive contrast need not
transfer across contexts; qualification is not a safety guarantee. The
qualification pass costs up to one additional nominal rollout per development
pair, and the repair drift uses a batch of 2K reference evaluations per solver
call. No speedup is claimed. Both runs independently qualify the same bank.

```bash
for MODE in common_state_leace_nearest common_state_leace; do
  uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
    --anchor-comparison .cache/trajectory-anchor-euclidean \
    --configuration pair_mean --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
    --lambda-intervals 10 --anchor-field "$MODE" --directional-beta 1.0 \
    --threads 4 --output ".cache/repair-$MODE" || break
done
```

Run `uv run pytest tests/unit/test_common_state_steering.py tests/unit/test_directional_steering.py`
plus the original mixed-steering and anchor-comparison tests listed above.
The reused final-test cohort is exploratory; use fresh held-out scenes for
confirmation. The changed eligible subset is an additional experimental factor.

## Query-context diagnostic ablation

Use `query_context_leace_nearest` or `query_context_leace` to evaluate both
terms of every retrieved guidance contrast in the current query context:
`v(x,t,c_query,a_safe) - v(x,t,c_query,nominal)`. Keep the original query
conditional drift, seed, endpoints, strength grid, detector and minimum
signature-accepted selection. Reuse the same development qualification,
original LEACE midpoints, eligible mask, retrieved IDs and weights as the
corresponding common-state mode; only the evaluation context changes.
No query label or safety score selects guidance or strength. If a retrieved
guidance is incompatible with the query (e.g. missing selected obstacle),
the existing sweep records the failed positive-strength candidate; no
reranking or silent substitution changes the comparison. The summary records
`common_state_evaluation_context` as `query` or `reference`.

```bash
for MODE in query_context_leace_nearest query_context_leace; do
  uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
    --anchor-comparison .cache/trajectory-anchor-euclidean \
    --configuration pair_mean --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
    --lambda-intervals 10 --anchor-field "$MODE" --directional-beta 1.0 \
    --threads 4 --output ".cache/repair-$MODE" || break
done
```

Run `uv run pytest tests/unit/test_common_state_steering.py` for both
reference and query-context sampler regressions, plus the existing tests above.
Compare nearest against common-state nearest first. At full strength with
nominal original guidance and one retrieved guide, the query drift equals
the guided drift (up to numerical roundoff). This is a model-specific
conditional-guidance baseline, not a domain-agnostic safety certificate.
Qualification still runs once per experiment; no new bank or detector fit.

## Relative geometry retrieval ablation (G0-G3)

Use `--anchor-field directional_leace_nearest` and the new
`--geometry-retrieval` option. All four geometry modes use the same original
paired development bank, nearest raw safe-minus-unsafe correction, query seed,
strength grid, detector and minimum signature-accepted selection. G3 alone
rotates the correction. No checkpoint or detector artifact is rebuilt.
`off` (default) preserves the previous unrestricted nearest implementation.

| Configuration | `--geometry-retrieval` | Ranking / correction |
|---|---|---|
| G0 | `leace` | LEACE distance, raw correction |
| G1 | `geometry` | Relative geometry distance, raw correction |
| G2 | `hybrid` | Equal normalized LEACE/geometry distance, raw correction |
| G3 | `aligned` | Same ranking as G2, rotated correction |

All G0-G3 restrict the candidates to the query obstacle count, including zero,
and exclude endpoint chords of length <= 1e-9 m (no defined frame). An empty
stratum or degenerate query is recorded as missing compatible anchor; it remains
in the original denominator. G0 is thus the matched-compatibility LEACE control,
not necessarily identical to the previous unrestricted `off` run.

Geometry consists of endpoint chord length L (metres), and for every obstacle
its relative longitudinal/lateral coordinates at physical nodes 0, H//2, H and
radius, all divided by L. The local axes are chord direction and its +90-degree
normal. Obstacle tuples are lexicographically sorted; there are no dummy
obstacles. The feature order is `[L, qpar_0, qperp_0, qpar_mid, qperp_mid,
qpar_H, qperp_H, radius/L, ...]`. Feature means and population standard deviations
are fitted per obstacle-count stratum on the original development pairs only.
Coordinates with standard deviation <= 1e-12 use scale one. Each of the two
Euclidean distances is divided by its development RMS pairwise distance
`sqrt(2 * sum(population_variances))` for hybrid ranking; zero scale uses one.
Geometry-only ranking uses the scaled geometry distance; LEACE-only ranking
uses raw LEACE distance. Hybrid weight is fixed at 0.5. Ties use original pair
order. Per-query component distances, chosen pair and ranking distance are
recorded; per-stratum fit statistics are written in the summary.

For G3 only, let R_i and R_q contain the reference and query local axes as
columns. Undo the model's per-knot XY normalization of the drift correction,
rotate physical row vectors by `R_i @ R_q.T`, then divide by the same scale.
Means cancel in derivatives and the first four endpoint velocities stay zero.
This is a rotation of the residual correction, not a rotation of the latent
state, track, baseline, or obstacle geometry. No chord-length rescaling or
reflection is applied. The fixed-track residual representation supports this
linear transformation, but the track itself is not rotation invariant.

```bash
for MODE in leace geometry hybrid aligned; do
  uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
    --anchor-comparison .cache/trajectory-anchor-euclidean \
    --configuration pair_mean --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
    --lambda-intervals 10 --anchor-field directional_leace_nearest \
    --geometry-retrieval "$MODE" --threads 4 --output ".cache/repair-geometry-$MODE" || break
done
```

Run `uv run pytest tests/unit/test_geometry_selection.py tests/unit/test_directional_steering.py`.
Compare G0-G2 to isolate ranking; G2-G3 to isolate rotation. Compare `off`
with G0 to quantify the shared compatibility filter. The test cohort has
already been inspected; these results are exploratory, not new conformal
coverage or a safety certificate. Track boundaries, relative initial velocity,
full obstacle trajectories beyond the three nodes and multi-obstacle assignment
beyond canonical ordering are not represented in this ablation.
