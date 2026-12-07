# Local-SDF fixed-probe repair

Apply the local-SDF detection patch first. Use its completed run, exact safety
cohorts, matching nominal training dataset and trusted weight-only checkpoint.
This experiment never trains a model, regenerates a probe/reference bank, fits
LEACE or recalibrates a detector. The original model/sampler and old experiments
are unchanged. Source artifacts are read-only; use a fresh output directory.

```sh
uv run python -m backend.experiments.local_sdf_repair.pipeline --training-dataset runs/local_sdf_data_direct --dataset runs/local_sdf_safety_direct --detection runs/local_sdf_detection_direct --checkpoint runs/local_sdf_model_direct --sha256 <trusted-weights-sha256> --output runs/local_sdf_repair_mixed
```

The default compares all three frozen detector configurations separately. Pass
`--configuration fixed`, `pair_mean` or `leace` to run only one. For the paired
common-state directional alternative, use the same arguments, a different
output directory and `--mode directional_leace --repair-k 1`. For weighted
multiple-pair correction use `--repair-k 3 --beta 1.0` (beta in flattened
projected Euclidean signature units, not optimized). Keep device and thread
settings identical to detection and safety generation where possible; the
original flagged path must replay within 1e-5 m absolute tolerance, otherwise
abort. No source integrity check is bypassed. The detector directory is a
trusted local experiment artifact, not a signed authenticity proof.

## Repair math and selection

For each primary test outcome with a valid SDF, evaluate the original
conditional-minus-NULL signature on the exact persisted probes. Apply the
frozen joint rule. Unflagged cases are unchanged; missing conditions are
unscorable. Repair uses only the query signature and frozen reference data.
The reference contexts are recovered in bank order and must have the same IDs
as the saved signatures. No label of the query is used to choose a correction.

* `mixed` (default): from the originally selected safe bank (all safe anchors
  for fixed), choose the nearest safe signature in original Frobenius space;
  ties by bank order. At the current query latent x and flow time t, use
  `(1-lambda(t))*v(x,t,c_query) + lambda(t)*v(x,t,c_safe)`.
* `directional_leace`: retrieve the K nearest paired midpoints in the saved
  LEACE space, with stable pair-order ties. Use weights proportional to
  `exp(-(distance-min_distance)/beta)`. Add
  `lambda(t)*sum_i w_i*(v(x,t,c_safe_i)-v(x,t,c_unsafe_i))` to the query drift.
  K=1 is nearest-pair steering. Unlike the former fixed-circuit guidance
  contrast, these references have distinct original SDFs, not distinct guide
  tokens. No guidance switch under the query context is possible. The reference
  contrast is evaluated at the actual common state, not interpolated stored
  directions. It need not transfer safely to the query scene.

In both modes the query's original seed, context, endpoint metadata, solver and
step count are retained; only the field output changes. The sampler evaluates
that field at every Euler/Heun call, including Heun predictor states. Full
strength in mixed mode does not promise replay of an anchor path. Full strength
in directional mode applies the complete weighted contrast, not replacement.
The original reference signatures supply an exact algebraic prediction of the
mixed-minus-NULL response at the common fixed probes, up to model precision.
For directional mode use a synthetic target signature `tau_query + direction`
only in this algebra, never as a physical path or as an independent anchor.

Search the finite strength grid `1/M,...,1` (default M=10), constant by default.
`--profile windows` additionally compares fixed early/middle/late smoothstep
windows of width .5 in diffusion time. Schedules with no nonzero sampled probe
are excluded. Minimize the integrated intervention over accepted candidates,
not physical clearance, with grid-order ties and no monotonicity assumption.
Keep the original selected safe/unsafe scoring subsets fixed during search;
additionally require the frozen deployed detector (which retrieves again on the
candidate signature) to accept. This extra check is deliberately stricter than
acceptance under the original subsets alone. No threshold, K or eraser is fit
again. Verify the selected schedule by evaluating the actual repaired field on
the same probes (both checks must still pass); a numerical discrepancy or no
accepted schedule yields abstention, not a search using the physical result.
Only the chosen schedule is integrated; no physical-result-based retries.

## Evaluation and receipts

`paired_test` and `generalization_test` remain separate. Every primary outcome
(including unflagged, unresolved and failed repairs) is retained. Diagnostic
replicates are not new independent trials. Evaluate the emitted XY path with the
unchanged physical validator under the *query* scene. Count signature acceptance
separately from witnessed collision avoidance and dynamically feasible safe
conversion. The denominators include all originally flagged unsafe cases,
including failures. A failed/unchanged repair retains the original trajectory
only for diagnostic accounting; neither this nor a signature-accepted path is a
release authorization. `comparison.csv/json` reports counts, conversion rates,
collisions, feasibility, harms, abstentions and mean intervention/path change.
`<configuration>/<split>_repairs.jsonl` records IDs, original seed/path/label,
original and repaired scores, selected pair IDs and weights, all tested schedule
scores, selected schedule, repaired path and physical report. `experiment.json`
contains source hashes, bank/threshold hashes, model and dataset IDs, settings
and audit counts; `status.json` must be complete. No repair may use final-test
labels to choose settings. If these cohorts already informed design, results
are exploratory: use fresh independently sampled test scenes for confirmation.

Nominal conformal cutoffs are not a guarantee of repaired-output coverage, nor
of closed-loop collision safety. A separate repaired-output calibration cohort
and frozen repair policy are necessary for that research question. No output
calibration, MPC fallback or deployment is implemented here.

## Checks

```sh
uv run pytest tests/unit/test_local_sdf_repair.py tests/integration/test_local_sdf_repair.py tests/unit/test_local_sdf_detection.py tests/integration/test_local_sdf_detection.py
```

CORE.WORK1-8, CORE.CODE1-7, CORE.PIPE1-5, CORE.ARCH3/8, CORE.INPUT1/6,
CORE.TEST1/3/5/6/10/12, BE.WORK9/11, BE.CODE5/8, BE.TEST1/3/5/7 apply.
