# CoDRe research core

This package owns reusable mathematical primitives for the CoDRe draft,
*Safety Control of Diffusion Models through Dynamics-Based Detection and Repair*.
It is not a claim that every historical experiment implements the final paper.
The boundary is intentionally a small library, not a second experiment framework.

| Draft section | Canonical module | Responsibility |
| --- | --- | --- |
| 1 | `evaluate_signatures.py` | Conditional minus unconditional response at caller-supplied fixed probes |
| 2 | `select_anchors.py` | Fixed, paired mean and LEACE retrieval; original-space scores |
| 2 | `score_resident_anchors.py` | Existing bounded-memory online scoring implementation |
| 3 | `measure_signature_distances.py` | FP64 probe and pairwise geometry |
| 3 | `score_anchor_distances.py` | Distance reduction and joint boundary comparisons |
| 3 | `calibrate_thresholds.py` | Shared finite-sample order statistic |
| 4 | `build_steering_schedules.py` | Bounded schedules and exact integrated cost |
| 4 | `repair_signatures.py` | Signature mixing and finite schedule search |

## Dependency direction

Experiments compose application stages and the core; the core must never import
an experiment, image/SD3 inference, trajectory model, MPC, data schema, or runtime
worker. NumPy is used for signature/reference math; the existing Torch distance
kernels are isolated in `measure_signature_distances.py`. Existing `backend/src`
packages outside `codre` are application/support code, not paper entry points:

- `data`, `inference`, `detection`, `repair`, `fields`: image input, model,
  storage, extraction, rendering and historical scoring/repair workflows;
  `fields` also retains streamed storage/compute infrastructure.
- `control`, `mpc`, `expert`, `trajectory_flow`: planning models, physical
  geometry, datasets, controller, samplers and steering experiments.
- `backend/runtime`, `frontend`: execution/deployment and visualization.
- `backend/experiments`: experiment-specific configs, cohort sizes, labels,
  metrics, orchestration, reports and preserved historical outputs.

## Integrate a different model

1. Freeze the model. Supply an independent reference-only fixed probe bank
   `(states, times)` and two callables `conditional(x,t)`, `unconditional(x,t)`.
   Use `evaluate_probe_response`; the model owns its encoding and tensor
   conversion. The NumPy API returns `(J, *latent_shape)` in FP64. Flatten only
   latent axes to `(J,D)` for `build_anchor_bank` and `score_anchor_banks`.
2. For each matching reference pair provide original safe/unsafe signatures and
   stable unique IDs. `build_anchor_bank(..., k=1, method="euclidean", rcond=...)`
   gives the paper's nearest-neighbor configuration (without extra safe rows).
   The existing K-neighbor, extra-safe and mean variants remain available for
   historical runs. Keep LEACE tolerance, pair order and selection policy fixed.
3. On a separate calibration cohort score each selection configuration and fit
   its two class thresholds with `upper_score_quantile`. The caller owns label
   validity, split independence, frozen model/probe identity, and artifact
   provenance. `calculate_conformal_cutoff` retains the older strict nonempty
   finite-input policy. Use `joint_flags` to reject if either comparison is true.
4. For repair, retain the original reference selection. Pass an anchor
   signature and a score closure over those fixed banks to
   `choose_accepted_schedule`; it returns `(schedule, decision)` or `None`.
   With a trusted split context, recompute the target signature under the query
   context, while keeping the detection banks frozen. The sampler must evaluate
   the corresponding *actual* anchor drift, not a stored trajectory, at its
   current states; only drift is mixed. Model adapters own the solver, decoder,
   noise process, seed and context preservation. Preserve initial noise and
   Brownian increments when comparing paired outputs.
5. Evaluate task-specific violation and fidelity scores separately. Signature
   acceptance does not guarantee output safety or repaired-signature conformal
   coverage. This patch does not change historical unsafe caps, anchor
   selection or sample-time policies into the uncapped paper algorithm.

## Reproducibility and migration

No experiment data/config/checkpoint is deleted. Existing executable `pipeline`
modules and old import paths are retained; moved stage files have verb + target
names, and aliases contain no duplicated implementation. Old code fingerprints
will differ: use the original commit for frozen historical artifacts or prepare
fresh experiment outputs at the new revision. Do not bypass provenance checks.
New runs fingerprint the relocated executable sources where explicitly listed.

This is an incremental extraction. Task-specific preparation, image-specific
rendering, experimental trajectory steering variants and remaining ambiguous
legacy stage filenames are deliberately not rewritten in the same patch.
Further removal requires full-repository characterization tests and a migration
of persisted manifests; preserve the optimized resident/scalar numerical paths
until a representative equivalence/latency check supports merging them.

## Verify

From the repository root, `uv sync --locked`, then:

```sh
uv run pytest tests/unit/test_codre_core.py tests/unit/test_calibration.py tests/unit/test_trajectory_adaptive_anchors.py tests/unit/test_distances.py tests/unit/test_repair_constraints.py tests/unit/test_conformal_control.py tests/unit/test_online_anchor_kernels.py
uv run python -m backend.testing
uv run ruff check backend/src backend/runtime backend/experiments tests
```

Scope: structural refactor only. No new runtime dependencies, no performance
claims, no change to class-wise coverage assumptions. Applicable policy:
CORE.WORK1–8, CORE.CODE1–7, CORE.ARCH3–8, CORE.PIPE1–5, BE.ARCH3/8/13,
BE.TEST1/3/5/18/19. Stage H1s remain in application orchestrators; this package
provides mathematical library functions rather than new pipeline stages.
