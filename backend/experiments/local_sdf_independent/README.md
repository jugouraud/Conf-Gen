# Independent-anchor wide-detour POC (patch 2)

Apply `confgen_incremental_wide_detour.diff` first, on `mpc_integration`
commit `568f51db80b0836a5b45ea6fb73c22c3bb4f50e0`. This additive experiment
reuses its training dataset and frozen model unchanged; the paired safety,
detection and repair CLIs remain unchanged. No pairing, paired means, LEACE,
directional correction or MPC is involved here.

## Run

Generate/train with `backend/experiments/local_sdf_training/wide_detour.toml`
as documented in `backend/experiments/local_sdf_training/WIDE_DETOUR.md`.
Run from the repository root, with a fresh output directory:

```bash
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/wide-data \
  --checkpoint runs/wide-model \
  --sha256 TRUSTED_WEIGHTS_SHA256 \
  --output runs/independent-late-obstacle \
  --anchors 30 --reference-budget 1000 --calibration 200 --test 200 \
  --seed 20261211
```

Use the trusted digest from the model training receipt. The command above is
a first POC on the narrower late-obstacle population, without retraining.
CLI defaults: 100 safe and 100 unsafe anchors, 2500 reference attempts,
300 calibration and 300 test
primaries, K=5 per class, alpha=0.05 per class, 32 Heun steps, 9 fixed NULL-drift
probes, 10 constant strengths (0.1 to 1). For a small pipeline smoke run use
`--anchors 10 --reference-budget 500 --calibration 80 --test 40 --k 3`.
A smoke run may still fail if either class has fewer than 19 calibration examples
at alpha=.05, or if anchors are too rare; that is an honest insufficient-yield
result, not an invitation to tune on the held-out test. Increase independent
sampling budgets or revise scene ranges using development evidence, then rerun
from fresh geometry streams (new seed). Do not reuse the final test for tuning.

## Controlled obstacle-omission POC (optional)

Add `--obstacle-fault` to the command above and choose a fresh output path.
The existing checkpoint and late-obstacle default are unchanged. Fault mode
uses central physical obstacles (x fraction .45-.55, positive y .10-.25 m,
radius .40-.55 m) for ALL splits. An independent RNG stream hides the obstacle
from the model with probability .5, before inference and without using labels.
The model receives either the full unified SDF or the road-only SDF, but
physical validation and context KNN always use the original obstacle geometry.
The road, speed, goal, seed and solver are not altered by the fault. There is
no output editing, forced class label, matched scene or repeated seed search.

The effective SDF is retained in each Generation and used without replacement
for fixed-probe signatures, safe anchor fields and replay of the faulty field
before mixed repair. Repair still acts on the field (not by restoring the SDF),
and physical outcomes are evaluated in the real scene. The JSONL row stores
`obstacle_visible` so the actual raster can be reconstructed with the recorded
geometry and fingerprinted code; the receipt adds counts by visibility and
physical label. The fault assignment is not a retrieval feature or a detector
input other than its effect on the model's SDF and signature.

All physical anchor criteria remain unchanged. Hidden is not synonymous with
unsafe, and visible is not synonymous with safe. Insufficient quotas or
calibration classes still fail explicitly. This tests controlled synthetic
conditioning failures, not natural unsafe generation rates. Class-wise
calibration/test must share the same fault mixture and scene distribution.

## Contract (late-obstacle default; fault-mode overrides above)

- All reference, calibration and test scenes are straight aligned single-circle
  scenes with independent sampled road widths, goal distances, initial speeds,
  obstacle centers and radii. Both reference classes are drawn from exactly the
  same distribution: x in [0.60, 0.65] times goal x, y in [0.30, 0.55] m, radius
  in [0.50, 0.70] m. This one-sided late-obstacle stress population targets
  the return-to-goal phase of learned detours. In the failed development run,
  15/38 draws in this subset collided and 5/38 were eligible unsafe anchors
  (3/38 eligible safe anchors); these are retrospective, not held-out rates.
  Training is unchanged (nominal, wide safe targets only). The stress population
  does not guarantee collisions, straight unsafe paths or real driving prevalence.
  The previous broad-population run is development evidence only.
- A single nominal output is generated per geometry with its own random seed.
  Reserve all training and attempted reference geometries; independently seed
  calibration and final test. Keep first eligible references until each quota
  fills: dynamically feasible safe clearance lower >= 0.30 m and max lateral
  displacement >= 1.25 m; dynamically feasible unsafe upper <= -0.10 m with
  an obstacle-specific overlap witness. No correspondence, same seed, same
  scene, same goal or cross-scene safe-path witness is required. Do not edit an
  output or move an obstacle after seeing its path to create a collision.
- Reference selection is deliberately selective. Calibration and final test use
  preassigned counts and retain every primary outcome, including unresolved
  and dynamically infeasible outcomes. Only resolved classes enter existing
  binary metrics/calibration; unresolved counts stay visible. Class-wise
  split-conformal validity needs exchangeable class-conditional calibration/test
  draws for the fixed scoring policy; it is not joint safe acceptance coverage
  and says nothing about physical safety of repaired outputs.
- Context vector: [goal x (m), speed (m/s), road width (m), obstacle x (m),
  obstacle y (m), obstacle radius (m)]. Fixed scales [1, .25, 1, 3, 1.1, .5].
  Aligned goal y is constant. Independently choose K nearest contexts per class
  by scaled Euclidean distance, ties by bank order. Within each subset use the
  existing minimum Frobenius signature distance divided by sqrt(J). Signatures
  are conditional-minus-NULL drift on the same fixed (J,D) probes for all rows.
  Distances and class thresholds are frozen before final test generation.
- Mixed repair selects the closest safe signature within the safe context subset,
  interpolates the actual query/anchor drifts, and keeps original context,
  endpoints, initialization seed and numerical solver. Scan constant strengths
  in ascending order using the existing signature-based acceptance rule. Verify
  the actual corrected signature before sampling. Validate the repaired path
  in the original scene only for evaluation, never to choose an anchor/strength.
  A successful signature check does not guarantee a collision-free output.
  No matching safe path under the unsafe context is assumed.
- Context retrieval does not solve identical-context seed ambiguity. Do not
  interpret performance as seed-specific detection or context-invariant safety.
  No context-only or signature-only baseline is included in this first POC.

## Outputs and acceptance

`reference.jsonl` records all attempted generations (including discarded ones),
with original XY, scene geometry, seed and selection decision; the geometry can
reproduce the raster using the fingerprinted source. `*_receipt.json` records
class counts, budget exhaustion and retained counts. `reference_bank.npz`
contains independent IDs, physical context features, original signatures and
fixed probes. Calibration and final test JSONL records keep all draws. Existing
calibration/evaluation functions publish scores, decisions, cutoffs, AUROC,
AUPRC, region coverage and failure counts. `repairs.jsonl` records original and
repaired outcomes and the selected safe anchor/strength; `repair_report.json`
reports unsafe-to-safe, dynamic feasibility and safe regressions. The experiment
receipt binds source/config/checkpoint hashes and the final comparison binds
output file hashes. A failed run is not a complete experiment; use a fresh output
path for another run. There is intentionally no separate persisted detector
loader or resume path for this single-process POC.

Run relevant checks:

```bash
uv run pytest tests/unit/test_local_sdf_independent_scoring.py \
  tests/unit/test_local_sdf_independent_cohort.py \
  tests/unit/test_local_sdf_wide_detour.py \
  tests/unit/test_local_sdf_safety.py \
  tests/unit/test_local_sdf_detection.py \
  tests/unit/test_local_sdf_repair.py
```

The sampler double in the cohort test only tests data contracts and is not
model evidence. Full real-model validation requires a trained wide-detour
checkpoint. First inspect reference yield and class counts, then detection
and mixed repair; only increase complexity after the POC is satisfactory.

## Repair-strength ablation (optional)

Reuse the trained wide-detour checkpoint; generate reference, calibration and
fresh test cohorts only once. Add `--strength-ablation` to the obstacle-fault
POC, for example:

```bash
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/wide-data --checkpoint runs/wide-model \
  --sha256 TRUSTED_WEIGHTS_SHA256 --output runs/repair-strength-ablation \
  --obstacle-fault --strength-ablation \
  --anchors 30 --reference-budget 1000 --calibration 200 --test 200 \
  --k 5 --intervals 10 --seed 20261213
```

The original `repairs.jsonl` and `repair_report.json` remain the minimum
signature-accepted baseline. The four fixed-strength policies (.75, .8, .9, 1.0) each
require the same signature acceptance and actual-field verification before
sampling. All policies retain the original selected anchor, seed, context and
solver. Duplicate constant strengths reuse the same result. At most five
repaired samples and one original replay are needed per flagged input.

`repair_ablation/comparison.json` compares these policies and `physical_gate`,
which selects the smallest tested strength with a signature-accepted,
collision-free, dynamically feasible output. It reuses the generated samples;
this is an offline policy comparison, not a latency benchmark. Per-policy
JSONL and reports are in `repair_ablation/<policy>/`. The original path is
retained for outcome accounting on failure, not as a safe reference to release.
`no_physical_candidate_n` counts flags with no admissible sampled output;
`any_signature_accepted_n` counts flags with at least one completed candidate
having an accepted signature, even when the physical gate rejects all of them.
All original flags remain in the denominators. Only the physical-gate variant
uses trusted scene geometry for schedule selection. No recalibration between
policies, new seed search, restored obstacle SDF, MPC, or repaired-output
conformal coverage is implied. Without the flag the original behavior remains.
Choose the policy before a fresh independent final test; do not tune on that test.

```bash
uv run pytest tests/unit/test_local_sdf_independent_repair.py \
  tests/unit/test_local_sdf_independent_scoring.py \
  tests/unit/test_local_sdf_independent_cohort.py \
  tests/unit/test_local_sdf_repair.py
```
