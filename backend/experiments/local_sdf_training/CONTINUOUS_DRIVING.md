# Continuous-driving experiment (straight, aligned baseline)

Base: `mpc_integration` 5b77cbcfc0f933884260648b02342496706daf63.

## Scope and contracts

The existing wide-detour expert generator already samples positive speed
0.85–1.10 m/s, validates continuous forward speed >0.10 m/s, and does not
impose a terminal stop. Keep identical scene geometry, horizon 32, dt .25 s,
vehicle limits, expert sampling and training groups for the first ablation.
No nonzero initial steering, curved roads, emergency stopping or online MPC
is added here: those require a later context/state schema revision. The clear
bank generator now samples real road-only scenes. There are no phantom circles.

The opt-in model uses the same four immutable header slots, now
[speed_mps, reserved_zero, goal_x_m, goal_y_m], with 24 learned normalized
residual coordinates. A speed-conditioned particular solution and two smooth
null-space spline bases enforce start/end XY, initial (v,0) and initial
lateral acceleration zero in the validator's actual not-a-knot cubic.
No final derivative is fixed. Beta=10 shapes the residual basis; this is not
the same as applying a separate projection to an arbitrary generated path.
The encoder fits least squares in the new basis. The model is FM-only; legacy
geometry and dynamic losses are not compatible with the axis-specific basis.
The independent physical validator still checks all inequalities on raw
outputs. Never treat boundary satisfaction as dynamic feasibility.
Old model runtime source files are untouched. New checkpoints must be trained
from scratch; never reuse old residual normalization, probes, banks or cutoffs.

## Reproducible stages

From repository root, use fresh directories. The first command can be skipped
when comparing models on the exact same already generated, frozen dataset.

```sh
uv run python -m backend.experiments.local_sdf_training.generate_dataset \
  --config backend/experiments/local_sdf_training/wide_detour.toml \
  --output runs/continuous-data
uv run python -m backend.experiments.local_sdf_training.train_model \
  --dataset runs/continuous-data \
  --config backend/experiments/local_sdf_training/continuous_training.toml \
  --output runs/continuous-model
```

Set SHA to the trusted weights_sha256 in the completed training metadata.
The existing independent orchestrator generates references, defines frozen
banks and NULL probes, samples calibration, freezes cutoffs, then generates
and evaluates independent test primaries. Keep both runs separate.

```sh
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data --checkpoint runs/continuous-model \
  --sha256 "$SHA" --output runs/continuous-obstacle --regime obstacle \
  --obstacle-fault --anchors 30 --reference-budget 2000 \
  --calibration 300 --test 200 --k 5 --alpha .05 --unsafe-alpha .05 \
  --intervals 10 --strength-ablation --seed 20261213
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data --checkpoint runs/continuous-model \
  --sha256 "$SHA" --output runs/continuous-clear --regime clear \
  --anchors 30 --reference-budget 1000 --calibration 300 --test 200 \
  --k 5 --alpha .01 --intervals 10 --strength-ablation --seed 20261214
```

Use the same obstacle configuration and seed for the legacy model baseline
on the same dataset, in a fresh output directory, and use its own trusted
SHA. The obstacle fault mixture is controlled synthetic conditioning omission;
physical context retrieval and validation still see the real obstacle.
Clear context KNN uses goal x, speed, road width, goal y and road-centre y. The clear safe bank includes
feasible original model draws with sufficient clearance, with no minimum
detour; unsafe clear test outcomes are still retained. Clear calibration is
safe-only, with its own alpha and threshold (at .01 at least 99 resolved safe
calibration draws for a finite rank). No unsafe cutoff or coverage exists in
that regime. Fixed probes cannot distinguish seed-only failures at identical
conditioning. This is not repaired-output conformal coverage.

## Flexible lateral endpoints (opt-in)

Use `flexible_endpoints.toml` instead of `wide_detour.toml` in the dataset
command and choose fresh output directories for every stage. The preset
samples independent start and goal offsets uniformly in [-0.5, 0.5] m
relative to the straight road centre. In ego coordinates the start is always
(0, 0), the road centre is shifted, and goal y can reach +/-1 m. Initial
heading/steering and all physical validation requirements stay unchanged.
The direct clear reference uses the existing quintic lateral transition;
obstacle references retain the existing wide-detour amplitude policy.
The geometry family remains road-based so mirrored siblings cannot cross splits.

Train a fresh continuous checkpoint on the new dataset. Regenerate probes,
reference banks, calibration cutoffs and test cohorts, not just the trajectories.
Independent context KNN now includes goal y and road-centre y (each scaled by
1 m); clear and obstacle feature vectors have 5 and 8 entries respectively.
Obstacle sampling uses the same offset law relative to road centre; the safe
anchor detour is measured relative to the quintic lateral endpoint transition.
Aligned presets retain zero endpoint offsets. Do not compare thresholds from
different feature schemas or reuse old checkpoints after source changes.

## Steering comparison

The existing strength ablation selects the minimum signature-accepted
constant amplitude in {.1,...,1.0} and separately tests .9, with the same
anchor, seed, solver, nominal context, actual-field signature verification and
physical validator. Do not use --final-strength: it invokes legacy projection.
All results here are raw decoded references, no boundary postprocessing.
`repair_ablation/minimum_vs_fixed_090.json` compares the two predeclared
policies on all test primaries, including false negatives, abstentions,
mean integrated strength, dynamic failures and validated-reference counts.
The original `repair_ablation/comparison.json` includes additional existing
exploratory strengths and physical-gate policy; do not tune on final test.
An original path retained in effective accounting is not a fallback to release
when repair fails. A validated reference needs accepted/unchanged status,
resolved safe clearance and dynamic feasibility. No MPC execution is implied.

Before progressing, compare nominal dynamic failure types, raw repaired
feasible-safe rates, false positives, full-denominator recovery, abstentions
and safe regressions. Target minimum steering comparable to .9; no guarantee
of matching fixed strength. Predeclare any noninferiority margin and perform
fresh independent evaluation before making a statistical claim. If reference
quotas or calibration ranks fail, increase independent development/sample
budgets without changing margins or selecting final-test cases.

## Checks

```sh
uv run pytest tests/unit/test_continuous_local_sdf.py \
  tests/unit/test_local_sdf_clear_regime.py \
  tests/unit/test_local_sdf_independent_scoring.py \
  tests/unit/test_local_sdf_independent_cohort.py \
  tests/unit/test_local_sdf_independent_repair.py \
  tests/unit/test_local_sdf_wide_detour.py \
  tests/integration/test_local_sdf_training.py
```

CORE.WORK1–8, CORE.CODE1–7, CORE.PIPE1–5, CORE.INPUT1/6,
CORE.TEST1/3/5/6/10/12, BE.WORK9/11, BE.CODE5/8 apply. This is an opt-in
scientific experiment, not a production release policy. Reuse existing stage
H1s, immutable input artifacts and atomic receipt publication. The new codec
is an explicit compatibility boundary, not a new network or dependency.
