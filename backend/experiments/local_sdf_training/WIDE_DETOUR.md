# Incremental local-SDF experiment: levels 0–2

Base: `mpc_integration` at `568f51db80b0836a5b45ea6fb73c22c3bb4f50e0`.
The opt-in `wide_detour` mode leaves the existing four-family efficient policy
and default TOMLs available. No new dependencies or changes to the flow model,
physical validator, detector, steering equations or MPC. Train a fresh model;
use its own dataset/checkpoint hashes and fresh directories for every stage.

## 0 — Feasibility pilot

The preset has two equally sampled families: clear and one central, slightly
laterally offset obstacle. Roads are straight, 5–6 m wide, with aligned endpoints
8–9 m apart. The offset is opposite the target detour side; mirrored siblings
share one geometry/split. The model still sees only SDF, speed and goal.
The mandatory 1.5–1.8 m polynomial midpoint amplitude is not a clearance value.
The unchanged continuous validator independently requires 0.35 m clearance to
road/obstacles after the vehicle footprint and dynamic feasibility. A shortfall
in quota fails rather than falling back to smaller deviations. References are
nominal-only; no intentionally colliding training examples.

From the repo root, create a pilot copy (504 train, 104 validation and 104 test
targets; each group supplies four targets):

```sh
mkdir -p runs
sed -e 's/train_groups_per_scenario = 625/train_groups_per_scenario = 63/' \
    -e 's/validation_groups_per_scenario = 125/validation_groups_per_scenario = 13/' \
    -e 's/test_groups_per_scenario = 125/test_groups_per_scenario = 13/' \
    backend/experiments/local_sdf_training/wide_detour.toml > runs/wide-pilot.toml
uv run python -m backend.experiments.local_sdf_training.generate_dataset \
  --config runs/wide-pilot.toml --output runs/wide-pilot-data
uv run python -m backend.experiments.local_sdf_training.visualize_dataset \
  --dataset runs/wide-pilot-data --output runs/wide-pilot.png
```

Inspect scene/candidate rejection counts, split/side balance, clearance quantiles
and rendered trajectories before scaling. The pilot is not evidence of model
performance. Do not loosen physical limits to fill quotas.

## 1 — Train the nominal vector field

```sh
uv run python -m backend.experiments.local_sdf_training.generate_dataset \
  --config backend/experiments/local_sdf_training/wide_detour.toml --output runs/wide-data
uv run python -m backend.experiments.local_sdf_training.train_model \
  --dataset runs/wide-data --output runs/wide-model
```

The full preset requests 5,000 train, 1,000 validation, and 1,000 held-out test
targets, with 50% direct and 25% per detour side. Existing `training.toml`
uses 12 knots, FM-only, 100 epochs and 15% unconditional dropout. Proposed
progression gate: >=95% collision-free and >=90% dynamically feasible on the
prespecified held-out population, with margins and unresolved rates reported.
Do not use final test outcomes for checkpoint selection; use validation for
iteration. These targets are experimental, not achieved results.

## 2 — Frozen-model pair generation

```sh
uv run python -m backend.experiments.local_sdf_safety.generate_dataset \
  --config backend/experiments/local_sdf_safety/wide_detour.toml \
  --training-dataset runs/wide-data --checkpoint runs/wide-model \
  --sha256 TRUSTED_WEIGHTS_SHA256 --output runs/wide-safety
uv run python -m backend.experiments.local_sdf_safety.audit_dataset \
  --training-dataset runs/wide-data --dataset runs/wide-safety
uv run python -m backend.experiments.local_sdf_safety.visualize_dataset \
  --dataset runs/wide-safety --output runs/wide-pairs.png --split paired_test
```

Substitute the trusted digest from training. The existing bounded search perturbs
one obstacle, retaining road, initial state, goal, seed, solver and step count.
The larger position/radius budgets may expose out-of-training-distribution
failures. Accept only genuine unmodified generated paths with dynamic feasibility,
>=0.30 m safe lower clearance, <=-0.10 m unsafe upper clearance, >=0.20 m cross
lower clearance, >=1 m maximum same-time XY separation, and >=1.25 m maximum
safe-path lateral distance from its endpoint chord. Rank full-cross-margin pairs
first, then larger separation, then smaller scene distance. Record/audit the two
path metrics in metres. Old datasets/settings missing the new fields retain
legacy thresholds and ranking; source fingerprints may still require rebuilding
old dependent artifacts. Regenerate fresh artifacts for this experiment.

Target 40 reference and 20 paired-test pairs. If the frozen model never produces
eligible collisions or cross-compatible pairs, publish the existing incomplete
status; do not manufacture trajectories, relax margins, or switch integrators.
Representative calibration/generalization scenes are drawn independently from
the unperturbed simplified mixture; they may have too few collisions for finite
classwise conformal thresholds. Do not calibrate on selected pairs. A separately
specified independent perturbation distribution is a future experiment if needed.
The paired cohort is a stress distribution, not a nominal failure-rate estimate.
No claim of repaired-output coverage or closed-loop safety.

## Checks and policy

```sh
uv run pytest tests/unit/test_local_sdf_generation.py tests/unit/test_local_sdf_wide_detour.py \
  tests/unit/test_local_sdf_safety.py tests/integration/test_local_sdf_training.py \
  tests/integration/test_local_sdf_safety_dataset.py
```

CORE.WORK1–8, CORE.CODE1–7, CORE.PIPE1–5, CORE.INPUT1/6, CORE.TEST1/3/5/6/10/12,
BE.WORK9/11, BE.CODE5/8, BE.TEST1/3/5/7/18/19 apply. No measured runtime or
model performance improvement is claimed. Only advance to detection/repair
once genuine, separated pair yield is demonstrated.
