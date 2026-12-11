# Continuous-driving experiment (flexible endpoints, mixed obstacles)

Base: `mpc_integration` 846f836cfc58f22212a28a726d8300f2337644d7.

## Scope and contracts

The existing wide-detour expert generator already samples positive speed
0.85–1.10 m/s, validates continuous forward speed >0.10 m/s, and does not
impose a terminal stop. Keep horizon 32, dt .25 s, vehicle limits and existing per-scenario quotas.
The original straight preset remains the baseline; the opt-in curved preset
below adds gentle bends only. Nonzero initial steering, emergency stopping and
online MPC still require a later revision. Clear scenes have no phantom circles.

The required model uses the same four immutable header slots, now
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
  --config backend/experiments/local_sdf_training/flexible_endpoints.toml \
  --output runs/continuous-data
uv run python -m backend.experiments.local_sdf_training.train_model \
  --dataset runs/continuous-data \
  --config backend/experiments/local_sdf_training/continuous_training.toml \
  --output runs/continuous-model
```

Set SHA to the trusted weights_sha256 in the completed training metadata.
The existing independent orchestrator generates references, defines frozen
banks and NULL probes, samples calibration, freezes cutoffs, then generates
and evaluates independent test primaries. The default mixed run includes 25% clear scenes:

```sh
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data --checkpoint runs/continuous-model \
  --sha256 "$SHA" --output runs/continuous-mixed --regime mixed \
  --obstacle-fault --anchors 30 --reference-budget 2000 \
  --calibration 300 --test 200 --k 5 --alpha .05 --unsafe-alpha .05 \
  --intervals 10 --seed 20261213
```

For separate obstacle-only and clear-only baseline runs:

```sh
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data --checkpoint runs/continuous-model \
  --sha256 "$SHA" --output runs/continuous-obstacle --regime obstacle \
  --obstacle-fault --anchors 30 --reference-budget 2000 \
  --calibration 300 --test 200 --k 5 --alpha .05 --unsafe-alpha .05 \
  --intervals 10 --seed 20261213
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data --checkpoint runs/continuous-model \
  --sha256 "$SHA" --output runs/continuous-clear --regime clear \
  --anchors 30 --reference-budget 1000 --calibration 300 --test 200 \
  --k 5 --alpha .01 --intervals 10 --seed 20261214
```

The obstacle fault mixture is controlled synthetic conditioning omission;
physical context retrieval and validation still see the real obstacle.
Clear context KNN uses goal x, speed, road width, goal y and road-centre y. The clear safe bank includes
feasible original model draws with sufficient clearance, with no minimum
detour; unsafe clear test outcomes are still retained. Clear calibration is
safe-only, with its own alpha and threshold (at .01 at least 99 resolved safe
calibration draws for a finite rank). No unsafe cutoff or coverage exists in
that regime. Fixed probes cannot distinguish seed-only failures at identical
conditioning. This is not repaired-output conformal coverage.

## Flexible lateral endpoints and non-blocking obstacles

The default `flexible_endpoints.toml` preset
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
Aligned historical presets retain zero endpoint offsets. The new preset adds
625/125/125 non-blocking geometry groups (train/validation/test), with two
validated direct references and their mirrors per group: 10,500 targets total
across the three scenarios. The one roadside circle lies beyond the entire
endpoint lateral corridor by its radius, vehicle footprint, configured
clearance and 0.15 m extra margin. The circle remains in the unified SDF.
In the independent obstacle regime, a separate RNG chooses non-blocking
or detour geometry with equal probability before inference. The safe anchor
quota reserves floor(N/2) for non-blocking and the remainder for detour;
unsafe anchors still require actual collision witnesses. Calibration/test
retain every draw and labels are physical, not scenario-derived. Clear
remains obstacle-free and safe-only. Fault omission remains independent. Do not compare thresholds from
different feature schemas or reuse old checkpoints after source changes.

## Opt-in gentle curved road segments

Use the new `curved_endpoints.toml` instead of `flexible_endpoints.toml` in
the dataset generation command, and fresh `runs/curved-data` and
`runs/curved-model` paths for generation/training. The historical preset
is unchanged. Curved mode samples straight/left/right with equal probability
before feasibility filtering, with bend magnitude .015-.03 inverse metres.
The road is a local graph y=c(0)+k*x²/2, with constant vertical width;
it is not a constant-radius arc or a complete circuit. Left/right are
balanced by the existing mirror augmentation. The start still has zero
heading and steering; a quintic ramp joins the bend while preserving those
initial conditions. The model receives curvature through the existing SDF
and goal, not a new conditioning token. The latent and training architecture
are unchanged. The circle locations and detour amplitudes are road-relative.
The exact polygon and continuous bicycle/clearance checks remain authoritative;
non-blocking is a sampling policy, not a guaranteed physical class on bends.

Train a fresh checkpoint from scratch; substitute the new dataset/model
paths in both independent POC commands, with fresh outputs and seeds.
Curved context KNN inserts signed bend k at index 5 (scale .025 inverse m)
into the straight feature schema, yielding 6 clear / 9 obstacle features.
Road width and centre are evaluated locally instead of using a global bounding
box. Straight experiments retain their existing feature dimensions and scales.
All probes, anchors, cutoffs and evaluation cohorts must be regenerated.
Historical paired experiments are not supported for curved wide-detour scenes.

Run the geometry/dataset checks before training:

```sh
uv run pytest tests/unit/test_local_sdf_curved_endpoints.py \
  tests/unit/test_local_sdf_wide_detour.py \
  tests/unit/test_local_sdf_independent_cohort.py \
  tests/unit/test_local_sdf_independent_scoring.py \
  tests/unit/test_local_sdf_independent_grid.py
```

Inspect the retained curve mix and physical class yield. To test whether the
trained model uses road geometry rather than only the goal, compare held-out
SDFs with different bends but matched feasible endpoints and speed. Report
errors and clearance by turn direction. These unit tests do not establish
learned curvature accuracy, anchor yield, safety or closed-loop racing.

## Opt-in variable curvature / S-bends

Use `variable_curvature.toml` for a fresh dataset and train the existing
continuous architecture from scratch. The old presets are unchanged. Before
feasibility filtering, the five equiprobable road types are straight, left,
right, left-right and right-left. The new graph is
`c(x)=c(0)+k*x^2/2+q*x^3/(3*L)` with `q=0` for old shapes and `q=-k`
for S-bends, so its second derivative changes sign at `L/2`. The magnitude
of k is unchanged (.015-.03 / m); true geometric curvature is
`c''/(1+c'^2)^(3/2)`. The physical polygon and existing validator remain
responsible for actual clearance. The reference basis adds the cubic term
and retains initial zero heading/steering, endpoint XY and coefficient shape.
The polygon supplies both coefficients; no new model token or latent dimension.
The handcrafted KNN vector adds q at index 6 (scale .025 / m); clear/obstacle
dimensions are 7/10. The alternative `--context sdf` uses the full learned
scene embedding from the frozen model (goal, initial state and physical SDF),
not the raw raster. Euclidean retrieval uses all `context_width` coordinates
(128 in the continuous training preset), with no extra feature scaling.
The generator uses exactly the same scene encoder; its raster can differ
under the controlled obstacle-omission fault.
Both modes retrieve using the physical scene, including omitted obstacles;
model signatures/anchor contexts still use the observed (possibly faulted)
SDF. The comparison isolates the representation, not information access.

### Sharper turns up to 45 degrees

Use `sharp_bends_45.toml` instead of the previous variable preset. This
opt-in law keeps the five shape probabilities and samples each nonstraight
shape's peak tangent angle uniformly between its previous maximum and 45
degrees, conditional on L. The old maxima are atan(.03*L) for parabolas
and atan(.03*L/4) for S-bends. The cap concerns the tangent relative to the
initial road direction on [0,L], not vehicle steering or integrated turning.
The straight component is unchanged. Feasibility filtering can bias the
retained angle distribution; inspect the actual retained geometry mix.
Lateral raster bounds expand to [-11,11] m with the same .25 m spacing;
train a fresh checkpoint for that grid. No vehicle limits are relaxed.

Run the existing geometry/dataset and independent checks above plus
`uv run pytest tests/unit/test_local_sdf_independent_sdf_context.py`.
For the first comparison, freeze the previous development choice and vary
only the retrieval representation, e.g.:

```sh
uv run python -m backend.experiments.local_sdf_training.generate_dataset \
  --config backend/experiments/local_sdf_training/sharp_bends_45.toml \
  --output runs/sharp45-data
uv run python -m backend.experiments.local_sdf_training.train_model \
  --dataset runs/sharp45-data \
  --config backend/experiments/local_sdf_training/continuous_training.toml \
  --output runs/sharp45-model
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/sharp45-data --checkpoint runs/sharp45-model \
  --sha256 "$SHA" --output runs/sharp45-context-grid \
  --regime mixed --obstacle-fault --context-grid handcrafted sdf --anchors-grid 100 150 200 \
  --alpha-grid .05 .075 .10 .15 --unsafe-alpha-grid .05 .20 .50 .90 \
  --k-safe 10 --k-unsafe 1 --reference-budget 3000 \
  --calibration 500 --test 500 --seed 20261222
```

Set SHA from the trusted completed training receipt. Use `--context handcrafted`
(default) or `--context sdf` for a single mode; `--context-grid handcrafted sdf`
crosses both with the existing anchor/alpha axes (48 combinations per mode,
96 total for the command above). All modes use one reference cohort, nested
IDs, common probes and calibration/test draws; thresholds are frozen
separately before any test draw.
The root reference_bank.npz stores the first mode, shared probes/signatures;
context_features_<mode>.npz stores only alternate feature matrices and IDs.
Each grid directory records its mode and exact feature/reference artifacts.
`comparison.json` names the mode for every run. Grid settings are development
choices, not independently validated. Use the clear-only baseline if needed
and inspect all five road types, including infeasible/unresolved outputs,
collision rates before/after repair, false positives and safe regressions.
Do not tune the final test cohort; a fresh frozen run is required after any
change. The obstacle-omission results are synthetic, not natural failure
rates or repaired-output conformal coverage. Nonzero initial steering,
more general road shapes and full-track online MPC remain subsequent work.

## Minimum acceptance strength

For a flagged signature, select the nearest safe signature within its context
subset. Search the existing constant grid {1/I, ..., 1}, I = intervals, and
choose the smallest value accepted by the frozen safe/unsafe decision rule
(safe-only in the clear regime). Verify the actual repaired field at the probes,
replay the original seed, and sample one repaired reference. If no schedule
passes, abstain; if physical validation fails, record the failure without trying
another strength. No fixed-strength comparisons, physical-gate selection or
boundary projection occur in the active pipeline. Raw decoded references are
not guaranteed safe or suitable for MPC; no repaired-output coverage is claimed.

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
CORE.TEST1/3/5/6/10/12, BE.WORK9/11, BE.CODE5/8 apply. This is a
scientific experiment, not a production release policy. Reuse existing stage
H1s, immutable input artifacts and atomic receipt publication. The new codec
is an explicit compatibility boundary, not a new network or dependency.
