# Local SDF nominal trajectory training

Separate generator-training experiment. It does not construct safe/unsafe detector
labels, anchors, calibration splits, steering schedules or repair targets. Apply the
repository cleanup first; existing fixed-track experiments remain available.

## Run

From the repository root, in its existing Python environment:

```sh
uv run python -m backend.experiments.local_sdf_training.generate_dataset --output runs/local_sdf_data
uv run python -m backend.experiments.local_sdf_training.visualize_dataset --dataset runs/local_sdf_data --output runs/local_sdf_examples.png
uv run python -m backend.experiments.local_sdf_training.train_model --dataset runs/local_sdf_data --output runs/local_sdf_model
uv run pytest tests/unit/test_local_sdf_generation.py tests/integration/test_local_sdf_training.py
```

Pass `--config` to generation/training to use a different TOML. Dataset generation
requires a fresh destination. Training supports `--resume-from` for a matching new
run's `training-resume.pt`; old fixed-track resume checkpoints may fail the existing
source-fingerprint check after this trainer edit. Old completed model weights keep
the existing architecture/runtime fingerprint path. No dependency additions intended:
NumPy, SciPy, Torch, Matplotlib and the existing training utilities are reused.

## Data and split contracts

Each geometry group yields an independently sampled local road and its mirror;
both share one geometry ID and split. Clear roads, narrow passages, asymmetric
obstacles, and central detours are generated in equal scenario quotas per split.
The default is 140 independent groups, 280 scenes and 560 accepted paths
(400 train, 80 validation, 80 test). These are target counts, not a claim that this
small dataset is sufficient for generalization. Failed candidates are rejected;
if a group cannot fill its quota within the bounded budget, generation fails.
Every scene first tries zero additional lateral deviation, regardless of obstacle
count or scenario name. An aligned goal gives a straight path; an off-axis goal
uses the existing smooth endpoint transition to respect initial heading and
steering. If any such path passes the continuous validator, only distinct direct
references with different longitudinal speed profiles are retained. An incomplete
quota rejects the scene rather than introducing a gratuitous detour.
If no direct candidate passes, both signs are tried at increasing amplitudes
from zero to the configured upper `lateral_deviation` bound; the lower value is a
search breakpoint rather than a minimum required deviation. Within each tier,
feasible candidates are ranked by sampled path length, then mean squared steering
and steering-rate effort. The search stops at the existing reference quota; this
is a bounded candidate preference, not global shortest-path optimization.
The maximum attempt budget is max(references_per_scene, candidates_per_side) for
direct paths plus twice candidates_per_side for detours. With zero configured
speed variation, the identical direct path is validated only once. Mirroring still
balances nonzero sides without requiring both sides in a scene. Metadata records direct,
left and right target counts and the reference policy. A fresh dataset and model
are required to evaluate this changed training distribution.

Scene files are numeric uncompressed NPZ archives referenced by `scenes.jsonl`;
`metadata.json` records configuration, checksums, seed, generator source hashes,
scenario counts, rejection rates, and clearance distributions. Files retain the
world-frame origin and heading; the model sees only vehicle-frame information.
The coordinate convention is x forward, y left, metres, heading in radians.
For local point p, world point = origin + R(heading) p. The initial vehicle pose
and steering are zero in its own frame, with sampled positive forward speed.
Road boundaries and circular stationary obstacles are one forbidden union. The
SDF is a clipped raster signed distance (positive free, negative forbidden), on
fixed grid nodes. The raster approximation is *not* the collision verifier.

`states` has shape `(references, H+1, 5)` with `(x,y,heading,speed,steering)`;
`coefficients` stores two normalized-time polynomial power series per path,
ascending powers, so the continuous witness can be reconstructed. The trainer
uses `(H+1,2)` XY nodes at physical time `i*dt`. `deviation_side` is audit metadata,
not a guidance label or model input. In new datasets, 0 denotes zero extra lateral
deviation; +1/-1 denote positive/negative detour amplitude. Older datasets retain
their original side codes and are readable; use the patched reader for new data.
Geometry IDs derive from intrinsic sampled road parameters, not global location;
split identities are verified on load.
Test scenes are reserved and are not used for normalization, fitting or selection.

## Feasibility and conditioning

Smooth endpoint-anchored polynomial paths use analytical bicycle flatness:
heading = atan2(y',x'), speed = norm(p'), steering = atan(wheelbase * curvature).
Bernstein coefficient bounds on subintervals constrain speed, acceleration norm,
steering, steering rate, and position. Continuous free-space clearance is bounded
by exact polygon/circle distances at subinterval endpoints minus the maximum
possible distance traveled to the nearer endpoint, vehicle disc radius and a
numerical margin. This is conservative with respect to the configured kinematic
bicycle/disc and static geometry, not a formal floating-point proof, tire-dynamics
model or a guarantee that a subsequently sampled neural trajectory is feasible.
The reference model retains the existing conditional flow-matching objective and
endpoint-fixed representation. Set `[model].knots` from 1 to H-1; the checked-in
configuration uses 12 (24 random residual coordinates). Reduced models use a
not-a-knot residual basis to avoid forcing zero endpoint velocity; H-1 retains
the legacy codec exactly. All models emit the original H+1 physical XY nodes.
An SDF MLP replaces the legacy circle-list pooling encoder; normalized ego
speed and relative goal remain inputs. Only `nominal` guidance is supplied.
Legacy circle-specific focused/rollout losses are disabled. Checkpoint loading
selects the SDF architecture using its serialized grid and verifies the inference
sources. A future online adapter must rasterize the current local scene and
transform the resulting reference back to world coordinates; this experiment does
not integrate live MPC or change the existing CoDRe algorithms.

## Optional physics-aware flow-matching objective

The training-only objective is `FM + dynamic_weight * warmup * dynamic_loss`.
The checked-in `training.toml` is FM-only (`dynamic_weight = 0.0`). The previous
nonlinear penalty worsened short-budget generations; leave it disabled until
FM-only reduced-knot models are evaluated. Legacy constraint penalties remain
available using `dynamic_objective = "constraints"`.
The default `dynamic_weight = 0` preserves the previous FM calculation, random
stream, optimizer path and history fields. No collision loss, output smoothing,
projection, sampling changes or unsafe training targets are added.

The clean latent estimate is `xt + (1-t)*prediction`. Decoding uses the existing
fit-only coefficient normalization and spline basis: decoded target plus the
physical coefficient delta. This is algebraically the existing decoder with
fixed endpoints, but retains gradients rather than entering NumPy inference.
A precomputed not-a-knot cubic derivative operator uses physical `dt`, matching
`PathDiagnostics` in the unchanged safety dataset validator. It samples each
physical interval at vehicle substeps, including both one-sided knot jerks.

The four requested normalized squared excess penalties use speed, tangential
acceleration, `atan(wheelbase*curvature)`, and its analytic time derivative.
Additional terms cover total acceleration (the validator's stricter check),
forward/minimum speed, initial velocity vector (including heading), and initial
steering. Limits come from the frozen dataset vehicle configuration; initial
state tolerances come from `SafetySettings`. All examples, including classifier
free dropout examples, contribute. Each term is its temporal mean **plus**
`dynamic_peak_weight` times its per-trajectory maximum, then averaged over batch.

Physical calculations use float64 and a speed-squared denominator floor of
`1e-12 m²/s²`. No low-speed points are excluded; an explicit minimum/forward-speed
penalty remains active even at rest. This is a finite differentiable surrogate,
not a feasibility certificate. The validator bounds whole intervals using
Bernstein hulls and conservatively bounds steering rate by `L*abs(curvature_rate)`;
training uses the exact steering derivative. Therefore a zero sampled loss does
not guarantee validator acceptance, especially near rest or between sample times.

Optional legacy `[training]` keys (all weights are finite and nonnegative):

```toml
dynamic_objective = "constraints"  # legacy experiment; not recommended by default
dynamic_weight = 0.01               # lambda_dyn; experimental, requires tuning
dynamic_start_epoch = 0            # number of complete FM-only epochs
dynamic_warmup_epochs = 10          # ramp after activation; 0 means full immediately
dynamic_peak_weight = 1.0
dynamic_speed_weight = 1.0
dynamic_acceleration_weight = 1.0
dynamic_steering_weight = 1.0
dynamic_steering_rate_weight = 1.0
dynamic_total_acceleration_weight = 1.0
dynamic_forward_speed_weight = 1.0
dynamic_initial_velocity_weight = 1.0
dynamic_initial_steering_weight = 1.0
grad_clip = 1.0                     # existing global gradient norm cap
```

For `dynamic_objective = "derivative_matching"`, compare the velocity, Cartesian
acceleration and jerk of the decoded one-step clean estimate to those of the
original expert nodes, using the same physical spline derivative operators.
Normalize by max speed, max acceleration and max acceleration/dt respectively
(the last is a scale, not a hard jerk limit). Use mean squared vector errors,
without curvature divisions or temporal maxima. Optional individual weights
`dynamic_velocity_matching_weight`, `dynamic_acceleration_matching_weight` and
`dynamic_jerk_matching_weight` default to 1.0. Start with FM-only; then try small
positive weights, delayed activation (e.g. 20 FM-only epochs in a 100-epoch run),
and a 10-epoch ramp. No coefficient is validated yet. Derivative matching is a
training surrogate, not a physical feasibility certificate.

Keep `grad_clip` only once in the TOML. Validation always uses the full requested
lambda for comparable checkpoint selection across warm-up epochs. History logs
`train_mse`/`validation_mse` as unweighted FM, `*_objective` as weighted total,
`*_dynamic_loss`, each `*_dynamic_<term>`, and `dynamic_weight_effective`.
Resume identity includes the dynamic source, settings, physical configuration
and tolerances. The exact predecessor SDF source hash is accepted only for
unchanged full-knot inference; all other runtime fingerprints remain strict.
Resuming a training run across a source/config change is not supported.

## Reconstruction audit and ablations

Before retraining, compare original expert nodes with their projections on
train and validation data. Inspect lost feasibility, clearance and position
errors under the unchanged safety validator before selecting a knot count.
The audit is read-only with respect to the dataset; it never uses test data.

```sh
uv run python -m backend.experiments.local_sdf_training.audit_representation --dataset runs/local_sdf_data --knots 8 12 31 --scenes-per-scenario 8 --output runs/representation_audit.json
```

For a knot-count ablation, train FM-only models with identical settings except
`knots` (e.g. 31, 12, 8), then invoke `compare_objectives` with `--compare-knots`.
Use a sufficient training budget and more validation geometry families than the
10-epoch comparison. Keep the reserved test split untouched. New checkpoints
require new model-specific probes, banks and calibration artifacts.

For a matched loss comparison, copy `training.toml` into `fm.toml` and `physics.toml`,
set a positive dynamic weight only in `physics.toml`, and use fresh output directories.
Keep architecture, dataset, seed, epochs and optimizer settings identical.
Set `patience >= epochs` in both files to enforce equal optimizer budgets.

```powershell
uv run python -m backend.experiments.local_sdf_training.train_model --dataset runs/local_sdf_data --config fm.toml --output runs/fm_comparison
uv run python -m backend.experiments.local_sdf_training.train_model --dataset runs/local_sdf_data --config physics.toml --output runs/physics_comparison
uv run python -m backend.experiments.local_sdf_training.compare_objectives --dataset runs/local_sdf_data --baseline runs/fm_comparison --combined runs/physics_comparison --scenes-per-scenario 2 --seeds 101 202 303 --steps 32 --output runs/physics_comparison.json
uv run pytest tests/unit/test_local_sdf_dynamic_loss.py tests/integration/test_local_sdf_training.py tests/unit/test_trajectory_flow_rollout_loss.py tests/integration/test_trajectory_flow_training.py
```

Evaluation checks matched metadata and samples the original trajectories on a
fixed prefix per scenario of the held-out **validation** split; it does not use
the reserved test split. The report contains unchanged-validator feasibility,
conservative per-channel violation rates (speed includes forward/minimum speed),
dense peak quantiles, witnessed collision and indeterminate rates, mean pairwise
XY RMS diversity over seeds, and existing safe–unsafe pair-search yield. Pair
search uses the same fixed seeds and budgets and never replaces failed searches.
These development results are not a reserved-test or closed-loop safety claim.
