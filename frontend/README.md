# Local NiceGUI trajectory explorer

## First 100 challenging valid/failed pairs

The read-only paired browser works while `.cache/challenging-paired-10k` is still
being generated. It loads the first 100 pairs from completed, checksum-verified
batches, then shows one scene at a time with the valid path as a solid green
line and the failed path as a dashed pink line. The labels and clearances come
from the saved generator output. A dashed orange ring shows obstacle radius plus
vehicle footprint and required clearance; the browser does not sample or repair
paths.

From the repository root in WSL, run:

```bash
UV_PROJECT_ENVIRONMENT=/home/julien/.cache/thesis-safe-training-venv \
uv run --python 3.12 --with-requirements frontend/requirements.txt \
  python -m frontend.paired_browser --dataset .cache/challenging-paired-10k
```

Open <http://127.0.0.1:8082>. If fewer than 100 pairs have been committed,
the command reports the shortfall and can be rerun once another batch finishes.
This selected development set does not estimate the nominal failure rate.

This frontend visualizes the **existing frozen trajectory-flow model**, not a
new or randomly initialized model. It reads only the ready scene observations
from an expert dataset's `frozen.json`, not expert solution labels. The current
"circuit" is a rectangular driving area (metres), not a closed-loop race track.
Moving circular obstacle positions are interpolated at physical times
`start_time + i*dt` for `i = 0..H`.

From the repository root, after training has produced `.cache/trained-flow`, run:

```bash
uv sync --locked
uv run --with-requirements frontend/requirements.txt python -m frontend.app \
  --checkpoint .cache/trained-flow \
  --sha256 YOUR_TRUSTED_WEIGHTS_SHA256 \
  --dataset .cache/expert-many --split train
```

Find the trusted SHA-256 in your training command's receipt (or a separately
verified training log). The UI **requires** it; do not copy the unverified
`metadata.json` value as the trusted source. Open <http://127.0.0.1:8080>.
The NiceGUI dependency is isolated from the existing scientific `uv.lock`;
`uv run --with-requirements` installs it into an ephemeral overlay.
The app binds only to `127.0.0.1` and has no login or external serving mode.

Choose a ready scene, geometric guidance, seed, and Euler/Heun integration steps.
Click **Generate references** to sample the **actual** learned drift. The same
seed gives each guidance the same initial noise, making side-by-side comparisons
meaningful. Generate at most 12 overlaid references (1–3 seeds per guidance).
The time slider moves the obstacle and vehicle footprint markers along physical
prediction indices; dashed circles include the vehicle footprint. A scene can
be selected from the chosen expert split without loading `y_ref_star`.

The panel shows exact swept obstacle-disc surface clearance (including obstacle
turns between prediction knots) and boundary-disc clearance for each raw
reference. Negative clearance indicates overlap, not a conformal decision.
Sampling does **not** run MPC, detection, steering/repair, or a closed-loop
vehicle. A positive geometric clearance is not a deployment safety certificate.
Inspecting reserved splits for development or checkpoint selection would
invalidate an independent final evaluation; `train` is the default.

Check the patch with:

```bash
uv run pytest tests/unit/test_trajectory_visualizer.py -q
uv run ruff check frontend tests/unit/test_trajectory_visualizer.py
```

CPU is the default and the model is loaded only once at startup. The model
checkpoint's source fingerprints remain intact because this patch does not edit
`backend/src/trajectory_flow/{model,data,train,sample}.py`.

## Fixed expert and predicted trajectory browser

After generating a **new** fixed-obstacle dataset with
`backend.experiments.expert_trajectories.pipeline`, launch:

```bash
uv run --with-requirements frontend/requirements.txt python -m frontend.expert_browser \
  --dataset .cache/expert-fixed --split train
```

For **trained vector-field predictions**, use the very same browser with the
verified checkpoint from the training receipt:

```bash
uv run --with-requirements frontend/requirements.txt python -m frontend.expert_browser \
  --dataset .cache/expert-fixed --split train \
  --checkpoint .cache/trained-flow --sha256 YOUR_TRUSTED_WEIGHTS_SHA256
```

`--checkpoint` and `--sha256` must be provided together. The browser opens its
visual shell first, then loads only the selected page of 100 reference
trajectories. With a checkpoint, the verified model loads after that page is
visible; predicted paths remain sampled on demand (Heun, 32 steps, noise seed
42) and cached per browser page, not precomputed for all 100 paths. Use the
page selector to load another 100-path page; stale page loads are discarded.
Without a checkpoint, ground-truth browsing remains available and the predicted
checkbox is disabled. The browser verifies checkpoint weights/source
fingerprints with the existing loader and refuses a checkpoint with a different
dataset ID, horizon, timestep or guidance semantics. It never substitutes
labels for samples.

The ellipse stays at a **constant scale**; obstacle positions differ per scene.
Use the scrollable trajectory list to check each expert and, when available,
predicted path independently. The two paths for one index share the same scene,
goal and guidance; expert lines are solid, sampled predictions are dashed, and
both use the same color for that index. Selections persist, allowing up to 24
combined overlays. The most recently toggled scene's obstacle is always shown; each checked trajectory's own obstacle
and clearance ring use that trajectory's color (expert and prediction share
one obstacle). The background track never moves or rescales. The current row
shows its expert path length and, when sampled, positional RMS prediction error
in metres. The expert paths come from validated `expert-target-v1` files,
verified against the completed index. Predicted paths are raw samples from the
frozen learned vector field and are **not** validated safe paths or MPC rollouts.
"Shortest" means shortest among sampled, dynamically feasible Gaussian detours,
not a proof of global optimality over all continuous collision-free paths.
Long 7-25 m routes use H=96 and require a new dataset plus a newly trained
checkpoint; existing H=16 checkpoints are intentionally rejected. Changing the
split requires restarting the browser; keep `train` for development
so reserved evaluation labels remain untouched. The old `frontend.app` remains
available for its separate sampling/debugging controls, but is no longer needed
for side-by-side expert-versus-model trajectory browsing.

## Closed-loop MPC playback for frozen flow references

Use the same verified expert dataset and trajectory-flow checkpoint as above:

```bash
uv run --with-requirements frontend/requirements.txt python -m frontend.mpc_browser \
  --dataset .cache/expert-many --split train \
  --checkpoint .cache/trained-flow --sha256 YOUR_TRUSTED_WEIGHTS_SHA256
```

Choose a zero-based scene index, then click **Sample y_ref and run MPC**.
The browser reuses `expert_browser` checkpoint checks, frozen flow sampling,
and track SVG; it adds green executed positions and a dotted MPC prediction.
Play/pause and the physical-step slider replay the recorded response. Sampling
is once per scene (Heun/32, seed 42); no expert labels replace model output.

The SLSQP velocity-disc MPC tracks successive windows of up to eight physical
intervals from the generated `(N+1,2)` reference (N=96, dt=0.4 by default),
applying only the first bounded velocity at each step. It enforces speed,
command-slew, rectangular state, and swept obstacle constraints. The existing
fixed circuit is checked as a separate gate before control release; track
boundaries are not optimizer constraints. The default rollout uses zero process
noise. Solver failure stops the experiment instead of inventing safe controls.
This is not bicycle steering, online flow replanning, conformal calibration,
or a safety-certified or hard real-time vehicle controller.

```bash
uv run pytest tests/integration/test_trajectory_tracking_mpc.py -q
uv run ruff check backend/src/mpc backend/experiments/trajectory_flow/track.py \
  frontend/mpc_browser.py tests/integration/test_trajectory_tracking_mpc.py
```

## Live circuit demonstration

Run the cached arbitrary-endpoint checkpoint with its matching cap-05 joint
detection pilot bank (5,000 reference, 1,000 calibration, 4,000 evaluation groups):

```bash
uv run --with-requirements frontend/requirements.txt python -m frontend.live_demo \
  --checkpoint .cache/trained-short-dstar-200k-arbitrary-1k-cached \
  --detector .cache/short-dstar-200k-arbitrary-cached-joint-detection-cap05
```

The detector directory is a completed local artifact with 5,000 safe and
4,046 collision-verified unsafe references. To reproduce it from the cached
checkpoint's source shards, run:

```bash
uv run python -m backend.experiments.trajectory_flow.short_dstar_safe_similarity_pilot \
  --dataset .cache/short-dstar-200k-arbitrary-1k-shards \
  --checkpoint .cache/trained-short-dstar-200k-arbitrary-1k-cached \
  --output .cache/short-dstar-200k-arbitrary-cached-joint-detection-cap05-rebuild \
  --bank-groups 5000 --calibration-groups 1000 --evaluation-groups 4000 \
  --shards 200 --unsafe-fpr-cap 0.05
```

The pilot requires a new output directory. Point `--detector` at the rebuilt
directory to use that copy; the completed default artifact is read-only for
the live demo.

Open <http://127.0.0.1:8083>. Drag an orange obstacle marker on the circuit
and release it on the road to move it; an off-road drop restores its prior
position. The labeled distance and lateral controls provide a keyboard
alternative. Use **Add** and **Remove** to change the obstacle set. **Step**
executes one 0.4-second velocity-disc command; **Play** repeats the same full
loop, **Pause** stops automatic steps, and **Reset** restarts the car. The cyan
arc shows the sensor reach. At each step, the simulator senses
obstacles up to 8 m ahead along the circuit, samples a fresh trajectory from
the frozen model with only those obstacles in context, scores the generated
trajectory against the verified safe and unsafe reference banks, and modifies
the final diffusion stages toward a nearby safe-bank trajectory only when the
detector flags it. Tracking MPC uses the previous input and applies only the
first command. It follows the model's spatial route at 0.6 m/s target speed,
retrying shorter, slower prediction windows if a candidate leaves the circuit.
Geometric or MPC release failure stops the car.

Every diffusion modification triggers the notification “a trajectory has been
modified” and appears in the **Repairs** tab as an original/repaired overlay.
The detector was calibrated on one-obstacle expert and blind paths. Scores for
model-generated originals and multiple obstacles are exploratory; the UI does
not imply calibrated closed-loop safety.

Check with `uv run pytest tests/unit/test_live_demo.py -q` and
`uv run ruff check frontend/live_demo.py tests/unit/test_live_demo.py`.
