# Local-SDF safety dataset (frozen model, no detector fitting)

Apply `codre_repository_cleanup.diff` and `local_sdf_training.diff` first.
This experiment adds no changes to CoDRe, the nominal trainer, model, sampler,
MPC, or existing experiment files. Use the actual completed local-SDF nominal
training dataset and weight-only checkpoint. The checkpoint must identify the
same training/validation geometry groups, nominal manifest, model horizon, dt
and grid. All nominal geometry groups (including its reserved test split) are
excluded. A separately seeded procedural geometry draw is used for each new
base scene; IDs are allocated to a single cohort before perturbation/inference.
No rejected pair base can migrate into another split.

## Commands

Run in the existing repository environment (`uv sync --locked`):

```sh
uv run python -m backend.experiments.local_sdf_safety.generate_dataset --training-dataset runs/local_sdf_data --checkpoint runs/local_sdf_model --sha256 <trusted-weights-sha256> --output runs/local_sdf_safety
uv run python -m backend.experiments.local_sdf_safety.audit_dataset --training-dataset runs/local_sdf_data --dataset runs/local_sdf_safety
uv run python -m backend.experiments.local_sdf_safety.visualize_dataset --dataset runs/local_sdf_safety --output runs/local_sdf_pairs.png --split paired_test
uv run pytest tests/unit/test_local_sdf_safety.py tests/integration/test_local_sdf_safety_dataset.py
```

Pass `--config` to use a different flat TOML and `--device cuda` if appropriate.
A fresh output directory is required. Pair slots search until accepted or the
total candidate budget is exhausted. Exit code 2 means the requested matched
pair yield was not achieved: the complete diagnostics and partial cohorts are
published with `status=insufficient_pair_yield`, and normal readers reject them.
Use `audit_dataset --allow-incomplete` to investigate; do not silently consume
an incomplete bank for reported results. No margins or quotas are relaxed.

Defaults request 60 reference pairs, 30 paired-test pairs, 80 independent
calibration scenes and 80 generalization scenes. Each representative scene has
one prespecified primary seed plus two diagnostic replicates. Pair slots rotate
through passage/asymmetric/detour; representative slots rotate through all four
nominal scenario families including obstacle-free roads. Pair generation has at
most 25 physical candidate attempts per base. The default total candidate budget
is 300,000. These are budgets, not predicted
pair yield or statistically sufficient calibration sizes. Keep class counts and
unresolved primary labels visible. Do not select or replace representative draws
based on safety, feasibility, compatibility, or scores. They describe the
specified raw scene mixture, not guaranteed exchangeability with a live car.

## Physical and pairing semantics

Reuse the prior local scene generator and SDF raster exactly: x forward, y left,
metres, positive free space, zero local pose/steering and positive initial speed.
Only circle centres and radii are perturbed, initially via signed coarse axes
(and additional random directions), then bounded fractions between nearby
observed safe/unsafe transitions. Track polygon, world-frame transform, speed,
goal, obstacle correspondence/count and diffusion seed stay fixed. All emitted
XY arrays are unmodified outputs of `run_flow_sampling` using `nominal` guidance.
The physical distance is the Euclidean norm of the concatenated differences in
corresponding circle (x,y,r), all in metres. Per-circle displacement and radius
change from the base are limited by the configuration; pair distances can span
both sides of that range. Search is finite, not a global optimization claim.
Distinct physical scenes with bit-identical raster conditioning are ineligible.

The frozen model only emits XY nodes, not a continuous bicycle-state/control
witness. Validation interprets these exact nodes using a not-a-knot cubic spline
in physical time. It does not impose an initial derivative or change a node.
It checks initial position/velocity/steering within explicit tolerances, goal
progress, forward speed, state/grid bounds, total acceleration, steering and
steering rate. Bernstein hulls give conservative derivative bounds per cubic
segment. This interpolation is a declared diagnostic convention, not a guarantee
of actual MPC tracking; the model's internal latent basis is not a continuous
bicycle rollout. Circular footprint and static obstacles match nominal geometry.

Physical labels use analytic polygon/circle distances, not raster values. Define
h as minimum component signed distance to the forbidden geometry minus the disc
radius, over the interpolant. Negative overlap with any component is a collision;
inside overlapping forbidden components this is not exact union penetration depth.
A sampled upper bound and Lipschitz travel lower bound, with numerical guard,
separate certified-by-this-check safe paths (lower >= 0), witnessed collisions
(upper < 0), and indeterminate intervals. Numerical generation failures are
unavailable, not invented collisions. Dynamic failure is reported separately,
not used to censor representative rows. Bounds are not formal interval arithmetic.

A pair requires both paths dynamically feasible and goal-progressing, own-scene
safe lower >= safe_margin and unsafe upper <= -unsafe_margin. The original safe
path must also have strictly positive conservative clearance in the unsafe scene,
providing a feasible alternative witness, with conservative improvement at least
compatibility_improvement. This is intentionally stricter than improvement alone;
no external optimizer and no repair-derived witness is used. Full cross safe
margin is preferred, then minimum physical scene distance among eligible sampled
pairs, then larger cross clearance and deterministic IDs. The unsafe scene is not
proven infeasible when a pair is rejected; it simply lacks a demonstrated witness.

## Frozen artifact and downstream evaluation contract

`metadata.json` records nominal config, candidate limits, hashes of checkpoint and
source files, runtime versions, model revision, split sizes, candidate failure
counts, pair rejection counts, distributions of clearance bounds, scene distances
and cross-compatibility, scenario/turn/obstacle balance, and seed ambiguity. The
four split JSONL files contain one row per accepted pair or representative base.
`geometry_ids.json` reserves every attempted geometry and its cohort, including
rejections. File checksums and data IDs are checked by the reader. Each pair row
stores its base circles, original contexts and original trajectories, fixed seed,
scene and pair IDs and compatibility evidence. Each representative row stores one
shared original condition and the primary/replicate trajectories and diagnostics.
The reader reconstructs the original `LocalSDFContext` from stored raster and ego
features; world reference = `EgoFrame(...).to_world(local_reference)`.

The prior fixed-circuit `anchor_comparison`/`anchor_replay` CLIs consume different
artifact and guidance schemas. Do not run them on this dataset directly. The
following is the integration boundary for the subsequent evaluation step:

```python
from pathlib import Path
from backend.experiments.local_sdf_safety.read_safety_dataset import (
    read_metadata, iter_cohort, restore_condition,
)
root = Path("runs/local_sdf_safety")
metadata, cfg = read_metadata(root)
# Load the trusted checkpoint with existing load_flow_checkpoint; verify
# model.revision and weights digest against metadata["model"].
for pair in iter_cohort(root, "reference"):
    safe = restore_condition(pair["safe"]["context"], cfg)
    unsafe = restore_condition(pair["unsafe"]["context"], cfg)
    # Use model.drift(x,t,safe,"nominal") and model.drift(x,t,unsafe,"nominal")
    # at the SAME externally frozen probes; baseline = model.baseline(x,t).
```

Construct the fixed probes, reference signature banks, pair means and LEACE
from reference data only (or an independently frozen probe source), freeze all
selection/scoring choices, then calibrate separately using only the primary
calibration draws. Use identical dataset IDs for every detector and repair
configuration; paired_test is selected stress evidence, generalization_test is
unselected. Treat unresolved labels explicitly; no code here fits or applies
conformal rules, measures detector performance, or changes the repair algorithm.
There is no side/unsafe guidance token: the anchor field must be evaluated using
its original SDF condition, not replaced by a saved XY path or a nominal guide
under the unsafe context. This is the context-agnostic paper setting.

Fixed-probe seed limitation: within a representative base, all seeds use exactly
the same conditioning. For resolved safe/unsafe outcomes s,u, the minimum number
of errors for any deterministic binary decision constant on that conditioning is
min(s,u). The metadata reports the mixed-label scene fraction and summed minimum
errors divided by resolved replicate-inclusive outcomes, plus the safe/unsafe
error counts for the two extreme decisions on mixed groups. Dynamic-feasibility
variation is counted separately. These are empirical ambiguity diagnostics, not
measured AUROC/FNR or a guarantee of population error; diagnostic replicates are
not independent conformal calibration units. No seed-only pairs are exported.

## V4: reference-only multi-seed contrast

Use `--config backend/experiments/local_sdf_safety/dataset_v4_pilot.toml` first.
The default `dataset.toml` and explicit `dataset_v4.toml` request 500 reference pairs, 30 selected
paired-test pairs and 400 representative scenes in each calibration/test split.
Omitting `--config` now selects full V4 on the next invocation; running jobs retain
their loaded settings. In the new reference policy, the existing
bounded candidate search screens on one seed, with mixed ordering alternating
nearest-scene and largest conservative cross-clearance contrast among compatible
candidates. One selected pair per geometry is confirmed on 16 fresh shared
seeds; a failed pair rejects the entire reference geometry. No signature,
conformal threshold, or repair result participates in selection.

Both paths must be dynamically feasible and meet their own-scene margins. In
addition the safe path must have at least the safe margin in the unsafe member's
physical scene, with the required conservative clearance improvement over the
unsafe path there. At least 15 of the 16 paired seeds must meet ALL conditions.
Unavailable/indeterminate/infeasible samples count as failures, not exclusions.
This is empirical anchor-quality filtering, not a confidence bound. The unsafe
scene is the common contrast evaluation environment; each stored SDF still
matches its own physical scene, preserving exact model replay and audit.

The screening witnesses retain the original `safe`/`unsafe` record shape.
`reference_validation` stores both lists of fresh original generations and
aggregate counts. The audit checks matched fresh seeds, revalidates the paths,
and recomputes joint success. Metadata counts confirmation work even on rejected
geometries. Reference search is limited by `pair_attempts_per_target` and the
total candidate budget, including confirmation rollouts; reserve work for the
paired-test cohort. Incomplete reference yield is an explicit failure; do not
reduce margins after looking at a final test. Other splits keep their original
selection and seed streams. The pilot uses a different seed from the full run.

For dataset-only ablations, copy the full config into fresh development configs:
(1) original reference count and single seed, (2) larger count and single seed,
(3) larger count, confirmation and `reference_pair_order = "nearest"`, (4) mixed
ordering with confirmation. Keep seed, representative counts and all detector
and repair options fixed across these development runs; regenerate calibration
thresholds per bank. Confirm the representative JSONL hashes match across runs.
The existing detector chooses unconditional probe initial conditions from the
first reference rows, so the realized fixed probe bank may vary; the unchanged
probe algorithm is not a guarantee of identical states. For a strict controlled
comparison audit the saved `reference_bank.npz` probe arrays; do not attribute
any differences exclusively to anchor labels if probes differ. Use a new frozen
independent final cohort after dataset design selection. Do not interpret improved
condition-level discrimination as seed-specific identifiability or improved
physical repair without measuring those outcomes.

## Verification and maintenance

Tests target actual physical diagnostics, candidate budgets, identical-SDF
rejection, seed dependence, repeatable output and geometry leakage. The integration
test trains a tiny temporary model solely as a test fixture, then checks the
frozen dataset CLI and exact replay; a one-epoch model is not expected to yield
compatible pairs. Production generation never trains. CORE.WORK1-8, CORE.CODE1-6,
CORE.ARCH3/8, CORE.PIPE1-5 and BE.TEST1/5/7/18/19 govern this incremental boundary.
