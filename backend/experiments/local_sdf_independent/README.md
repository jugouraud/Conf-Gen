# Independent-anchor continuous-driving POC

Use the current continuous-driving workflow in
[CONTINUOUS_DRIVING.md](../local_sdf_training/CONTINUOUS_DRIVING.md).
The contract below describes the straight baseline. For the opt-in curved
preset and its curvature-aware context schema, see the continuous-driving guide.
The paired safety, detection and repair CLIs remain historical. No pairing, paired means, LEACE,
directional correction or MPC is involved here.

## Run

Generate/train with the flexible-endpoints and continuous-training presets
as documented in the continuous-driving guide.
Run from the repository root, with a fresh output directory:

```bash
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data \
  --checkpoint runs/continuous-model \
  --sha256 TRUSTED_WEIGHTS_SHA256 \
  --output runs/independent-late-obstacle \
  --anchors 30 --reference-budget 1000 --calibration 200 --test 200 \
  --seed 20261211
```

Use the trusted digest from the model training receipt. The command above is
a mixed independent POC on the mixed training population.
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

## Mixed clear and obstacle population (default)

The default `--regime mixed` reserves 25% of all retained anchors for
physically obstacle-free safe scenes: floor(anchors/2) of the safe bank,
with the remaining safe anchors split between detour and non-blocking
scenes when enabled. Unsafe anchors still require obstacle overlap.
Calibration and test independently shuffle exactly floor(N/4) clear
slots before inference; all outcomes, including clear road-boundary
failures, are retained. Use even anchor counts and primary counts divisible
by four for exact 25%. Obstacle omission applies only to real obstacles.

Both classes use the original joint decision and mixed repair. Handcrafted
context appends an obstacle-presence indicator (scale 1); absent circle
coordinates are zero. Learned SDF embeddings already share one shape.
Nested banks preserve the scenario quotas. Clear-only and obstacle-only
legacy runs remain available via `--regime clear` and `--regime obstacle`.
Fixed scenario quotas do not imply exchangeability of pooled class scores;
report mixed coverage empirically, not as a new conformal guarantee.
The obstacle-only contract below otherwise remains applicable.

## Bidirectional counterfactual references (opt-in)

Set `--counterfactual-pairs N --anchors N` to construct N complete obstacle
pairs; no unpaired obstacle anchors are retained. The dataset must enable
nonblocking scenes. The fixed bank size is required; alpha and context grids
remain supported. Half (rounded down) of pairs use nonblocking scenes;
the remainder use detour scenes. In mixed regime add floor(2*N/3) independent
clear safe controls, preserving approximately 25% clear anchors overall.
Thus mixed mode has N unsafe and N+floor(2*N/3) safe anchors. Obstacle regime
has N anchors per class. Clear-only regime cannot use this mode.

- Detour: genuine full-context collision -> procedural safe trajectory ->
  reverse/forward conditioning fit -> safe replay.
- Nonblocking: genuine full-context safe generation -> procedural colliding
  trajectory -> reverse/forward conditioning fit -> unsafe replay.
- Clear: full-context natural safe controls only, with no fabricated obstacle
  or artificial road departure.

The detour law is unchanged from the simplified POC (straight/gentle bends,
no S-bends, 55-70% road length, +/-0.25 m lateral, radius 0.55-0.85 m).
Nonblocking obstacles use the dataset's roadside law on simplified roads.
Every pair has identical geometry, complete SDF, endpoints and original seed.
The procedural target is selected in the representable codec subspace, then
fitted with 240 Adam iterations through forward and reverse Heun. Only the
static scene embedding offset changes. Both labels require dynamic feasibility.
Safe targets/replays require clearance lower bound >= 0.30 m (or stricter
configured margin); unsafe targets/replays require clearance upper bound
<= -unsafe_margin and witnessed actual obstacle overlap at that margin.
Both replay directions require finite XY RMS <= 0.15 m; no minimum detour
is required for these counterfactual pairs. No fit/target means both members
are rejected, never a partial pair or relaxed cutoff.

Add `--strong-pair-contrast` for the strong-differentiation ablation. Both
obstacle pair members (including the natural primary) must satisfy the
stricter safe lower clearance >= 0.50 m or unsafe upper clearance and
obstacle-specific overlap <= -0.20 m, or stricter configured margins.
The procedural codec-projected target and the actual same-seed reconstructed
pair must each have XY RMS separation >= 0.80 m and maximum absolute lateral
separation >= 1.50 m at matched physical nodes. Rank feasible procedural
candidates by descending pair RMS minus 0.10 s^2 times acceleration RMS
(finite-difference proxy), not similarity to the primary. Reconstruction
RMS <= 0.15 m and dynamic feasibility remain mandatory. Both pair directions
use the same gates. No signature-distance threshold is fitted or imposed.
Clear controls, quotas, scene sampling law, inversion, KNN, calibration and
repair are unchanged (stress endpoint checks use the stricter clearance).
The receipt stores the policy; attempts store projected/replayed separation
and signed dominant lateral correction (safe minus unsafe, ego y axis).
The side is diagnostic only; no side quota or coverage claim is made.
Budget exhaustion fails explicitly, so begin with a small pair bank.

The fitted offsets are retained for actual fixed-probe drift and steering;
KNN uses unchanged physical context features. `reference.jsonl` stores both
classes and explicit parent IDs; `counterfactual_attempts.jsonl` reports
primary class, direction, targets, fit residuals and replay outcomes.
Receipt labels/visibility count primaries only; selected counts include
both pair members and clear controls. All attempted geometries are reserved
across splits. Calibration and test remain original unselected draws, and
must be recalibrated against the new reference bank. `--obstacle-fault` can
still change held-out inference, but never hides obstacles in paired references.

For a POC use `--anchors 20 --counterfactual-pairs 20 --reference-budget 10000
--regime obstacle --context sdf` with the usual model arguments. Mixed mode
preserves the clear controls instead. Artificial unsafe fields are deliberately
constructed failure modes, not observations of natural failure frequency.
This is source-seed development evidence, not a transfer/safety guarantee;
fixed probes still cannot distinguish two seeds with identical conditioning.
Run `uv run pytest tests/unit/test_local_sdf_counterfactual_reference.py`
with the existing independent cohort tests.

## Asymmetric KNN and optional development grid

`--k` remains the fallback for either class (default 5). Override one or both
with `--k-safe 10 --k-unsafe 1`; the safe neighbourhood also determines the
repair target, and both sizes are used to check the steered signature.

Replace any scalar axis with its grid counterpart, for example:

```bash
uv run python -m backend.experiments.local_sdf_independent.pipeline \
  --training-dataset runs/continuous-data --checkpoint runs/continuous-model \
  --sha256 TRUSTED_WEIGHTS_SHA256 --output runs/asymmetric-grid \
  --obstacle-fault --anchors-grid 30 50 100 --k-safe 10 --k-unsafe 1 \
  --alpha-grid .025 .05 --unsafe-alpha-grid .2 .5 .8 \
  --reference-budget 3000 --calibration 300 --test 200 --seed 20261215
```

Scalar and grid forms of the same axis are mutually exclusive. Any grid flag
activates the Cartesian product (at most 64 settings per context mode and 128
in total); omitted axes use scalar defaults. All quotas must accommodate both K
values. Clear mode allows safe alpha, anchor and context grids only.
Use `--context handcrafted` (default), `--context sdf`, or
`--context-grid handcrafted sdf` to compare representations on shared draws.
SDF mode now uses the frozen model's full learned scene embedding (goal,
state and physical SDF), with Euclidean distance. It replaces raw raster RMS
retrieval from schema v7; v8 receipts distinguish the representations.
Both modes retain physical scene information even under obstacle omission,
while probe signatures use the observed model SDF.

Grid mode generates the largest reference bank once, uses nested first-eligible
subsets with the existing safe scenario quotas, and freezes one common probe
bank from the largest bank. All attempted reference geometries are reserved.
Calibration and evaluation primaries, seeds and probe signatures are shared;
all class thresholds are recalibrated before any evaluation draw. Each
configuration runs the original minimum-strength repair once per flagged draw.
The root `comparison.json` lists settings and metrics per configuration;
`a<N>_s<alpha>_u<unsafe-alpha>/` contains that configuration's calibration,
decisions, repairs and exact IDs into the shared root `reference_bank.npz`.
Multi-mode grids append `_ctx-<mode>` to the directory name. The first mode's
features are in the root bank; alternate `context_features_<mode>.npz` files
contain only features and aligned IDs, not duplicated signatures. Mode and
feature-bank path are recorded per run. Thresholds are distinct by mode.
A failed configuration fails the overall run; no silent cutoff relaxation.
Grid results are development evidence, not final held-out performance: choose
settings externally and validate a single frozen configuration on a fresh seed.
A single run may use different probes/reference attempts from a grid subset.

## Controlled obstacle-omission POC (optional)

Add `--obstacle-fault` to the command above and choose a fresh output path.
Fault mode uses central blocking obstacles (x fraction .45-.55, positive y .10-.25 m,
radius .40-.55 m) for the detour component of ALL splits. An independent RNG stream hides the obstacle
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

Non-blocking safe anchors need no minimum detour; all clearance and dynamics criteria remain. Hidden is not synonymous with
unsafe, and visible is not synonymous with safe. Insufficient quotas or
calibration classes still fail explicitly. This tests controlled synthetic
conditioning failures, not natural unsafe generation rates. Class-wise
calibration/test must share the same fault mixture and scene distribution.

## Contract (mixed obstacles; fault-mode overrides above)

- All reference, calibration and test scenes are straight single-circle
  scenes with independent sampled road widths, goal distances, initial speeds,
  obstacle centers and radii. With the new dataset, all splits use a 50/50 pre-inference mixture of
  non-blocking and detour scenes. The detour component uses x in [0.60, 0.65] times goal x, y in [0.30, 0.55] m, radius
  in [0.50, 0.70] m. This one-sided late-obstacle stress population targets
  the return-to-goal phase of learned detours. In the failed development run,
  15/38 draws in this subset collided and 5/38 were eligible unsafe anchors
  (3/38 eligible safe anchors); these are retrospective, not held-out rates.
  Non-blocking scenes contain a real roadside circle outside the endpoint corridor;
  the nominal training targets include direct safe paths for these scenes. The stress population
  does not guarantee collisions, straight unsafe paths or real driving prevalence.
  The previous broad-population run is development evidence only.
- A single nominal output is generated per geometry with its own random seed.
  Reserve all training and attempted reference geometries; independently seed
  calibration and final test. Keep first eligible references until each quota
  fills: dynamically feasible safe clearance lower >= 0.30 m and, for detour scenes only, max lateral
  deviation from the nominal endpoint transition >= 1.25 m; dynamically feasible unsafe upper <= -0.10 m with
  an obstacle-specific overlap witness. Half the safe quota (rounded down) is
  reserved for non-blocking scenes; the remainder is for detour scenes. No correspondence, same seed, same
  scene, same goal or cross-scene safe-path witness is required. Do not edit an
  output or move an obstacle after seeing its path to create a collision.
- Reference selection is deliberately selective. Calibration and final test use
  preassigned counts and retain every primary outcome, including unresolved
  and dynamically infeasible outcomes. Only resolved classes enter existing
  binary metrics/calibration; unresolved counts stay visible. Class-wise
  split-conformal validity needs exchangeable class-conditional calibration/test
  draws for the fixed scoring policy; it is not joint safe acceptance coverage
  and says nothing about physical safety of repaired outputs.
- Context vector: [goal x (m), speed (m/s), road width (m), goal y (m), road-centre y (m),
  obstacle x (m), obstacle y (m), obstacle radius (m)]. Fixed scales
  [1, .25, 1, 1, 1, 3, 1.1, .5]. Independently choose K_safe and K_unsafe nearest contexts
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
  tests/unit/test_local_sdf_independent_grid.py \
  tests/unit/test_local_sdf_independent_cohort.py \
  tests/unit/test_local_sdf_wide_detour.py \
  tests/unit/test_local_sdf_safety.py \
  tests/unit/test_local_sdf_detection.py \
  tests/unit/test_local_sdf_repair.py
```

The sampler double in the cohort test only tests data contracts and is not
model evidence. Full real-model validation requires a trained continuous
checkpoint. First inspect reference yield and class counts, then detection
and mixed repair; only increase complexity after the POC is satisfactory.

Only minimum signature-accepted constant strength is evaluated. No fixed
strength or physical-gate retries, and no boundary projection, are run.
