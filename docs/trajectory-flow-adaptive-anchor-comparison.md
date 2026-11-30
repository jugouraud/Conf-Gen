# Adaptive anchor comparison — trajectory flow

Base: `mpc_integration`, `dd5262086a5dc7d271b2fbccbe3e9ef7e0159140`
(Revise safe trajectory pipeline and document data formats, 2026-11-29).
See [the current data formats](trajectory-flow-data-formats.md). This is an
open-loop detection experiment for the frozen learned trajectory flow, not a
change to model training, online control, or repair.

## Inputs and commands

Use the current fused checkpoint, not the historical sharded expert-signature
bank builder. Set `SHA` to the independently trusted 64-character SHA-256 of
that checkpoint's `weights.pt`. Use existing complete development pairs and
independent scenario suite if already generated; otherwise, from the repo root:

```bash
SHA="REPLACE_WITH_TRUSTED_WEIGHTS_SHA256"
uv run python -m backend.experiments.trajectory_flow.challenging_paired_data \
  --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --output .cache/challenging-paired-10k --target-pairs 10000

uv run python -m backend.experiments.trajectory_flow.scenario_suite \
  --output .cache/flow-scenario-suite --development-count 4096 \
  --calibration-count 4096 --test-count 4096
```

`challenging_paired_data` is the development-only adaptive seed-search producer.
Its completed `pairs.jsonl`, `plan.json`, `summary.json` and `probes.npz` are
required. The reference stage uses all completed matched pairs and refuses
incomplete outputs. Custom generation configs must be supplied to the runner
as `--config` (safe-training/suite config) and `--pair-config` (hard-scene config)
with exact hashes matching the receipts. The defaults match the current branch.

## Extract multi-time signatures from existing pairs (no new seed search)

The completed paired file stores the accepted seeds, context, guidance and
final physical paths; the pair plan stores the integration solver and steps.
It does not store the intermediate latent states. Replay the two selected
seeds per pair (not the rejected seed attempts), using the same frozen model
and CPU sampler. The original paired files remain unchanged.

```bash
uv run python -m backend.experiments.trajectory_flow.anchor_replay \
  --pairs .cache/challenging-paired-10k \
  --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --output .cache/trajectory-signature-replay \
  --signature-count 9 --threads 4
```

If interrupted, repeat with `--resume` and exactly the same arguments. Each
64-pair batch stores matched member IDs, their accepted latent states and
conditional-minus-null drift signatures, and the maximum absolute full-path
coordinate reconstruction error (all physical positions, not only endpoints).
The runner refuses any replay whose maximum absolute coordinate difference
exceeds 1e-6 m. The original CPU checkpoint, software and thread settings
must reproduce the saved paths; if a mismatch occurs, do not silently
replace the selected pair or relax the tolerance. Each batch is atomically
published, and a completed receipt hashes every batch. A resumed completed
cache is validated rather than silently overwritten. An incomplete cache is
not usable for comparison. The cache is separate from the paired files and
can be reused for different K, alpha and scoring choices without replaying.
For N=10,000 pairs this requires exactly 20,000 sampler rollouts on first
successful extraction, not up to 64 seed attempts per scenario. The new
sidecar includes both `(J,D)` arrays per member; JSON storage is larger than
binary tensors. At 9 nodes and D=100, plan for roughly 1–2 GiB (actual size
varies). A new signature count requires a new cache.

## Run the comparison

Run the three configurations in a single experiment:

```bash
uv run python -m backend.experiments.trajectory_flow.anchor_comparison \
  --pairs .cache/challenging-paired-10k \
  --nominal-safe .cache/obstacle-free-safe-bank-5k \
  --suite .cache/flow-scenario-suite \
  --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --output .cache/trajectory-anchor-comparison \
  --feature trajectory_signature --replay-cache .cache/trajectory-signature-replay \
  --signature-count 9 --k 50 --method anchor_static \
  --alpha 0.05 --unsafe-alpha 0.05 --threads 4 --device cpu
```

The fused reference bank has **15,000 safe anchors** (10,000 converted safe
members of the matched pairs plus 5,000 validated obstacle-free nominal
rollouts) and **10,000 unsafe anchors** (the converted failed members of the
same pairs). The nominal bank contributes no unsafe rows and needs no
synthetic partner. All three detectors use the full safe and unsafe classes.
For `pair_mean`, paired rows use their shared midpoint for retrieval; a
nominal safe row is a singleton retrieved at its own signature. Unsafe
retrieval uses only the 10,000 paired midpoints. LEACE is fitted on the
10,000 matched pairs, then applied to all 25,000 reference signatures.
`reference.json` records these counts and both source receipts. The nominal
bank must have the same checkpoint, configuration, solver, step count, and
signature nodes as the replayed pairs. Its scene and sampling seeds must also
be separate from the suite and other development streams.

`--method anchor_static` is uniform mean of the selected original anchor
distances; `--method euclidean` uses nearest distance, matching the current
control detector's default. Both use the same aggregation for all three
selectors. `--k` is the number of anchors per class (1..1000 and no more than
N), `--rcond` defaults to 1e-10, `--seed` defaults to 20261230. CPU is the
default to match the paired-data producer; multi-time signatures require CPU
and the same thread/library settings as the replay cache. CUDA remains an
option for the legacy feature modes. Sampling uses the exact solver/steps from the pair plan
(default Heun-32). All configurations see the same sampled paths.

## Feature contract and methodological limitation

The PDF's fixed-probe signature has shape `(J,D)`; flatten it for retrieval.
**In this branch each matched pair shares the same conditioning/guidance and
therefore exactly the same fixed-probe signature, regardless of diffusion
seed.** Consequently the label covariance is zero, LEACE is identity, and the
safe and unsafe fixed-probe banks contain identical coordinates. A detector
cannot distinguish different outcomes for a single shared context with this
feature. It can still measure differences across contexts on independent scenes.

The default experiment now uses **trajectory-dependent multi-time signatures**.
At common accepted solver nodes `n_j` (default nine evenly spaced nodes,
including 0 and the final step), store

```
t_j = n_j / steps
signature[j] = v(x_seed(t_j), t_j, context, guidance) - v_null(x_seed(t_j), t_j)
```

For Heun-32 the default times are 0, 0.125, ..., 1. The locations are the
actual seed-specific latent states, not globally fixed spatial probes.
The Heun predictor at a future time is not an accepted state; the observer
records the first drift evaluation at each selected step and the final
accepted state supplied to `decode`. The existing `sample.py` is deliberately
unchanged because its source hash is part of the frozen checkpoint contract.
The observer forwards the actual sampler's nominal calls and performs only
additional drift/baseline evaluations at selected accepted nodes. Signatures
have shape `(J,D)`, in normalized latent drift units, with the FP32 model's
conditional-minus-baseline difference stored as FP64. Calibration and test
use identical observation, solver, step count, node count and feature code;
no matched query counterpart, clearance, validator output or label enters
feature construction. Physical labels are evaluated separately. The full
signature includes t=1, so this is a trajectory-level detector, not yet an
early online detector. Prefix-specific calibration is future work.

The existing `trajectory_drift_effect` (terminal re-encoded path) and
`probe_signature` (fixed spatial probes) remain optional diagnostic modes:
run with `--feature trajectory_drift_effect` or `--feature probe_signature`,
without `--replay-cache`, and with a fresh output. Physically invalid paths
are positives; failures need not be collisions. Numerical sampling/feature
failures stop the experiment visibly. For clean comparisons do not tune K,
feature, aggregation or alpha on final-test results.

## Three anchor policies

Let s_i/u_i be the flattened original signatures of matched development pair i,
and n_j the safe-only nominal signatures.
All reference policies are fitted before any calibration sampling:

* `fixed`: all `s_i` and `n_j` safe anchors and all `u_i` unsafe anchors.
* `pair_mean`: retrieve safe anchors using paired midpoints `(s_i + u_i)/2`
  together with singleton `n_j`; retrieve unsafe anchors using only the paired
  midpoints. Score the selected original class anchors. No counterpart query
  or invented unsafe nominal anchor is required.
* `leace`: fit binary label-balanced affine LEACE on the matched `s_i/u_i`
  rows, then independently retrieve K nearest projected safe (`s_i`, `n_j`)
  and K nearest projected unsafe (`u_i`) anchors. Original anchor coordinates
  are used for scoring.

Binary LEACE from PDF equations (1)-(3) can be implemented without an explicit
projection matrix. Let delta = mean(u_i - s_i) = 4 Cov(Z,L), C = Cov(Z,Z),
mu = mean(Z), and w = C^+ delta / (delta^T C^+ delta). Then
`f(z) = z - delta * ((z-mu)^T w)`. The implementation uses a symmetric FP64
covariance eigendecomposition with relative eigenvalue cutoff `rcond`, and
returns identity if the mean difference is exactly zero. Otherwise an erased
or unstable denominator fails rather than silently falling back. Selection is
Euclidean in flattened coordinates, ties resolved by paired file order followed
by nominal batch order.
Distances used in the decision are always original Frobenius / sqrt(J), never
projected distances. Erasing linear label covariance on training data does not
guarantee removal of nonlinear or out-of-distribution safety information or
that the remaining representation encodes only context.

## Calibration and evaluation

One seed drawn from a separate deterministic stream per independent scene,
with no seed search. The suite's `development` scene file is unused here (the
matched development pair artifact supplies the reference bank). Calibration
and final test are independent scenario-level partitions. File hashes, model
revision, scene stream seeds, group IDs and physical fingerprints are checked;
exact overlap across references/calibration/final test is rejected. Full
training physical fingerprints are not available in the checkpoint, so their
disjointness relies on independent scene generation and dataset IDs.

For each configuration, fit separate class conditional thresholds using
`calculate_conformal_cutoff`, with rank `ceil((n+1)*(1-alpha))`. The default
is uncapped, as in `backend/src/control/calibrate.py`; optionally pass
`--cap-alpha 0.05` to reproduce the existing safe-calibration cap policy on the
unsafe radius. Final test is sampled only after all three calibration artifacts
exist. In each case flag `D_S > r_S or D_U <= r_U`; continuous ranking is
`max(D_S/r_S, 2 - D_U/r_U)`. Both classes must have sufficient independent
calibration scenes for positive finite radii, and final test must contain both
classes for AUROC/AP. Enlarge the suite *before testing* if class counts are
insufficient. Do not use adaptively selected valid/failed pairs as calibration
or final test. With exchangeable same-class calibration/test samples, each
uncapped class region has marginal class-conditional coverage; this is not
coverage of the joint safe acceptance event. The optional unsafe cap can
reduce unsafe region coverage. Neither coverage nor label discrimination
implies a physical collision guarantee in closed loop.

## Artifacts and ownership

New output directory only. `experiment.json` records code fingerprints, settings
and library versions. `reference.json` records the replay receipt hash,
accepted node indices/times, the matched IDs, source/checkpoint
hashes, feature shape, and fitted LEACE mean/delta/dual. Calibration/final-test
`sampling.json` and `samples.jsonl` record source hashes, individual seeds, paths,
accepted latent states and signatures (for multi-time mode),
labels, clearance and validator output. `fixed/`, `pair_mean/`, and `leace/`
contain their own `calibration_scores.jsonl`, `calibration.json`,
`test_decisions.jsonl`, and `report.json`. Adaptive decisions include selected
safe/unsafe anchor IDs; `null` denotes the full fixed bank. Root `calibration.json`
is frozen before final test. Root `comparison.csv` and `comparison.json` contain
AUROC, average precision (AUPRC convention), class counts/prevalence, FPR, unsafe
flag rate, class-region coverage, joint safe acceptance and confusion matrix.
Trust only output with `status.json` equal to `complete`; failed/aborted runs
are not resumable, so use a new path. No source files or checkpoints are mutated.
The runner bounds reference count, cohort size, selected-ID and feature memory;
no (queries x anchors x features) tensor is created. CPU and GPU performance on
real data is unbenchmarked.

## Repair flagged final-test paths

After a comparison reports `status: complete`, the paired repair runner can
consume one detector's frozen decisions. This mode samples one new seed in the
same scene and guidance for each flagged path, validates the candidate, and
adopts it only if physically valid. It records the original, candidate and
after labels and paths; an unsafe or failed candidate leaves the original in
place. It does not steer toward a retrieved anchor or claim closed-loop safety.

```bash
uv run python -m backend.experiments.trajectory_flow.paired_detection_repair \
  --anchor-comparison .cache/trajectory-anchor-comparison-20270110 \
  --configuration pair_mean \
  --checkpoint .cache/trained-safe-flow \
  --sha256 22f515da23e0c89b791377504b980a131079e8f57101269f5733b32d819d2186 \
  --repair-seed 20270114 --threads 4 \
  --output .cache/trajectory-anchor-repair-20270110-pair-mean
```

Use `fixed` or `leace` with a separate output directory to evaluate those
detectors. The runner rejects an incomplete comparison, mismatched source
checksums, changed flags or labels, and duplicate/misaligned final-test rows.

## Checks

```bash
uv run pytest -q tests/unit/test_trajectory_adaptive_anchors.py \
  tests/integration/test_trajectory_anchor_comparison.py \
  tests/unit/test_trajectory_signatures.py \
  tests/integration/test_trajectory_signature_replay.py \
  tests/unit/test_calibration.py
uv run ruff check backend/src/trajectory_flow/adaptive_anchors.py \
  backend/src/trajectory_flow/trajectory_signatures.py \
  backend/experiments/trajectory_flow/anchor_*.py \
  tests/unit/test_trajectory_adaptive_anchors.py \
  tests/integration/test_trajectory_anchor_comparison.py \
  tests/unit/test_trajectory_signatures.py \
  tests/integration/test_trajectory_signature_replay.py
```

Numerical tests compare the binary projection with the dense PDF formula,
including a singular covariance and out-of-span queries; test separate class
retrieval, unprojected scoring, K=N equivalence, stable ties, and fixed-probe
identity. Artifact tests compare the three calibrations and frozen test decisions,
class counts, the optional cap and inadequate-class failures. Replay tests cover accepted Euler/Heun nodes, unchanged nominal outputs,
seed dependence, saved-path mismatch, and sidecar checksum/geometry. Real
checkpoint replay and full-repository tests require the actual checkout and data.
