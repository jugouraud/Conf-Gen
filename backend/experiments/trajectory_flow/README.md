# Conditional trajectory flow matching (velocity-disc research implementation)

This adds a **new, randomly initialized** PyTorch spline-trajectory vector field.
The flow transports Gaussian spline coefficients, with deterministic endpoint
metadata. It decodes them relative to a configured Silverstone reference; it never
samples independent Gaussian noise for all 97 physical waypoints.
No SD3/image checkpoint is loaded or reused. The supervised source is the existing
[`expert_trajectories`](../expert_trajectories/README.md) generator, which creates
validated `(observation, guidance, y_ref_star)` tuples through procedural
sampling and independent feasibility checks. The trajectory network starts **untrained** and must be trained before
any detector calibration or MPC reference release. Neither generator training
nor successful sampling certifies obstacle avoidance or tracking safety.

The [current data-format guide](../../../docs/trajectory-flow-data-formats.md)
specifies the fused training rows, development pair/bank rows, scenario-only
calibration inputs, and the compatibility limit of the older safe-set runner.

## Safe training data automation

`safe_training_200k.toml` defines 200,000 independent Silverstone scenarios for
vector-field fitting. Each scenario receives exactly one behavioral guidance:
approximately 50% nominal obstacle-free driving, 25% left avoidance, and 25%
right avoidance. Start, goal, initial tangent speed, and obstacle position are
sampled from recorded seed streams; the circuit, vehicle, and obstacle radius
remain fixed. Procedural generation takes the first
independently validated feasible candidate and rejects scenes without one. No
unsafe or obstacle-blind target is added to the training data.

Generate resumable 1,000-scene shards and fuse the final dataset with:

```bash
uv run python -m backend.experiments.trajectory_flow.training_data \
  --shards .cache/safe-training-200k-shards \
  --output .cache/safe-training-200k --workers 2
```

Use `--resume` after interruption. The command prints the actual accepted
trajectory count, rejection reasons, guidance coverage, and scenario split
counts. The configured count is the number of sampled scenarios; rejection means
the number of validated targets may be below 200,000. The `train` partition is
the only partition read by the vector-field trainer; its internal validation
holdout is assigned by scenario group. Once fusion reports `complete`, train
one new model from the fused dataset:

```bash
uv run python -m backend.experiments.trajectory_flow.pipeline \
  --dataset .cache/safe-training-200k \
  --config backend/experiments/trajectory_flow/config.toml \
  --output .cache/trained-safe-flow
```

The trainer streams `splits/train.jsonl` into numeric examples, checks the
completed dataset receipt and target count, and never reads the reserved
reference, calibration or test splits. It starts from random weights and saves
resumable state every five epochs. After an interruption, rerun with
`--resume-from .cache/trained-safe-flow/training-resume.pt`. The configured
200 epochs on CPU may take substantial time. The final sampled-reference
diagnostic uses at most 512 held-out training groups; `evaluation.json` records
both its sample count and full validation population. The checkpoint's
`metadata.json` and printed SHA-256 identify the frozen model for later bank
construction. Old replay, augmented, shard and cache training modes have been
retired; generation shards remain resumable input to the fusion step.

The training-data entry point does not sample detector banks or calibrate
conformal thresholds. Those stages require fresh scenarios and a frozen model.
The fusion step retains per-target receipts and checksums; a full independent
artifact audit remains available through the expert dataset `validate` command.

## Frozen-model bank data and LEACE preparation

After training, use a **new** scenario seed and separate output paths. This
command generates independent feasible scenarios, samples multiple flow seeds,
labels each generated trajectory with the existing physical validator, and
records fixed-probe effects once per context. The original trajectory, context,
guidance, safety score, and trajectory-dependent residual/drift are retained.

```bash
uv run python -m backend.experiments.trajectory_flow.bank_data \
  --scenario-config backend/experiments/trajectory_flow/safe_training_200k.toml \
  --scenarios-output .cache/bank-scenarios \
  --checkpoint .cache/trained-safe-flow --sha256 PASTE_TRUSTED_WEIGHTS_SHA256 \
  --output .cache/flow-bank-data \
  --scenario-seed 20261129 --scenario-count 4096 --scenes 1024 \
  --seeds 16 --probes 32 --bank-size 256 --steps 32 --solver heun
```

The bank scenario dataset ID must differ from the checkpoint's training
dataset IDs. The command reserves its own reference scenarios for fixed probes;
it does not read conformal-calibration or final-test scenarios. `contexts.jsonl`
holds seed-independent probe signatures and observed nominal failure rates.
`samples.jsonl` preserves the natural distribution of nominal model outcomes.
`bank.json` selects at most one safe and one unsafe nominal sample per identical
context and guidance, so its references are balanced and matched. If mixed
contexts are scarce, the bank status says so; it never invents unsafe labels.
Pass `--stress-steps 8` to produce separately labelled Euler stress samples;
`bank.json` records any stress-only matched pairs separately from the nominal
bank, so a policy change cannot be mistaken for a natural failure distribution.

The original fixed-probe signature supports context retrieval and
conditioning-level risk analysis. It is identical across sampler seeds for the
same context and guidance, so it cannot distinguish opposite trajectory labels
within a matched pair. The recorded trajectory drift effect is seed-dependent
and is the candidate representation for future local LEACE fitting. No LEACE
projection, conformal threshold, adaptive repair procedure, or physical safety
guarantee is produced by this command. Fit those on separate development data,
then freeze them before using independent calibration and final-test datasets.

## Challenging paired development data

`challenging_paired_10k.toml` keeps the Silverstone circuit, velocity-disc
vehicle, obstacle radius, and physical validator fixed. It shifts 90% of scene
guidance to left/right avoidance, moves obstacles closer to the centerline and
middle of the route, raises the initial speed range slightly, and samples longer
routes. This is a deliberate difficulty shift from model training. Only scenes
with a validated procedural reference enter the seed search.

The following command targets **10,000 completed valid/failed scene pairs**.
Each pair uses one context and guidance with two different frozen-model seeds.
The script draws up to 64 distinct random seeds per feasible scene, stops at
the first observed valid and failed trajectory, and moves to another scene if
one label never appears. It samples at most 40,000 candidate scenes in
500-scene batches; a shortfall is reported as `insufficient_pairs` with a
nonzero exit status. `tqdm` shows pair and scene progress in the terminal.

```bash
UV_PROJECT_ENVIRONMENT=/home/julien/.cache/thesis-safe-training-venv \
uv run --python 3.12 python -m backend.experiments.trajectory_flow.challenging_paired_data \
  --config backend/experiments/trajectory_flow/challenging_paired_10k.toml \
  --checkpoint .cache/trained-safe-flow \
  --sha256 PASTE_TRUSTED_WEIGHTS_SHA256 \
  --output .cache/challenging-paired-10k
```

The script first constructs 32 fixed probes from 256 validated scenarios on a
separate seed stream, then saves `plan.json`, `probes.npz`, `pairs.jsonl`,
`summary.json`, and per-batch receipts. Add `--resume` to the
same command after interruption. The pair file contains observation, guidance,
both generated trajectories, physical labels and scores, seeds, fixed-probe
signature, and trajectory-dependent drift representations. Pair selection is
adaptive and biased toward model failures, so this development set cannot
estimate the nominal failure rate or calibrate a conformal threshold. A
fixed-probe signature is identical for both members of a pair and alone
cannot identify which generated trajectory failed. LEACE does not guarantee
physical safety.

Generate the remaining scenario-only partitions from three more disjoint seed
streams with:

```bash
uv run python -m backend.experiments.trajectory_flow.scenario_suite \
  --config backend/experiments/trajectory_flow/safe_training_200k.toml \
  --output .cache/flow-scenario-suite \
  --development-count 4096 --calibration-count 4096 --test-count 4096 \
  --base-seed 20261130
```

The suite writes separate development, calibration, and final-test scenario
files, validates their initial conditions, and rejects duplicate physical
scenarios across the three roles. Keep their trajectories and seeds out of
model fitting and reference-bank selection. Select and freeze feature
definitions, retrieval, detection, and repair on development scenarios before
conformal calibration; run final testing only after calibration is fixed.
These local research artifacts are rebuildable from their recorded configuration
and seeds; retain or remove them under the project workspace's data policy.
