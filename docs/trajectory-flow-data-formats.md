# Trajectory-flow data formats and ownership

This describes the **current safe-training pipeline** and the data available for
detector development and conformal work. Paths below are local examples; generated
datasets, checkpoints, and calibration outputs live under `.cache/` and are not
Git source files. JSON and JSONL use UTF-8, finite numbers, and one JSON object
per JSONL line. SHA-256 fields are integrity/provenance checks, not signatures.

## Vector-field training

`safe_training_200k.toml` requests **200,000 sampled scenarios**, not 200,000
accepted trajectories. One of `nominal`, `left`, or `right` is assigned per
scenario with probabilities 0.50/0.25/0.25. Nominal scenes have no obstacle;
avoidance scenes have one circular obstacle. A procedural candidate enters the
dataset only after independent physical validation. There are no deliberately
unsafe training targets. Scenario groups are assigned to `train`, `reference`,
`future_calibration`, and `test` with configured weights 0.50, 1/6, 1/6, 1/6;
only accepted rows in `train` fit the vector field.

`backend.experiments.trajectory_flow.training_data` writes resumable expert
shards under `.cache/safe-training-200k-shards/batch-*/`, then fuses them into
`.cache/safe-training-200k/`. The fused dataset has `schema=expert-dataset-v1`:

| Path | Current meaning |
| --- | --- |
| `frozen.json` | Dataset identity, fixed scientific configuration, sampled scenes, scenario-to-split assignment, source hashes |
| `splits/train.jsonl` | Validated `expert-target-v1` rows read by the vector-field trainer |
| `splits/reference.jsonl`, `splits/future_calibration.jsonl`, `splits/test.jsonl` | Reserved expert labels; the vector-field trainer does not read them |
| `dataset.jsonl`, `targets/<id>.json` | All selected target rows and individual copies |
| `attempts/<id>.json`, `index.json` | Procedural attempt receipts, outcomes, target IDs, and file hashes |
| `normalization.json` | Dataset-level moments fitted from the expert `train` split; raw target values remain in metres |
| `summary.json`, `status.json` | Counts, rejection rates, checksums, and the final `complete` marker |

Each training line is one `expert-target-v1` JSON object. The training reader
requires `split="train"`, `usage="expert_training_target"`, and
`validation.valid=true`. The principal fields are:

| Field | Format and interpretation |
| --- | --- |
| `dataset_id`, `target_id`, `scene_id`, `group_id` | Fused dataset, target, scenario, and independent episode identities |
| `observation` | Full scene: initial state and velocity, goal, bounds, fixed track, physical start time, and zero or one timed obstacle |
| `guidance` | `{name, side, speed_scale, obstacle_index}`; requested driving behaviour, **not** a safety label |
| `y_ref_star` | Physical target positions, `(97, 2)` metres for the current `H=96`, `dt=0.4 s` disc model |
| `states`, `controls`, `timestamps` | `(97, 2)` states, `(96, 2)` velocity controls, and 97 physical times `start_time+i*dt` |
| `vehicle`, `planner`, `solver`, `validation` | Frozen model/geometry settings, procedural attempt metadata, and independent feasibility result |
| `seed`, `input_id` | Reproducible attempt provenance |

The trainer converts each row to **`(Context, guidance name, target trajectory)`**.
`Context` contains the current state, goal, obstacle centres at all 97 physical
times, `dt`, horizon, episode ID, and initial-velocity/bounds features. The
target remains the validated `(97,2)` path. Fit and internal validation groups
are split by `group_id` **within `train`**. Model normalization buffers are
fitted on fit groups only. `weights.pt` plus `metadata.json` form the frozen
`trajectory-flow-checkpoint-v1`; metadata records the dataset ID, fit/validation
groups, model revision, architecture, guidance meanings, source hashes, and
weights SHA-256. `training-resume.pt` is a separate in-progress training state.

## Detector development data

These artifacts do not calibrate a conformal rule:

| Producer | Files and row format | Use |
| --- | --- | --- |
| `bank_data.py` | `probes.npz` (`states[J,D]`, `times[J]`, `episodes[J]`); `contexts.jsonl` with `observation`, guidance, and fixed-probe `probe_signature[J,D]`; `samples.jsonl` with seed, sampling policy, generated `(97,2)` trajectory, physical label/score, residual and drift effect; `bank.json` with matched safe/unsafe sample IDs; `summary.json` with hashes/counts | Development references and local repair preparation |
| `challenging_paired_data.py` | Completed `batches/batch-*/pairs.jsonl` and receipts; each row has one context/guidance, `probe_signature[J,D]`, and `valid`/`failed` members with distinct seeds, generated trajectories, physical labels/scores, `trajectory_residual`, and `trajectory_drift_effect` | Adaptively selected valid/failed development pairs |

For the current checkpoint, `J=32` fixed probes and latent dimension `D=100`.
`probe_signature` is **conditioning-level and identical for both seeds** in a
pair. The generated path and its residual/drift effect depend on the seed.
Physical labels come from obstacle clearance, track clearance, and dynamic
validation; a failed path need not collide. The paired file at the output root
and its `summary.json` appear only after the full run; completed batch files are
readable during generation. Pair selection changes the observed failure
distribution, so these rows are not conformal calibration examples or a
nominal-failure-rate estimate.

## Conformal input and current implementation boundary

`scenario_suite.py` writes independent, scenario-level files:

```text
.cache/flow-scenario-suite/
  development/scenes.jsonl
  calibration/scenes.jsonl
  final_test/scenes.jsonl
  summary.json
```

Each scene line contains `scenario_id`, `group_id`, `observation`, a guidance
**name string**, and `physical_fingerprint`. The suite summary has schema
`trajectory-flow-scenario-suite-v1`, seed/coverage counts, rejection reasons,
and hashes for all three files. These are **scene inputs only**: they contain
no generated trajectory, safety label, detector score, threshold, or repair
decision. Sample and physically label the frozen model on those scenes; freeze
features, references, and any repair procedure before using `calibration`.
Keep `final_test` untouched until calibration is fixed. Split by scenario, not
by trajectory or diffusion seed.

The retained `build_safe_signature_bank.py` / `calibrate_safe_set_rule.py` /
`evaluate_safe_set_rule.py` path is a **historical expert-signature safe-set
pipeline**. Its bank is `safe_signature_bank.npz` plus `manifest.json`
(`safe-trajectory-signature-bank-v1`): `signatures[N,J,D]`, fixed probe arrays,
and aligned episode/target/guidance identifiers. Its `rule.json`
(`safe-trajectory-set-rule-v1`) stores reference/calibration row indices,
calibration scores, `alpha`, and a threshold computed from nearest-safe
fixed-probe distances. Its evaluator writes decisions and score arrays. That
bank builder requires sharded checkpoint `dataset_provenance`; the current
**fused** `trained-safe-flow` checkpoint does not have that field. It must not
be presented as a ready conformal stage for the current fused pipeline.

There is currently **no production conformal rule artifact or calibration
runner** consuming the new suite's `calibration/scenes.jsonl`. The disposable
obstacle-free pilot under `.cache/` reused the existing cutoff for diagnosis
only: its adaptively selected pairs and shifted obstacle/guidance mix do not
support a formal coverage claim. Fixed-probe or LEACE processing does not
guarantee physical safety.
