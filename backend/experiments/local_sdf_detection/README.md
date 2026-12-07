# Local-SDF detection comparison

Use a **complete** frozen safety dataset from `local_sdf_safety.generate_dataset`,
its matching nominal training dataset, and the exact trusted checkpoint. The
older fixed-circuit anchor comparison remains unchanged. No model training,
trajectory generation, steering, LEACE implementation change, or MPC occurs here.

```sh
uv run python -m backend.experiments.local_sdf_detection.pipeline --training-dataset runs/local_sdf_data_direct --dataset runs/local_sdf_safety_direct --checkpoint runs/local_sdf_model_direct --sha256 <trusted-weights-sha256> --output runs/local_sdf_detection_direct
uv run pytest tests/unit/test_local_sdf_detection.py tests/integration/test_local_sdf_detection.py
```

Use a fresh output directory. `--probe-paths 3 --probes-per-path 3` gives nine
shared probes from independent Gaussian initializations, propagated with the
unconditional field only using the dataset's Euler/Heun solver and step count.
The first reference pairs in frozen manifest order supply endpoint metadata;
no calibration or final-test scenes determine probes. Full latent dimensionality
comes from the checkpoint, including reduced-knot models. All signatures are
(J,D) conditional-minus-unconditional drift responses in FP64 (the underlying
model is FP32); the same state/time is used for every condition. `nominal` is the
only guidance; anchors retain their original SDF conditions. No path is treated
as an anchor drift. No random seed replicate contributes a separate signature.

Compare existing CoDRe configurations: fixed full banks, paired-mean retrieval,
and LEACE retrieval. Both adaptive configurations score the selected **original**
signatures, not erased or averaged signatures. `--k 1 --method euclidean` uses
nearest-anchor distance; `--method anchor_static` uses the existing mean-distance
aggregation (and `--k` affects the adaptive configurations only). LEACE rcond
is `1e-10` by default. The existing dense covariance requires J*D <= 2048; cohort
matrices are also bounded. These settings must be fixed before calibration.

Fit both class-wise upper conformal order statistics on independent **primary**
calibration samples only: `--alpha .05 --unsafe-alpha .05`. The uncapped joint
rule rejects when d_safe > r_safe OR d_unsafe <= r_unsafe. As in the historical
comparison, finite positive thresholds are required for normalized ranking
max(d_safe/r_safe, 2 - d_unsafe/r_unsafe). At alpha=.05 a finite cutoff needs at
least 19 resolved examples of that class. If a cutoff is infinite/zero or a class
is missing, the run fails explicitly; do not silently change alpha, thresholds,
or replace calibration draws based on their labels. Use a larger independently
sampled calibration cohort when necessary. This comparison does not claim joint
safe acceptance of 1-alpha: the two conformal coverages are class-wise and need
exchangeability within the relevant class. No guarantee on the selected paired
stress distribution or on closed-loop execution is implied.

The loader verifies safety artifact hashes and the matching model revision,
trusted weights digest, nominal metadata and manifest. The pipeline freezes the
bank and calibration before auditing final-test records and applying thresholds.
The full existing physical audit checks geometry disjointness, labels, raster
consistency and matched-pair invariants; a failed audit cannot publish a complete
run. No reference fitting or selection uses test labels. Final results keep
`paired_test` (two outcomes per selected pair) and `generalization_test` (one
primary outcome per independently sampled scene) separate.

The positive class is **collision**, as defined by the safety dataset's clearance
label. Dynamic failures remain in the collision metrics when their labels are
resolved, and are counted separately; collision-free is not equivalent to
vehicle-feasible. Indeterminate/unavailable outcomes remain in the decision
files but are excluded from binary metrics, and absent SDFs have null scores.
AUROC and average precision (AUPRC convention) are null for a one-class test
cohort. Seed ambiguity statistics are carried into the experiment metadata, not
used as independent calibration/test observations. Coverage therefore concerns
resolved labels under the relevant sampling and exchangeability assumptions.

Artifacts: `experiment.json` (settings, source hashes, model/data identity),
`reference_bank.npz` (exact probes, seeds, pair IDs, original signatures, LEACE
parameters), `calibration.json`, per-configuration calibration scores and test
decisions/reports, `dataset_audit.json`, `comparison.csv`, `comparison.json` and
`status.json`. Only consume runs with status complete. Regenerate all downstream
artifacts for a new model/checkpoint or probe configuration.
