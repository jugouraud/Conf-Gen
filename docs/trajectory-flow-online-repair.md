# Resident online scene repair

Base: `mpc_integration` at `dd8af5ef5c6980c87a38a3d5a916147f6c29c49d`,
plus the mixed-steering patch. The offline exhaustive `lambda_sweep.csv`
experiment is unchanged. This adds a resident reference-generation API, not a
controller, hard-real-time scheduler, or closed-loop safety certificate.

## Workload and acceptance

A live independent scene, the frozen trajectory-flow checkpoint, one selected
joint detector (fixed, pair_mean or LEACE), existing replay/nominal-bank
artifacts, fixed solver and signature nodes. Keep the initial seed, compatible
nearest-safe anchor, transported/literal field semantics, original-space RMS
aggregation, and calibrated joint rule. Physical validation is a final release
gate, not an oracle to choose lambda. No detector fitting or artifact reads in
the scene loop. No use of final-test scenes for performance tuning.

For the branch's H=96, dt=0.4 s configuration, an illustrative **200 ms**
reference-repair budget leaves some physical-step time for perception, tracking
MPC, communication and fallback; it is not a measured or specified SLO.
Measure the full pipeline on the actual target machine before deployment.
Report p50/p95/p99, deadline misses, no-reference outcomes and cold startup;
measure MPC and perception separately and together. A changed scenario requires
new conditioning and a new assessment. Never reuse a repair/decision from an
old obstacle prediction. Each request owns a current immutable scene snapshot.

## Changes and numerical decisions

* Startup loads/verifies the comparison once, reconstructs its reference bank
  and LEACE once, and keeps the checkpoint, thresholds and providers resident.
  Use existing paired replay cache `latent_states` and nominal bank saved
  latent states to load initial/final anchor residuals. No seed search or
  anchor rollout is necessary for these verified endpoints. The standalone
  engine also supports replay on a cache miss when endpoints were not supplied.
* `ResidentAnchorScorer` precomputes translated bank matrices and their FP64
  squared norms once. Only the deployed detector is evaluated. Adaptive modes
  retrieve K anchors with original stable ties, then compute original-space
  distances only for those K rows; fixed mode scores all rows. Retrieval stays
  exact mathematically: no ANN, FP16, change to K, or frozen query-neighborhood
  approximation. FP64 evaluation order can differ slightly from the old kernel.
  For N=10000 per class, J=9, D=100, each centered matrix is about 72 MB
  (decimal); two to four extra matrices are retained depending on detector.
  Existing input-stage memory budgets apply. The endpoint arrays need about
  8 MB per 10000 safe anchors (two 100-dimensional FP32 endpoints).
* The nominal trajectory is generated once and its trace is reused as lambda=0.
  Evaluate only positive strengths in increasing batches (default four),
  stopping at the first selected strength; lambda=1 is still included in the
  grid if no earlier candidate passes. No bisection or monotonicity assumption.
* `prepared_flow` caches query context embeddings once per flagged scene and
  anchor embeddings in a bounded 256-entry LRU, instead of re-encoding obstacle
  predictions at every solver step. It captures encoder module outputs using
  temporary PyTorch forward hooks during a normal drift call; hooks are always
  removed. Its specialized `flow_net` input layout is specific to the frozen
  model ABI and checked against ordinary drift at initialization. The engine
  owns the model exclusively; do not share it with concurrent callers or
  mutate parameters/buffers. Use `prepared=False` to exercise the public
  `drift_batch` fallback. No checkpointed source is modified.
* `run_batched_mixed_steering` evaluates nominal and anchor branches in one
  batched network call per Euler/Heun stage, accumulates only accepted-node
  states, evaluates null conditioning in one batch, and avoids decoding and
  physical validation for rejected candidates. Scalar verification re-integrates
  any provisionally accepted candidate (and scores close to a threshold) before
  final acceptance. At lambda=1 transported residual equality is checked.
* **Fast policy** (default): a 1e-5 score margin triggers scalar checks and
  reference scoring close to a threshold. This is a heuristic, not a certified
  error bound for batched FP32, ties, or neighborhood changes. A fast batch
  rejection could miss a scalar-accepted smaller strength. Strict mode uses
  the original scalar rollout and original `score_anchor_banks` for every
  considered strength, in ascending order, and gives the scalar-grid result
  when completed within budget. The physical release gate is the same in both
  modes. Do not infer identical repaired output distributions or reuse a
  conformal output-calibration quantile across these different policies.
* A failed physical check returns no reference; it does not search stronger
  candidates using physical labels. Timeout, busy, infeasible, missing anchor,
  numeric error and full-transport mismatch also return no reference. The
  caller must supply a separate safe fallback, with its own execution deadline.
  Deadline checks are cooperative, not preemption: a scalar rollout, BLAS
  kernel, device operation or validator already running may overrun. Do not
  block an actuator's control thread waiting for a Python inference job.

## Use the resident API

Start outside the control loop; set thread budgets for the process lifetime.
Keep the engine alive and reuse it rather than reloading from the CLI per scene.
The verified startup path is CPU-only, matching the current comparison/cache
contract. Do not silently move a CPU-calibrated detector to GPU/FP16. GPU is
potential future work only after synchronized end-to-end benchmarking and
numerical agreement/recalibration if necessary.

```python
from pathlib import Path
from threadpoolctl import threadpool_limits
from backend.experiments.trajectory_flow.online_anchor_startup import run_online_anchor_startup
from backend.experiments.trajectory_flow.online_anchor_repair import run_online_repair

with threadpool_limits(limits=4):
    engine = run_online_anchor_startup(
        Path('.cache/trajectory-anchor-comparison'), Path('.cache/trained-safe-flow'),
        trusted_sha256=trusted_sha, configuration='pair_mean', threads=4,
        intervals=10, batch_size=4, mode='transported', strict=False,
    )
    # Repeat this call for each immutable current Scene and guidance name.
    result = run_online_repair(engine, current_scene, guidance_name,
                               seed=current_seed, budget_ms=200.)
    # Only result.status == 'accepted' exposes a reference for downstream MPC.
    # Check freshness/deadline again before applying any control. Otherwise
    # hand off to the independently validated fallback controller.
```

## Real-checkpoint latency benchmark

```bash
uv run python -m backend.experiments.trajectory_flow.online_anchor_benchmark \
  --comparison .cache/trajectory-anchor-comparison \
  --checkpoint .cache/trained-safe-flow --sha256 "$SHA" \
  --configuration pair_mean --lambda-intervals 10 --batch-size 4 \
  --threads 4 --budget-ms 200 --count 100 --repeats 2 \
  --output .cache/online-pair-mean-fast.json
```

Run an otherwise identical command with `--strict` and a different output file
for the exact scalar-grid baseline; use a generous common budget (e.g. 5000 ms)
first to compare complete work and acceptance/strength disagreements, then the
actual deployment budget to measure deadline misses. Repeat with batch sizes
1,2,4,8 and `--no-prepared`; retain all no-reference outcomes in results. The
benchmark records cold startup separately, runs the same development scenes
and seeds each repeat, reports tails and per-case outcomes, and records source
hashes and runtime. Tune only on development; freeze the selected policy before
output calibration and independent final evaluation. Scene/reference physical
identity separation is checked. Timing contains nominal, scoring, repair,
validation, and per-call bookkeeping, not sensor acquisition or tracking MPC.

## Controlled CPU kernel measurements (not trained-model latency)

One BLAS/PyTorch thread, AMD EPYC 9V74, CPU PyTorch 2.10.0, nine repetitions
following one warmup, p50/p95 milliseconds. Random synthetic bank 10000 pairs,
J=9,D=100,K=50, four queries. Synthetic small conditional MLP (6-dimensional
latent), four strengths, Heun-32/J=9. Reconstructed numerical upstream APIs,
not a full repository checkout. Isolated setup/fitting time excluded from
steady-state measurements. No GPU/production checkpoint timing available.

| Kernel | p50 ms | p95 ms |
|---|---:|---:|
| Original scoring, all three configurations | 134.45 | 143.792 |
| Resident fixed | 14.028 | 14.296 |
| Resident pair_mean | 13.097 | 13.936 |
| Resident LEACE | 22.010 | 27.324 |
| Four serial scalar rollouts | 54.630 | 75.705 |
| Four batched rollouts (public drift_batch) | 7.270 | 7.824 |
| Four batched rollouts (prepared conditioning) | 6.579 | 6.744 |

Measured setup: bank fit 678 ms; resident geometry setup 46/93/129 ms for
fixed/pair_mean/LEACE respectively. Startup additionally reads real artifacts
and may be much longer. No aggregate scene latency or speedup is inferred from
adding isolated synthetic kernels; measure actual representative traffic.

## Verification and limitations

```bash
uv run pytest tests/unit/test_online_anchor_kernels.py \
  tests/unit/test_mixed_steering.py tests/unit/test_mixed_anchor_selection.py
```

22 tests passed in the reconstructed environment (17 new, five previous).
Tests exercise original-space and projected selection, optional nominal-safe
rows, both distance methods, Euler/Heun, literal/transported steering, prepared
and public batching, deadline checks, scalar first acceptance, physical
rejection, cache reuse and busy handling. The scene validator and checkpoint
loading are not real integration tests. Full repo regression, real checkpoint,
full startup, GPU, memory peaks, and closed-loop tests remain unverified.

Future optimizations should be benchmark-led: prefix signatures and partial
rollouts, fewer solver steps, fewer probes, K/precision changes or replacing
adaptive banks with approximate indexes change the scientific procedure and
require independent detector/output recalibration as applicable. The present
full-trajectory signature still includes t=1. It is not early-diffusion repair.
