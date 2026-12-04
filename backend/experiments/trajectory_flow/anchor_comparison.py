"""Compare fixed, paired-mean and LEACE anchor banks for the frozen trajectory flow."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from backend.experiments.trajectory_flow.anchor_calibration import (
    run_anchor_calibration,
)
from backend.experiments.trajectory_flow.anchor_evaluation import run_anchor_evaluation
from backend.experiments.trajectory_flow.anchor_inputs import (
    FEATURES,
    run_anchor_inputs,
)
from backend.experiments.trajectory_flow.anchor_samples import run_anchor_samples
from backend.src.common.storage import calculate_source_fingerprints
from backend.src.expert.storage import publish_record


def run_anchor_comparison(args: argparse.Namespace) -> list[dict]:
    if (not 1 <= args.threads <= 32 or not 1 <= args.k <= 1000 or not 0 <= args.seed < 2**32
            or not 0 < args.rcond < 1 or not 0 < args.alpha < 1 or not 0 < args.unsafe_alpha < 1
            or (args.cap_alpha is not None and not 0 < args.cap_alpha < 1)):
        raise ValueError("Invalid comparison settings")
    output = args.output.resolve()
    if args.feature == "trajectory_signature" and args.replay_cache is None:
        raise ValueError("Run anchor_replay and provide --replay-cache")
    for source in (args.pairs, args.suite, args.checkpoint, args.config, args.pair_config,
                   args.replay_cache, args.nominal_safe):
        if source is None:
            continue
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Comparison output must be separate from source artifacts")
    output.mkdir(parents=True, exist_ok=False)
    publish_record(output / "status.json", {"status": "running"})
    publish_record(output / "experiment.json", {
        "schema": "trajectory-anchor-comparison-v1", "config": vars(args) | {key: str(value) for key, value in vars(args).items() if isinstance(value, Path)},
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "torch_version": str(torch.__version__), "sklearn_version": sklearn.__version__,
        "patch_base_commit": "dd5262086a5dc7d271b2fbccbe3e9ef7e0159140",
        "implementation": calculate_source_fingerprints([
            "backend/experiments/trajectory_flow/anchor_comparison.py",
            "backend/experiments/trajectory_flow/anchor_inputs.py",
            "backend/experiments/trajectory_flow/anchor_data.py",
            "backend/experiments/trajectory_flow/obstacle_free_safe_bank.py",
            "backend/experiments/trajectory_flow/anchor_replay.py",
            "backend/src/trajectory_flow/trajectory_signatures.py",
            "backend/experiments/trajectory_flow/anchor_samples.py",
            "backend/experiments/trajectory_flow/anchor_calibration.py",
            "backend/experiments/trajectory_flow/anchor_evaluation.py",
            "backend/experiments/trajectory_flow/bank_data.py",
            "backend/experiments/trajectory_flow/build_safe_signature_bank.py",
            "backend/src/codre/__init__.py",
            "backend/src/codre/select_anchors.py",
            "backend/src/codre/calibrate_thresholds.py",
            "backend/src/codre/score_anchor_distances.py",
            "backend/src/trajectory_flow/sample.py",
            "backend/src/detection/calibration.py",
            "backend/src/expert/validate.py",
        ]),
    })
    torch.set_num_threads(args.threads)
    try:
        with threadpool_limits(limits=args.threads):
            inputs = run_anchor_inputs(args.pairs, args.suite, args.checkpoint, args.config, args.pair_config,
                                       output, trusted_sha256=args.sha256, feature=args.feature, k=args.k,
                                       method=args.method, rcond=args.rcond, device=args.device,
                                       replay_cache=args.replay_cache, signature_count=args.signature_count,
                                       nominal_safe=args.nominal_safe)
            calibration = run_anchor_samples(inputs, output, role="calibration", seed=args.seed,
                                             excluded_physical=inputs.reference_physical_ids)
            thresholds = run_anchor_calibration(inputs.bank, calibration, output, alpha=args.alpha,
                                                unsafe_alpha=args.unsafe_alpha, cap_alpha=args.cap_alpha)
            # Do not open final-test scenes before the three calibration artifacts exist.
            final_test = run_anchor_samples(inputs, output, role="final_test", seed=args.seed,
                                            excluded_physical=inputs.reference_physical_ids | calibration.physical_ids)
            result = run_anchor_evaluation(inputs.bank, final_test, thresholds, output)
    except Exception:
        publish_record(output / "status.json", {"status": "failed"})
        raise
    publish_record(output / "status.json", {"status": "complete", "configurations": 3})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Trusted checkpoint weights SHA-256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("safe_training_200k.toml"))
    parser.add_argument("--pair-config", type=Path, default=Path(__file__).with_name("challenging_paired_10k.toml"))
    parser.add_argument("--feature", choices=FEATURES, default="trajectory_signature")
    parser.add_argument("--replay-cache", type=Path)
    parser.add_argument("--nominal-safe", type=Path, help="Completed safe-only nominal signature bank")
    parser.add_argument("--signature-count", type=int, default=9)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--method", choices=("euclidean", "anchor_static"), default="anchor_static")
    parser.add_argument("--rcond", type=float, default=1e-10)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--unsafe-alpha", type=float, default=0.05)
    parser.add_argument("--cap-alpha", type=float, help="Optional safe-calibration cap on unsafe radius")
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    print(json.dumps(run_anchor_comparison(args), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
