"""Run the three CoDRe detection configurations on frozen local-SDF cohorts."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from backend.experiments.local_sdf_detection.calibrate_detection import run_detection_calibration
from backend.experiments.local_sdf_detection.evaluate_detection import run_detection_evaluation
from backend.experiments.local_sdf_detection.prepare_detection import run_prepare_detection
from backend.experiments.local_sdf_detection.score_cohort import run_cohort_scoring
from backend.experiments.local_sdf_safety.read_safety_dataset import read_metadata, run_dataset_audit
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints, write_csv
from backend.src.expert.storage import publish_record
from backend.src.trajectory_flow.local_sdf_model import SDFTrajectoryFlowModel
from backend.src.trajectory_flow.read_local_dataset import read_local_metadata, read_scene_manifest
from backend.src.trajectory_flow.train import load_flow_checkpoint


def run_local_sdf_detection(args: argparse.Namespace) -> list[dict]:
    """Compose stages; final-test records are not parsed until calibration is frozen."""
    if (not 1 <= args.threads <= 32 or not 0 <= args.seed < 2**32
            or not 0 < args.alpha < 1 or not 0 < args.unsafe_alpha < 1 or not 0 < args.rcond < 1
            or not 1 <= args.k <= 1000 or not 1 <= args.probe_paths <= 32
            or not 1 <= args.probes_per_path <= 128):
        raise ValueError("Invalid detection settings")
    output = args.output.resolve()
    for source in (args.dataset, args.training_dataset, args.checkpoint):
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Detection output must be separate from input artifacts")
    metadata, config = read_metadata(args.dataset)
    safety = SafetySettings(**metadata["settings"])
    sizes = dict(reference=safety.reference_pairs, paired_test=safety.paired_test_pairs,
                 calibration=safety.calibration_scenes, generalization_test=safety.generalization_scenes)
    if metadata["missing"] or any(metadata["statistics"][s]["completed"] != n for s, n in sizes.items()):
        raise ValueError("Safety cohort quota incomplete")
    nominal, nominal_config = read_local_metadata(args.training_dataset)
    geometry = read_scene_manifest(args.training_dataset, nominal_config)
    forbidden = {row["geometry_id"] for row in geometry}
    identity = metadata["model"]
    if (config != nominal_config or identity["weights_sha256"] != args.sha256
            or identity["nominal_metadata_sha256"] != calculate_file_sha256(args.training_dataset / "metadata.json")
            or identity["nominal_manifest_sha256"] != nominal["manifest_sha256"]
            or identity["checkpoint_metadata_sha256"] != calculate_file_sha256(args.checkpoint / "metadata.json")):
        raise ValueError("Safety dataset is not bound to the supplied nominal data and trusted checkpoint")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        model = load_flow_checkpoint(args.checkpoint, expected_sha256=args.sha256, device=args.device)
        if (not isinstance(model, SDFTrajectoryFlowModel) or model.revision != identity["model_revision"]
                or json.loads(json.dumps(asdict(model.architecture))) != identity["architecture"]
                or model.architecture.grid != config.grid
                or (model.architecture.horizon, model.architecture.dt) != (config.dataset.horizon, config.dataset.dt)):
            raise ValueError("Safety dataset model revision or architecture mismatch")
        model.assert_frozen()
        # LEACE uses a dense FP64 covariance; bound both its dimension and the
        # materialized cohort matrices rather than risking unbounded allocations.
        dimension = model.codec.dimension * args.probe_paths * args.probes_per_path
        if dimension > 2048 or max(2 * sizes["paired_test"], 2 * sizes["reference"],
                                  sizes["calibration"], sizes["generalization_test"]) * dimension > 4_000_000:
            raise ValueError("Detection matrix budget exceeded; reduce fixed probe count or cohort size")
        output.mkdir(parents=True, exist_ok=False)
        publish_record(output / "status.json", {"status": "running"})
        try:
            sources = [f"backend/experiments/local_sdf_detection/{name}.py" for name in (
                "pipeline", "prepare_detection", "score_cohort", "calibrate_detection", "evaluate_detection")]
            sources += [f"backend/src/codre/{name}.py" for name in (
                "evaluate_signatures", "select_anchors", "score_anchor_distances", "calibrate_thresholds")]
            sources += ["backend/experiments/local_sdf_safety/read_safety_dataset.py",
                        "backend/experiments/local_sdf_safety/validate_generated_path.py",
                        "backend/src/trajectory_flow/read_local_dataset.py"]
            publish_record(output / "experiment.json", {
                "schema": "local-sdf-detection-v1", "base_commit": "81a1557b08b0a3c41d86e6ab1fcbacf7b2711874",
                "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "dataset_id": metadata["dataset_id"], "safety_metadata_sha256": calculate_file_sha256(args.dataset / "metadata.json"),
                "model": identity, "implementation": calculate_source_fingerprints(sources),
                "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "sklearn": sklearn.__version__},
                "probe_policy": "independent Gaussian seeds; NULL drift; reference endpoints only; common fixed states and times",
                "score_semantics": "conditional minus NULL drift; original-space Frobenius / sqrt(J); joint OR rejection",
                "label_semantics": metadata["label_semantics"], "primary_policy": metadata["primary_policy"],
                "cohort_seed_diagnostics": {s: metadata["statistics"][s].get("seed_diagnostics", {})
                                            for s in ("calibration", "generalization_test")},
            })
            inputs = run_prepare_detection(args.dataset, metadata, config, model, output, seed=args.seed,
                                           probe_paths=args.probe_paths, probes_per_path=args.probes_per_path,
                                           k=args.k, method=args.method, rcond=args.rcond)
            print("Frozen reference signatures and probes", flush=True)
            calibration = run_cohort_scoring(args.dataset, "calibration", sizes["calibration"], inputs)
            thresholds = run_detection_calibration(calibration, output, alpha=args.alpha, unsafe_alpha=args.unsafe_alpha)
            print("Frozen calibration thresholds", flush=True)
            # Audit exact persisted physical labels, split reservations and pair
            # compatibility before any evaluation. The audit cannot change fit.
            counts = run_dataset_audit(args.dataset, forbidden)
            publish_record(output / "dataset_audit.json", counts)
            results = []
            for split in ("paired_test", "generalization_test"):
                scores = run_cohort_scoring(args.dataset, split, sizes[split], inputs)
                results.extend(run_detection_evaluation(scores, thresholds, output, split=split))
                print(f"Evaluated {split}", flush=True)
            model.assert_frozen()
            write_csv(output / "comparison.csv", results)
            publish_record(output / "comparison.json", {
                "results": results, "positive_class": "witnessed collision (unsafe clearance label)",
                "scope": "paired selected stress test and independent primary scene test; not pooled or closed-loop",
                "reference_bank_sha256": calculate_file_sha256(output / "reference_bank.npz"),
                "calibration_sha256": calculate_file_sha256(output / "calibration.json"),
            })
        except Exception:
            publish_record(output / "status.json", {"status": "failed"})
            raise
        publish_record(output / "status.json", {"status": "complete", "configurations": 3, "test_cohorts": 2})
        return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dataset", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Completed local-SDF safety dataset")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Trusted weights.pt SHA-256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-paths", type=int, default=3)
    parser.add_argument("--probes-per-path", type=int, default=3)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--method", choices=("euclidean", "anchor_static"), default="euclidean")
    parser.add_argument("--rcond", type=float, default=1e-10)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--unsafe-alpha", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    print(json.dumps(run_local_sdf_detection(parser.parse_args(argv)), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
