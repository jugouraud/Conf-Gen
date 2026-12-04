"""Generate safety cohorts using the trusted frozen local-SDF flow checkpoint."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from backend.experiments.local_sdf_safety.format_safety_dataset import run_safety_dataset_generation
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints, read_toml_config
from backend.src.trajectory_flow.local_sdf_model import SDFTrajectoryFlowModel, make_local_context
from backend.src.trajectory_flow.read_local_dataset import read_local_metadata, read_scene_manifest
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Trusted weights.pt digest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("dataset.toml"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    settings = SafetySettings(**read_toml_config(args.config))
    nominal, config = read_local_metadata(args.training_dataset)
    rows = read_scene_manifest(args.training_dataset, config)
    forbidden = {row["geometry_id"] for row in rows}
    training_hash = calculate_file_sha256(args.training_dataset / "metadata.json")
    torch.set_num_threads(settings.threads)
    with threadpool_limits(limits=settings.threads):
        model = load_flow_checkpoint(args.checkpoint, expected_sha256=args.sha256, device=args.device)
        checkpoint_path = args.checkpoint / "metadata.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        expected_fit = {r["geometry_id"] for r in rows if r["split"] == "train"}
        expected_validation = {r["geometry_id"] for r in rows if r["split"] == "validation"}
        if (not isinstance(model, SDFTrajectoryFlowModel) or model.architecture.grid != config.grid
                or (model.architecture.horizon, model.architecture.dt) != (config.dataset.horizon, config.dataset.dt)
                or checkpoint["dataset_id"] != nominal["manifest_sha256"]
                or checkpoint["expert_manifest_sha256"] != training_hash
                or set(checkpoint["fit_groups"]) != expected_fit
                or set(checkpoint["validation_groups"]) != expected_validation):
            raise ValueError("Checkpoint is not bound to the supplied nominal dataset and conditioning geometry")
        model.assert_frozen()
        sources = [f"backend/experiments/local_sdf_safety/{name}.py" for name in (
            "generate_dataset", "format_safety_dataset", "sample_safety_pairs", "validate_generated_path", "safety_dataset_config", "read_safety_dataset")]
        sources += [f"backend/src/trajectory_flow/{name}.py" for name in (
            "generate_local_scenes", "local_dataset_config", "local_sdf_model", "read_local_dataset", "sample", "train")]
        sources += ["backend/src/expert/config.py", "backend/src/common/storage.py"]
        identity = {"model_revision": model.revision, "weights_sha256": args.sha256,
                    "checkpoint_metadata_sha256": calculate_file_sha256(checkpoint_path),
                    "nominal_metadata_sha256": training_hash, "nominal_manifest_sha256": nominal["manifest_sha256"],
                    "architecture": asdict(model.architecture), "torch": str(torch.__version__), "device": args.device,
                    "source_sha256": calculate_source_fingerprints(sources)}

        def sampler(scene_id, scene, sdf, seed):
            context = make_local_context(scene_id, scene.goal, scene.speed, sdf, config.grid,
                                         config.dataset.horizon, config.dataset.dt)
            return run_flow_sampling(model, context, "nominal", seed=seed, steps=settings.steps,
                                     solver=settings.solver).reference

        def report(progress: dict) -> None:
            print("Safety slot "
                  f"{progress['completed']}/{progress['total']} "
                  f"({progress['split']}/{progress['scenario']}); "
                  f"attempt={progress['attempt']}/{progress['attempt_limit']}, "
                  f"candidates={progress['candidate_attempts']}, "
                  f"generations={progress['candidate_generations']}", flush=True)

        result = run_safety_dataset_generation(
            config, settings, forbidden, identity, sampler, args.output, progress=report)
        model.assert_frozen()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
