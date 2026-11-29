"""Build a frozen-model safe signature bank from held-out expert test targets.

The 1,000 selected test targets become reference-bank entries and must not also
be reported as an untouched test set. Probes come only from the independent
expert ``reference`` split. Expert safety labels are not conformal scores.

Example (from the repository root)::

    python -m backend.experiments.trajectory_flow.build_safe_signature_bank \
      --dataset-root .cache/silverstone-nominal-200k-half-distance \
      --checkpoint .cache/trained-silverstone-nominal-200k-half-distance-fm-once \
      --output .cache/half-distance-safe-signature-bank
"""

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.control.contracts import Example, ProbeBank
from backend.src.control.model import TorchTrajectoryAdapter
from backend.src.control.probes import run_probe_construction
from backend.src.expert.config import (
    DatasetSettings,
    ExecutionSettings,
    ExpertConfig,
    Guidance,
    PlannerSettings,
    VehicleSettings,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import read_record
from backend.src.expert.validate import run_expert_validation
from backend.src.trajectory_flow.data import context_from_target
from backend.src.trajectory_flow.model import TrajectoryFlowModel
from backend.src.trajectory_flow.train import load_flow_checkpoint

MAX_TARGET_LINE_BYTES = 16 * 1024 * 1024


def verify_dataset_shards(
    dataset_root: Path, metadata: dict
) -> tuple[tuple[Path, str], ...]:
    """Verify source shard identities against checkpoint provenance."""
    provenance = metadata.get("dataset_provenance")
    if not isinstance(provenance, list) or not provenance:
        raise ValueError("Checkpoint has no source-dataset provenance")
    expected = {
        item["dataset_id"]: item["manifest_sha256"]
        for item in provenance
        if isinstance(item, dict)
        and isinstance(item.get("dataset_id"), str)
        and isinstance(item.get("manifest_sha256"), str)
    }
    if len(expected) != len(provenance):
        raise ValueError("Checkpoint source-dataset provenance is malformed")

    paths = tuple(sorted(dataset_root.glob("batch-*")))
    if len(paths) != len(expected) or any(not path.is_dir() for path in paths):
        raise ValueError("Dataset shard count differs from checkpoint provenance")

    verified = []
    observed = set()
    for path in paths:
        status = read_record(path / "status.json")
        dataset_id = status.get("dataset_id")
        if status.get("state") != "complete" or dataset_id not in expected:
            raise ValueError(f"Incomplete or unexpected dataset shard: {path}")
        if dataset_id in observed:
            raise ValueError("Duplicate dataset shard identity")
        observed.add(dataset_id)
        manifest = path / "frozen.json"
        if calculate_file_sha256(manifest) != expected[dataset_id]:
            raise ValueError(f"Dataset manifest differs from checkpoint provenance: {path}")
        verified.append((path, dataset_id))
    if observed != set(expected):
        raise ValueError("Dataset shards do not match checkpoint source datasets")
    return tuple(verified)


def reservoir_sample_targets(
    shards: tuple[tuple[Path, str], ...],
    split: str,
    count: int,
    rng: np.random.Generator,
    fitted_groups: set[str],
    excluded_groups: set[str] | None = None,
) -> tuple[list[dict], int]:
    """Uniformly sample safe split rows, optionally excluding whole episodes."""
    if split not in {"train", "reference", "future_calibration", "test"}:
        raise ValueError("Unknown expert trajectory split")
    if type(count) is not int or count < 1:
        raise ValueError("Sample count must be a positive integer")
    excluded_groups = excluded_groups or set()
    selected: list[dict] = []
    seen_groups: set[str] = set()
    total = 0
    for path, dataset_id in shards:
        split_path = path / "splits" / f"{split}.jsonl"
        if not split_path.is_file():
            raise ValueError(f"Missing {split} split: {split_path}")
        with split_path.open("rb") as stream:
            line_number = 0
            while True:
                encoded = stream.readline(MAX_TARGET_LINE_BYTES + 1)
                if not encoded:
                    break
                line_number += 1
                if len(encoded) > MAX_TARGET_LINE_BYTES:
                    raise ValueError(f"Oversized target at {split_path}:{line_number}")
                line = encoded.decode("utf-8")
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    row.get("schema") != "expert-target-v1"
                    or row.get("dataset_id") != dataset_id
                    or row.get("split") != split
                    or row.get("usage") != "reserved_expert_label_not_conformal_score"
                    or row.get("validation", {}).get("valid") is not True
                ):
                    raise ValueError(f"Invalid safe {split} target at {split_path}:{line_number}")
                group_id = row.get("group_id")
                if not isinstance(group_id, str) or not group_id:
                    raise ValueError(f"Missing target group at {split_path}:{line_number}")
                qualified_group = f"{dataset_id}:{group_id}"
                if qualified_group in fitted_groups:
                    raise ValueError(
                        f"{split} group was used to fit the checkpoint: {qualified_group}"
                    )
                if qualified_group in seen_groups:
                    raise ValueError(
                        f"More than one target for {split} group: {qualified_group}"
                    )
                seen_groups.add(qualified_group)
                if qualified_group in excluded_groups:
                    continue

                total += 1
                if len(selected) < count:
                    selected.append(row)
                else:
                    replacement = int(rng.integers(total))
                    if replacement < count:
                        selected[replacement] = row
    if len(selected) != count:
        raise ValueError(f"Requested {count} {split} targets, found {total}")
    return selected, total


def validated_examples_from_targets(
    rows: list[dict], model: TrajectoryFlowModel
) -> list[Example]:
    """Independently validate targets and convert them to inference contexts."""
    result = []
    for row in rows:
        guidance = row.get("guidance")
        if not isinstance(guidance, dict) or guidance.get("name") not in model.guidance:
            raise ValueError("Target guidance is absent from the frozen model")
        expected = model.guidance[guidance["name"]]
        actual = {key: guidance.get(key) for key in ("side", "speed_scale", "obstacle_index")}
        if actual != dict(expected):
            raise ValueError("Target guidance differs from the frozen model catalogue")
        scene = Scene.from_record(row["observation"])
        expert_guidance = Guidance(**guidance)
        expert_config = ExpertConfig(
            VehicleSettings(**row["vehicle"]),
            PlannerSettings(**row["planner"]),
            DatasetSettings(),
            ExecutionSettings(),
            (expert_guidance,),
        )
        validation = run_expert_validation(
            scene,
            expert_guidance,
            expert_config,
            row["states"],
            row["controls"],
            row["timestamps"],
            row["y_ref_star"],
        )
        if validation.get("valid") is not True:
            raise ValueError(
                f"Independent safety validation failed for {row['target_id']}: "
                f"{validation.get('reasons')}"
            )
        context, _, _ = context_from_target(
            row, model.architecture.horizon, model.architecture.dt, row["dataset_id"]
        )
        context = replace(context, episode=f"{row['dataset_id']}:{context.episode}")
        result.append(Example(context, guidance["name"], True))
    return result


def evaluate_signature_bank(
    model: TrajectoryFlowModel,
    probes: ProbeBank,
    examples: list[Example],
    batch_size: int,
) -> np.ndarray:
    """Evaluate the same field-effect signature as evaluate_signature, in batches."""
    signatures = np.empty(
        (len(examples), len(probes.states), probes.states[0].size), dtype=np.float64
    )
    model.assert_frozen()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        contexts = [example.context for example in batch]
        guidance = [example.guidance for example in batch]
        for probe_index, (probe, time) in enumerate(zip(probes.states, probes.times, strict=True)):
            x = torch.as_tensor(
                np.repeat(probe[None, :], len(batch), axis=0),
                dtype=model.target_mean.dtype,
                device=model.target_mean.device,
            )
            t = x.new_full((len(batch), 1), float(time))
            with torch.inference_mode():
                conditional = model.drift_batch(x, t, contexts, guidance)
                baseline = model.baseline(x[0], float(time))
            effects = conditional.detach().cpu().numpy().astype(np.float64)
            null_effect = baseline.detach().cpu().numpy().astype(np.float64)
            signatures[start : start + len(batch), probe_index] = effects - null_effect
        model.assert_frozen()
    if not np.isfinite(signatures).all():
        raise ValueError("Model produced nonfinite signatures")
    return signatures


def build_safe_signature_bank(
    dataset_root: Path,
    checkpoint: Path,
    output: Path,
    *,
    count: int = 1000,
    probe_count: int = 256,
    probe_steps: int = 32,
    batch_size: int = 128,
    seed: int = 20261126,
) -> dict:
    """Create the NPZ signature bank and a provenance manifest."""
    dataset_root, checkpoint, output = (
        path.resolve() for path in (dataset_root, checkpoint, output)
    )
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if type(count) is not int or not 1 <= count <= 4096:
        raise ValueError("Reference count must be in [1,4096]")
    if type(probe_count) is not int or not 1 <= probe_count <= 4096:
        raise ValueError("Probe count must be in [1,4096]")
    if type(probe_steps) is not int or not 1 <= probe_steps <= 10000:
        raise ValueError("Probe steps must be in [1,10000]")
    if type(batch_size) is not int or not 1 <= batch_size <= 512:
        raise ValueError("Batch size must be in [1,512]")

    checkpoint_metadata = read_record(checkpoint / "metadata.json")
    shards = verify_dataset_shards(dataset_root, checkpoint_metadata)
    fitted_groups = set(checkpoint_metadata.get("fit_groups", ()))
    if not fitted_groups:
        raise ValueError("Checkpoint has no fitted-group provenance")
    model = load_flow_checkpoint(
        checkpoint, expected_sha256=checkpoint_metadata["weights_sha256"], device="cpu"
    )
    if (model.architecture.track is None or model.architecture.horizon < 2
            or not model.guidance):
        raise ValueError("Checkpoint is not a supported fixed-track trajectory flow")
    if count * probe_count * model.codec.dimension > 64_000_000:
        raise ValueError("Signature bank exceeds the 512 MiB uncompressed size budget")

    rng = np.random.default_rng(seed)
    reference_rows, reference_total = reservoir_sample_targets(
        shards, "reference", probe_count, rng, fitted_groups
    )
    future_rows, future_total = reservoir_sample_targets(
        shards, "future_calibration", 2, rng, fitted_groups
    )
    test_rows, test_total = reservoir_sample_targets(
        shards, "test", count, rng, fitted_groups
    )
    if count * probe_count > 1_000_000:
        raise ValueError("Count times probe count exceeds the one-million signature budget")

    reference_examples = validated_examples_from_targets(reference_rows, model)
    future_examples = validated_examples_from_targets(future_rows, model)
    test_examples = validated_examples_from_targets(test_rows, model)
    groups = {
        "reference": reference_examples,
        "detector_calibration": future_examples[:1],
        "output_calibration": future_examples[1:],
        "test": test_examples,
    }
    adapter = TorchTrajectoryAdapter(model, model.revision, device="cpu")
    probes = run_probe_construction(
        adapter, groups, count=probe_count, steps=probe_steps, seed=seed + 1
    )
    signatures = evaluate_signature_bank(model, probes, test_examples, batch_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        artifact = staging / "safe_signature_bank.npz"
        with tempfile.NamedTemporaryFile(
            dir=staging, prefix=".safe_signature_bank-", suffix=".npz", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(
                temporary,
                signatures=signatures,
                probe_states=probes.states,
                probe_times=probes.times,
                probe_episodes=np.asarray(probes.episodes, dtype="U"),
                episode_ids=np.asarray([row.context.episode for row in test_examples], dtype="U"),
                target_ids=np.asarray(
                    [f"{row['dataset_id']}:{row['target_id']}" for row in test_rows], dtype="U"
                ),
                scene_ids=np.asarray(
                    [f"{row['dataset_id']}:{row['scene_id']}" for row in test_rows], dtype="U"
                ),
                dataset_ids=np.asarray([row["dataset_id"] for row in test_rows], dtype="U"),
                guidance=np.asarray([row.guidance for row in test_examples], dtype="U"),
                compatibility=np.asarray(
                    [row.context.compatibility for row in test_examples], dtype="U"
                ),
            )
            os.replace(temporary, artifact)
        finally:
            temporary.unlink(missing_ok=True)

        expected_manifests = {
            item["dataset_id"]: item["manifest_sha256"]
            for item in checkpoint_metadata["dataset_provenance"]
        }
        manifest = {
            "schema": "safe-trajectory-signature-bank-v1",
            "status": "complete",
            "artifact": artifact.name,
            "artifact_sha256": calculate_file_sha256(artifact),
            "reference_count": len(test_examples),
            "sampled_test_targets": count,
            "available_test_targets": test_total,
            "probe_count": probe_count,
            "probe_steps": probe_steps,
            "probe_source_split": "reference",
            "probe_source_targets": reference_total,
            "sampled_targets_revalidated": len(reference_examples) + len(future_examples) + len(test_examples),
            "safety_label_source": "run_expert_validation recomputed from target states and controls",
            "probe_partition_guard": {
                "future_calibration_targets_available": future_total,
                "sampled_rows_used_only_for_episode_isolation_check": 2,
            },
            "seed": seed,
            "signature": "drift(x_j,t_j,context,guidance) - baseline(x_j,t_j)",
            "model_revision": model.revision,
            "checkpoint_weights_sha256": checkpoint_metadata["weights_sha256"],
            "checkpoint_dataset_id": checkpoint_metadata["dataset_id"],
            "dataset_shards": [
                {
                    "dataset_id": dataset_id,
                    "manifest_sha256": expected_manifests[dataset_id],
                }
                for _, dataset_id in shards
            ],
            "reference_usage": "safe expert references only; not conformal calibration scores",
            "test_usage": (
                "sampled test targets are consumed as reference-bank entries; exclude them "
                "from subsequent held-out test metrics"
            ),
            "bank_index_fields": [
                "episode_ids", "target_ids", "scene_ids", "dataset_ids", "guidance", "compatibility"
            ],
            "signature_array": "signatures[row, probe, latent_coordinate]",
        }
        write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path,
        default=Path(".cache/silverstone-nominal-200k-half-distance"),
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(".cache/trained-silverstone-nominal-200k-half-distance-fm-once"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(".cache/half-distance-safe-signature-bank"),
    )
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--probe-count", type=int, default=256)
    parser.add_argument("--probe-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    manifest = build_safe_signature_bank(
        args.dataset_root,
        args.checkpoint,
        args.output,
        count=args.count,
        probe_count=args.probe_count,
        probe_steps=args.probe_steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
