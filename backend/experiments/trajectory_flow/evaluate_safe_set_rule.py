"""Test the frozen safe-set rule on new, disjoint expert test trajectories."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from backend.experiments.trajectory_flow.build_safe_signature_bank import (
    evaluate_signature_bank,
    reservoir_sample_targets,
    validated_examples_from_targets,
    verify_dataset_shards,
)
from backend.experiments.trajectory_flow.calibrate_safe_set_rule import (
    load_safe_set_rule,
)
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.expert.storage import read_record
from backend.src.trajectory_flow.train import load_flow_checkpoint


def evaluate_safe_set_rule(
    dataset_root: Path,
    checkpoint: Path,
    bank_directory: Path,
    rule_path: Path,
    output: Path,
    *,
    count: int = 500,
    seed: int = 20261128,
    batch_size: int = 128,
) -> dict:
    """Evaluate one fixed rule on held-out safe targets excluded from its bank."""
    dataset_root, checkpoint, bank_directory, rule_path, output = (
        path.resolve()
        for path in (dataset_root, checkpoint, bank_directory, rule_path, output)
    )
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if type(count) is not int or not 1 <= count <= 4096:
        raise ValueError("Evaluation count must be in [1,4096]")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if type(batch_size) is not int or not 1 <= batch_size <= 512:
        raise ValueError("Batch size must be in [1,512]")

    rule, rule_metadata = load_safe_set_rule(rule_path, bank_directory)
    checkpoint_metadata = read_record(checkpoint / "metadata.json")
    if checkpoint_metadata.get("weights_sha256") != rule_metadata.get(
        "checkpoint_weights_sha256"
    ):
        raise ValueError("Checkpoint weights differ from the calibrated rule")
    model = load_flow_checkpoint(
        checkpoint,
        expected_sha256=checkpoint_metadata["weights_sha256"],
        device="cpu",
    )
    if model.revision != rule_metadata["model_revision"]:
        raise ValueError("Checkpoint revision differs from the calibrated rule")
    shards = verify_dataset_shards(dataset_root, checkpoint_metadata)

    bank_manifest = read_record(bank_directory / "manifest.json")
    with np.load(bank_directory / bank_manifest["artifact"], allow_pickle=False) as archive:
        bank_episodes = set(archive["episode_ids"].astype(str).tolist())
    rng = np.random.default_rng(seed)
    rows, available = reservoir_sample_targets(
        shards,
        "test",
        count,
        rng,
        set(checkpoint_metadata.get("fit_groups", ()))
        | set(checkpoint_metadata.get("validation_groups", ())),
        excluded_groups=bank_episodes,
    )
    examples = validated_examples_from_targets(rows, model)
    episode_ids = [example.context.episode for example in examples]
    if len(set(episode_ids)) != count or set(episode_ids) & bank_episodes:
        raise ValueError("Evaluation episodes are duplicated or overlap the rule bank")

    signatures = evaluate_signature_bank(model, rule.probes, examples, batch_size)
    scores = np.asarray(
        [rule.score_signature(signature) for signature in signatures], dtype=np.float64
    )
    if not np.isfinite(scores).all():
        raise ValueError("Safe-set evaluation produced a nonfinite score")
    accepted = scores <= rule.threshold
    safe_acceptance = float(accepted.mean())

    report = {
        "schema": "safe-trajectory-set-rule-evaluation-v1",
        "status": "complete",
        "dataset_id": checkpoint_metadata["dataset_id"],
        "dataset_shards": len(shards),
        "checkpoint_weights_sha256": checkpoint_metadata["weights_sha256"],
        "model_revision": model.revision,
        "rule_sha256": calculate_file_sha256(rule_path),
        "bank_sha256": rule_metadata["parent_bank_sha256"],
        "split": "test",
        "bank_episodes_excluded": len(bank_episodes),
        "available_disjoint_test_targets": available,
        "evaluated_count": count,
        "seed": seed,
        "revalidated_safe_targets": count,
        "threshold": rule.threshold,
        "alpha": rule_metadata["alpha"],
        "safe_acceptance_fraction": safe_acceptance,
        "safe_outside_set_fraction": float(1 - safe_acceptance),
        "score_statistics": {
            "minimum": float(scores.min()),
            "median": float(np.median(scores)),
            "p95": float(np.quantile(scores, 0.95)),
            "maximum": float(scores.max()),
        },
        "scope": (
            "Empirical acceptance on new safe expert-reference trajectories from the same "
            "test split. This is not an unsafe-input recall estimate or deployed-policy guarantee."
        ),
        "decisions": [
            {
                "episode_id": episode_ids[index],
                "target_id": f"{rows[index]['dataset_id']}:{rows[index]['target_id']}",
                "score": float(scores[index]),
                "accepted_as_safe": bool(accepted[index]),
            }
            for index in range(count)
        ],
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        signature_path = staging / "signatures.npz"
        with tempfile.NamedTemporaryFile(
            dir=staging, prefix=".signatures-", suffix=".npz", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(
                temporary,
                signatures=signatures,
                episode_ids=np.asarray(episode_ids, dtype="U"),
                target_ids=np.asarray(
                    [f"{row['dataset_id']}:{row['target_id']}" for row in rows], dtype="U"
                ),
                scores=scores,
                accepted_as_safe=accepted,
            )
            os.replace(temporary, signature_path)
        finally:
            temporary.unlink(missing_ok=True)
        report["signature_artifact"] = signature_path.name
        report["signature_artifact_sha256"] = calculate_file_sha256(signature_path)
        write_json(staging / "report.json", report)
        os.replace(staging, output)
        return report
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
        "--bank", type=Path,
        default=Path(".cache/half-distance-safe-signature-bank"),
    )
    parser.add_argument(
        "--rule", type=Path,
        default=Path(".cache/half-distance-safe-set-rule/rule.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(".cache/half-distance-safe-set-rule-evaluation-500"),
    )
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    report = evaluate_safe_set_rule(
        args.dataset_root,
        args.checkpoint,
        args.bank,
        args.rule,
        args.output,
        count=args.count,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print(
        f"Safe-set acceptance={report['safe_acceptance_fraction']:.3f}; "
        f"n={report['evaluated_count']}; outside={report['safe_outside_set_fraction']:.3f}; "
        f"threshold={report['threshold']:.8g}"
    )


if __name__ == "__main__":
    main()
