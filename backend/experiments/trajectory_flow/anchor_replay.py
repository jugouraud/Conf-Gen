"""H1: replay only retained paired seeds into a resumable signature sidecar."""

import argparse
import json
import platform
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.trajectory_flow.anchor_data import (
    context_from_scene,
    iter_records,
)
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import dataset_lock, publish_record, read_record
from backend.src.trajectory_flow.train import load_flow_checkpoint
from backend.src.trajectory_flow.trajectory_signatures import (
    run_signature_sampling,
    signature_nodes,
)

BATCH_SIZE = 64
REPLAY_ATOL_M = 1e-6


def _files(pairs: Path, config: Path, sha256: str):
    summary, plan = (read_record(pairs / name) for name in ("summary.json", "plan.json"))
    if (summary["schema"] != "challenging-paired-development-v1"
            or summary["role"] != "detection_repair_development" or summary["status"] != "complete"
            or plan["schema"] != "challenging-paired-plan-v1"
            or summary["plan_sha256"] != calculate_file_sha256(pairs / "plan.json")
            or summary["pairs_sha256"] != calculate_file_sha256(pairs / "pairs.jsonl")
            or summary["completed_pairs"] != plan["target_pairs"]
            or not 1 <= summary["completed_pairs"] <= 10_000
            or plan["checkpoint_sha256"] != sha256
            or plan["training_config_sha256"] != calculate_file_sha256(config)
            or plan["solver"] not in {"euler", "heun"}):
        raise ValueError("Replay needs the completed matched pairs and their original checkpoint/config")
    return summary, plan


def _batch_path(output, index):
    return output / f"batch-{index:05d}.json"


def _member_ids(rows):
    return [[row[role]["sample_id"] for role in ("valid", "failed")] for row in rows]


def _validate_batch(record, plan_hash, ids, shape):
    values = np.asarray(record["signatures"], dtype=np.float64)
    states = np.asarray(record["latent_states"], dtype=np.float64)
    errors = np.asarray(record["max_absolute_path_error_m"], dtype=np.float64)
    if (record["plan_sha256"] != plan_hash or record["member_ids"] != ids
            or values.shape != (len(ids), 2, *shape) or not np.isfinite(values).all()
            or states.shape != values.shape or not np.isfinite(states).all()
            or errors.shape != (len(ids), 2) or not np.isfinite(errors).all()
            or np.any(errors < 0) or np.any(errors > REPLAY_ATOL_M)):
        raise ValueError("Invalid replay batch, signature or path verification")
    return values


def replay_pair(model, config, row: dict, *, steps: int, solver: str, count: int):
    """No seed search or relabeling: reconstruct precisely the two selected members."""
    scene = Scene.from_record(row["observation"])
    if (scene.group_id != row["group_id"] or scene.scene_id != row["scene_id"]
            or row["valid"]["seed"] == row["failed"]["seed"]
            or row["sampling_policy"] != "adaptive_nominal"
            or scene.track is None or asdict(scene.track) != model.architecture.track):
        raise ValueError("Invalid matched replay pair")
    context = context_from_scene(scene, config)
    guidance = row["guidance"]["name"]
    if dict(model.guidance[guidance]) != {k: row["guidance"][k] for k in ("side", "speed_scale", "obstacle_index")}:
        raise ValueError("Replay guidance differs from frozen model")
    values, states, errors = [], [], []
    for role, label in (("valid", "safe"), ("failed", "unsafe")):
        member = row[role]
        if (member["role"] != role or member["label"] != label
                or member["validation"]["valid"] is not (label == "safe")
                or type(member["seed"]) is not int or not 0 <= member["seed"] < 2**32):
            raise ValueError("Invalid saved pair member")
        result = run_signature_sampling(model, context, guidance, seed=member["seed"],
                                        steps=steps, solver=solver, count=count)
        saved = np.asarray(member["generated_trajectory"], dtype=np.float64)
        actual = result.sample.reference
        if saved.shape != actual.shape or not np.isfinite(saved).all():
            raise ValueError("Invalid saved trajectory")
        error = float(np.max(np.abs(actual - saved)))
        if not np.isfinite(error) or error > REPLAY_ATOL_M:
            raise ValueError(f"Replay differs for {member['sample_id']}: {error:.9g} m; "
                             "use the original CPU/runtime/thread settings")
        values.append(result.signature)
        states.append(result.states)
        errors.append(error)
    return values, states, errors


def iter_replayed_pairs(cache: Path, *, pairs_sha256: str, pair_plan_sha256: str,
                        checkpoint_sha256: str, model_revision: str, steps: int,
                        solver: str, count: int, pair_count: int, dimension: int, threads: int):
    """Read complete cache in frozen pair-file order, checking every batch hash."""
    plan_path = cache / "plan.json"
    plan, summary = read_record(plan_path), read_record(cache / "summary.json")
    shape = (count, dimension)
    expected = {"schema": "trajectory-signature-replay-v1", "pairs_sha256": pairs_sha256,
                "pair_plan_sha256": pair_plan_sha256, "checkpoint_sha256": checkpoint_sha256,
                "model_revision": model_revision, "steps": steps, "solver": solver,
                "nodes": list(signature_nodes(steps, count)), "shape": list(shape),
                "pair_count": pair_count, "path_atol_m": REPLAY_ATOL_M,
                "batch_size": BATCH_SIZE, "device": "cpu", "threads": threads,
                "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                "python_version": platform.python_version(),
                "implementation": calculate_source_fingerprints([
                    "backend/src/trajectory_flow/sample.py", "backend/src/trajectory_flow/trajectory_signatures.py",
                    "backend/experiments/trajectory_flow/anchor_replay.py", "backend/experiments/trajectory_flow/anchor_data.py",
                ])}
    plan_hash = calculate_file_sha256(plan_path)
    if (any(plan.get(k) != v for k, v in expected.items()) or summary.get("status") != "complete"
            or summary.get("plan_sha256") != plan_hash or summary.get("completed_pairs") != pair_count
            or len(summary["batch_sha256"]) != (pair_count + BATCH_SIZE - 1) // BATCH_SIZE):
        raise ValueError("Replay cache does not match the frozen reference inputs")
    for index, checksum in enumerate(summary["batch_sha256"]):
        path = _batch_path(cache, index)
        if calculate_file_sha256(path) != checksum:
            raise ValueError("Replay batch checksum changed")
        batch = read_record(path)
        ids = batch["member_ids"]
        if len(ids) != min(BATCH_SIZE, pair_count - index * BATCH_SIZE):
            raise ValueError("Replay batch row count changed")
        values = _validate_batch(batch, plan_hash, ids, shape)
        yield from zip(ids, values, strict=True)


def run_anchor_replay(pairs: Path, checkpoint: Path, config_path: Path, output: Path, *,
                      trusted_sha256: str, count: int = 9, threads: int = 4,
                      resume: bool = False) -> dict:
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("Invalid replay thread budget")
    output = output.resolve()
    for source in (pairs, checkpoint, config_path):
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Replay cache must be separate from original artifacts")
    summary, source_plan = _files(pairs, config_path, trusted_sha256)
    steps, solver = source_plan["steps"], source_plan["solver"]
    nodes = signature_nodes(steps, count)
    config, _ = read_configuration(config_path)
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        model = load_flow_checkpoint(checkpoint, expected_sha256=trusted_sha256, device="cpu")
        if model.revision != source_plan["model_revision"]:
            raise ValueError("Replay model revision changed")
        shape = (count, model.codec.dimension)
        pair_count = summary["completed_pairs"]
        if pair_count * np.prod(shape) > 32_000_000:
            raise ValueError("Replay signature budget exceeded")
        plan = {"schema": "trajectory-signature-replay-v1", "pairs_sha256": summary["pairs_sha256"],
                "pair_plan_sha256": summary["plan_sha256"], "checkpoint_sha256": trusted_sha256,
                "model_revision": model.revision, "steps": steps, "solver": solver,
                "nodes": list(nodes), "shape": list(shape), "pair_count": pair_count,
                "path_atol_m": REPLAY_ATOL_M, "batch_size": BATCH_SIZE, "device": "cpu",
                "threads": threads, "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                "python_version": platform.python_version(),
                "implementation": calculate_source_fingerprints([
                    "backend/src/trajectory_flow/sample.py", "backend/src/trajectory_flow/trajectory_signatures.py",
                    "backend/experiments/trajectory_flow/anchor_replay.py", "backend/experiments/trajectory_flow/anchor_data.py",
                ])}
        with dataset_lock(output):
            plan_path = output / "plan.json"
            if plan_path.exists():
                if not resume or read_record(plan_path) != plan:
                    raise ValueError("Replay cache differs or --resume was not supplied")
            elif resume or any(p.name != ".writer.lock" for p in output.iterdir()):
                raise ValueError("New replay cache must be empty; resume needs an existing plan")
            else:
                publish_record(plan_path, plan)
            plan_hash = calculate_file_sha256(plan_path)
            # A completed cache is immutable, including during a resumed invocation.
            previous = read_record(output / "summary.json") if (output / "summary.json").exists() else None
            if previous is not None and (previous.get("status") != "complete"
                    or previous.get("plan_sha256") != plan_hash
                    or previous.get("completed_pairs") != pair_count
                    or len(previous["batch_sha256"]) != (pair_count + BATCH_SIZE - 1) // BATCH_SIZE):
                raise ValueError("Completed replay receipt changed")
            hashes, completed, maximum_error = [], 0, 0.0
            rows = iter(iter_records(pairs / "pairs.jsonl"))
            with tqdm(total=pair_count, desc="Replaying retained pairs", unit="pair") as progress:
                for index in range((pair_count + BATCH_SIZE - 1) // BATCH_SIZE):
                    batch = list(islice(rows, BATCH_SIZE))
                    if len(batch) != min(BATCH_SIZE, pair_count - completed):
                        raise ValueError("Pair file count differs from receipt")
                    ids, target = _member_ids(batch), _batch_path(output, index)
                    if previous is not None and (not target.is_file() or
                            calculate_file_sha256(target) != previous["batch_sha256"][index]):
                        raise ValueError("Completed replay batch changed")
                    if target.exists():
                        record = read_record(target)
                        _validate_batch(record, plan_hash, ids, shape)
                    else:
                        results = [replay_pair(model, config, row, steps=steps, solver=solver, count=count)
                                   for row in batch]
                        values, states, errors = zip(*results, strict=True)
                        record = {"plan_sha256": plan_hash, "member_ids": ids, "signatures": values,
                                  "latent_states": states,
                                  "max_absolute_path_error_m": errors}
                        _validate_batch(record, plan_hash, ids, shape)
                        publish_record(target, record)
                    hashes.append(calculate_file_sha256(target))
                    maximum_error = max(maximum_error, float(np.max(record["max_absolute_path_error_m"])))
                    completed += len(batch)
                    progress.update(len(batch))
            if next(rows, None) is not None or calculate_file_sha256(pairs / "pairs.jsonl") != summary["pairs_sha256"]:
                raise ValueError("Pair file changed during replay")
            result = {"status": "complete", "plan_sha256": plan_hash, "completed_pairs": completed,
                      "batch_sha256": hashes, "max_absolute_path_error_m": maximum_error}
            publish_record(output / "summary.json", result)
            return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("safe_training_200k.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signature-count", type=int, default=9)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run_anchor_replay(args.pairs, args.checkpoint, args.config, args.output,
                                       trusted_sha256=args.sha256, count=args.signature_count,
                                       threads=args.threads, resume=args.resume), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
