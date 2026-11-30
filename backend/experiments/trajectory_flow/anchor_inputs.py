"""H1: freeze matched development references and independent suite provenance."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.trajectory_flow.anchor_data import (
    iter_records,
    physical_fingerprint,
)
from backend.experiments.trajectory_flow.anchor_replay import iter_replayed_pairs
from backend.experiments.trajectory_flow.obstacle_free_safe_bank import (
    _batch_path,
    _read_batch,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import ProbeBank
from backend.src.expert.storage import publish_record, read_record
from backend.src.expert.track import TrackSpec
from backend.src.trajectory_flow.adaptive_anchors import AnchorBank, build_anchor_bank
from backend.src.trajectory_flow.train import load_flow_checkpoint
from backend.src.trajectory_flow.trajectory_signatures import signature_nodes

FEATURES = ("trajectory_signature", "trajectory_drift_effect", "probe_signature")


@dataclass(frozen=True)
class AnchorInputs:
    bank: AnchorBank
    model: object
    config: object
    probes: ProbeBank
    feature: str
    suite: Path
    suite_hashes: dict[str, str]
    suite_counts: dict[str, int]
    sampling_seed: int
    reference_physical_ids: frozenset[str]
    solver: str
    steps: int
    signature_count: int


def _read_reference_pairs(path, feature, shape, count, replay=None):
    if type(count) is not int or not 1 <= count <= 10_000 or np.prod(shape) * count > 32_000_000:
        raise ValueError("Reference count or signature memory budget exceeded")
    safe, unsafe = np.empty((count, *shape)), np.empty((count, *shape))
    safe_ids, unsafe_ids, groups, physical_ids = [], [], set(), set()
    for index, row in enumerate(iter_records(path)):
        if index >= count:
            raise ValueError("Pair count exceeds completion receipt")
        group = (row["scenario_dataset_id"], row["group_id"])
        physical = physical_fingerprint(row["observation"])
        if group in groups or physical in physical_ids:
            raise ValueError("Reference groups/physical scenarios must be unique")
        groups.add(group)
        physical_ids.add(physical)
        if (row["sampling_policy"] != "adaptive_nominal"
                or row["valid"]["seed"] == row["failed"]["seed"]):
            raise ValueError("Expected a matched valid/failed seed pair")
        replay_values = None
        if replay is not None:
            replay_ids, replay_values = next(replay)
            if replay_ids != [row[role]["sample_id"] for role in ("valid", "failed")]:
                raise ValueError("Replay member IDs differ from original pair order")
        for member_index, (role, label, matrix, ids) in enumerate((("valid", "safe", safe, safe_ids),
                                        ("failed", "unsafe", unsafe, unsafe_ids))):
            member = row[role]
            if (member["label"] != label or member["validation"]["valid"] is not (label == "safe")
                    or member["role"] != role):
                raise ValueError("Pair physical label or role mismatch")
            value = np.asarray(replay_values[member_index] if replay_values is not None
                               else row[feature] if feature == "probe_signature"
                               else [member[feature]], dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Pair signature shape or values changed")
            matrix[index] = value
            ids.append(member["sample_id"])
    if len(safe_ids) != count or (replay is not None and next(replay, None) is not None):
        raise ValueError("Incomplete reference pair artifact")
    return safe, unsafe, tuple(safe_ids), tuple(unsafe_ids), frozenset(physical_ids)


def _read_nominal_safe(path, shape, paired_physical, *, config_hash, checkpoint_sha256,
                       model_revision, steps, solver, nodes):
    summary, plan = (read_record(path / name) for name in ("summary.json", "plan.json"))
    plan_sha = calculate_file_sha256(path / "plan.json")
    count = summary.get("accepted_count")
    if (summary.get("schema") != "obstacle-free-safe-bank-v1" or summary.get("status") != "complete"
            or summary.get("role") != "detection_repair_development"
            or summary.get("feature") != "trajectory_signature" or summary.get("plan_sha256") != plan_sha
            or plan.get("schema") != "obstacle-free-safe-bank-plan-v1"
            or plan.get("config_sha256") != config_hash or plan.get("checkpoint_sha256") != checkpoint_sha256
            or plan.get("model_revision") != model_revision or plan.get("steps") != steps
            or plan.get("solver") != solver or plan.get("signature_nodes") != list(nodes)
            or plan.get("signature_shape") != list(shape) or type(count) is not int
            or not 1 <= count <= 10_000 or count != summary.get("target")
            or count != plan.get("target") or type(plan.get("batch_size")) is not int
            or type(plan.get("arc_bins")) is not int or not 1 <= plan["arc_bins"] <= 100
            or type(summary.get("batch_count")) is not int
            or not 1 <= summary["batch_count"] <= 200_000):
        raise ValueError("Nominal safe-bank provenance or completion differs")
    values = np.empty((count, *shape))
    ids, seen_ids, physical_ids = [], set(), set(paired_physical)
    bins = np.zeros(plan["arc_bins"], dtype=int)
    start = 0
    for number in range(summary["batch_count"]):
        size = min(plan["batch_size"], plan["max_candidates"] - start)
        if size <= 0:
            raise ValueError("Nominal safe-bank batch count exceeds candidate budget")
        batch = _batch_path(path, number)
        _, counts = _read_batch(batch, plan_sha, start, size, plan["arc_bins"])
        bins += [counts[i] for i in range(plan["arc_bins"])]
        for row in iter_records(batch / "samples.jsonl"):
            physical = physical_fingerprint(row["observation"])
            if (row.get("sampling_policy") != "single_seed_nominal" or row.get("guidance") != "nominal"
                    or row.get("physical_fingerprint") != physical or physical in physical_ids
                    or row["sample_id"] in seen_ids):
                raise ValueError("Nominal safe anchor identity or physical scenario differs")
            value = np.asarray(row["signature"], dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all() or len(ids) >= count:
                raise ValueError("Nominal safe signature shape, count or values differ")
            values[len(ids)] = value
            ids.append(row["sample_id"])
            seen_ids.add(row["sample_id"])
            physical_ids.add(physical)
        start += size
    if (len(ids) != count or start != summary["candidate_count"]
            or bins.tolist() != [summary["arc_bin_counts"][str(i)] for i in range(plan["arc_bins"])]):
        raise ValueError("Nominal safe-bank totals differ from completion receipt")
    return values, tuple(ids), frozenset(physical_ids)


def run_anchor_inputs(
    pairs: Path, suite: Path, checkpoint: Path, config_path: Path, pair_config_path: Path,
    output: Path, *, trusted_sha256: str, feature: str, k: int, method: str,
    rcond: float, device: str, replay_cache: Path | None = None, signature_count: int = 9,
    nominal_safe: Path | None = None,
) -> AnchorInputs:
    if feature not in FEATURES:
        raise ValueError("Unknown signature representation")
    summary, plan = (read_record(pairs / name) for name in ("summary.json", "plan.json"))
    pair_path, probe_path = pairs / "pairs.jsonl", pairs / "probes.npz"
    config_hash = calculate_file_sha256(config_path)
    pair_config_hash = calculate_file_sha256(pair_config_path)
    if (summary["schema"] != "challenging-paired-development-v1"
            or summary["status"] != "complete" or summary["role"] != "detection_repair_development"
            or plan["schema"] != "challenging-paired-plan-v1"
            or summary["plan_sha256"] != calculate_file_sha256(pairs / "plan.json")
            or summary["pairs_sha256"] != calculate_file_sha256(pair_path)
            or summary["probes_sha256"] != calculate_file_sha256(probe_path)
            or plan["checkpoint_sha256"] != trusted_sha256
            or plan["training_config_sha256"] != config_hash
            or plan["config_sha256"] != pair_config_hash
            or summary["completed_pairs"] != plan["target_pairs"]
            or plan["solver"] not in {"euler", "heun"}
            or type(plan["steps"]) is not int or not 1 <= plan["steps"] <= 256):
        raise ValueError("Development pair provenance, configuration or checkpoint differs")
    suite_summary = read_record(suite / "summary.json")
    if (suite_summary["schema"] != "trajectory-flow-scenario-suite-v1"
            or suite_summary["config_sha256"] != config_hash
            or suite_summary["cross_role_duplicate_physical_scenarios"] != 0):
        raise ValueError("Independent scenario suite has incompatible provenance")
    config, settings = read_configuration(config_path)
    pair_config, _ = read_configuration(pair_config_path)
    roles = ("development", "calibration", "final_test")
    suite_seeds = [suite_summary["roles"][role]["seed"] for role in roles]
    suite_counts = {role: suite_summary["roles"][role]["validated_scenarios"] for role in roles}
    if any(type(n) is not int or not 1 <= n <= 20_000
           for role, n in suite_counts.items() if role != "development"):
        raise ValueError("Independent calibration/test cohort exceeds row budget")
    nominal_plan = read_record(nominal_safe / "plan.json") if nominal_safe is not None else None
    all_seeds = suite_seeds + [config.dataset.seed, pair_config.dataset.seed, plan["probe_seed"]]
    if nominal_plan is not None:
        all_seeds += [nominal_plan["scene_seed"], nominal_plan["sampling_seed"]]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("Scenario streams overlap training, reference or probe seeds")
    model = load_flow_checkpoint(checkpoint, expected_sha256=trusted_sha256, device=device)
    metadata = read_record(checkpoint / "metadata.json")
    if (model.revision != plan["model_revision"] or metadata["dataset_id"] != plan["training_dataset_id"]
            or metadata["dataset_id"] in summary["scenario_dataset_ids"]
            or model.architecture.track != asdict(TrackSpec(**settings["track"]))
            or model.architecture.horizon != config.planner.horizon
            or not np.isclose(model.architecture.dt, config.planner.dt, atol=1e-12, rtol=0)
            or any(dict(model.guidance[g.name]) != {"side": g.side, "speed_scale": g.speed_scale,
                                                    "obstacle_index": g.obstacle_index}
                   for g in config.guidance)):
        raise ValueError("Model revision or physical/guidance contract changed")
    with np.load(probe_path, allow_pickle=False) as archive:
        probes = ProbeBank(archive["states"], archive["times"],
                           tuple(archive["episodes"].astype(str).tolist()), model.revision)
    if probes.states.shape != (plan["probe_count"], model.codec.dimension):
        raise ValueError("Probe geometry differs from paired extraction")
    replay = None
    if feature == "trajectory_signature":
        if replay_cache is None:
            raise ValueError("Multi-time signatures require --replay-cache; run anchor_replay first")
        # Keep reference replay and independent query sampling on the same CPU device.
        if device != "cpu":
            raise ValueError("Multi-time comparison requires CPU to match the replay cache")
        shape = (signature_count, model.codec.dimension)
        nodes = signature_nodes(plan["steps"], signature_count)
        replay = iter_replayed_pairs(replay_cache, pairs_sha256=summary["pairs_sha256"],
                    pair_plan_sha256=summary["plan_sha256"], checkpoint_sha256=trusted_sha256,
                    model_revision=model.revision, steps=plan["steps"], solver=plan["solver"],
                    count=signature_count, pair_count=summary["completed_pairs"], dimension=model.codec.dimension,
                    threads=torch.get_num_threads())
    else:
        if replay_cache is not None:
            raise ValueError("Replay cache is only used for trajectory_signature")
        shape = (1, model.codec.dimension) if feature == "trajectory_drift_effect" else probes.states.shape
        nodes = None
    safe, unsafe, safe_ids, unsafe_ids, physical = _read_reference_pairs(
        pair_path, feature, shape, summary["completed_pairs"], replay,
    )
    if calculate_file_sha256(pair_path) != summary["pairs_sha256"]:
        raise ValueError("Reference pairs changed during loading")
    extra_safe, extra_ids = None, ()
    if nominal_safe is not None:
        if feature != "trajectory_signature":
            raise ValueError("Nominal safe bank requires trajectory_signature feature")
        extra_safe, extra_ids, physical = _read_nominal_safe(
            nominal_safe, shape, physical, config_hash=config_hash, checkpoint_sha256=trusted_sha256,
            model_revision=model.revision, steps=plan["steps"], solver=plan["solver"], nodes=nodes,
        )
    bank = build_anchor_bank(safe, unsafe, safe_ids, unsafe_ids, k=k, method=method, rcond=rcond,
                             extra_safe=extra_safe, extra_safe_ids=extra_ids)
    leace = bank.eraser
    publish_record(output / "reference.json", {
        "schema": "trajectory-adaptive-reference-v1", "feature": feature, "shape": shape,
        "pair_count": len(safe), "safe_anchor_count": len(bank.safe),
        "unsafe_anchor_count": len(bank.unsafe), "unpaired_nominal_safe_count": len(extra_ids),
        "safe_ids": bank.safe_ids, "unsafe_ids": unsafe_ids,
        "method": method, "k": k, "model_revision": model.revision,
        "checkpoint_sha256": trusted_sha256, "checkpoint_metadata_sha256": calculate_file_sha256(checkpoint / "metadata.json"),
        "pairs_sha256": summary["pairs_sha256"], "pair_plan_sha256": summary["plan_sha256"],
        "probes_sha256": summary["probes_sha256"], "suite_summary_sha256": calculate_file_sha256(suite / "summary.json"),
        "config_sha256": config_hash, "pair_config_sha256": pair_config_hash,
        "solver": plan["solver"], "steps": plan["steps"], "scenario_seeds": suite_seeds,
        "signature_nodes": nodes, "signature_times": None if nodes is None else [i / plan["steps"] for i in nodes],
        "replay_summary_sha256": None if replay_cache is None else calculate_file_sha256(replay_cache / "summary.json"),
        "nominal_safe_plan_sha256": None if nominal_safe is None else calculate_file_sha256(nominal_safe / "plan.json"),
        "nominal_safe_summary_sha256": None if nominal_safe is None else calculate_file_sha256(nominal_safe / "summary.json"),
        "leace": {"mean": leace.mean, "delta": leace.delta, "dual": leace.dual,
                  "retained_covariance_rank": leace.covariance_rank if np.any(leace.delta) else None,
                  "rcond": rcond, "identity": not np.any(leace.delta)},
        "identical_pair_signatures": int(np.all(safe == unsafe, axis=(1, 2)).sum()),
        "distance": "FP64 Euclidean retrieval; original Frobenius/sqrt(J) scoring",
        "tie_break": "paired rows in frozen pairs.jsonl, then nominal batch order", "reference_role": "development_only",
    })
    return AnchorInputs(bank, model, config, probes, feature, suite, suite_summary["artifacts"],
                        suite_counts, plan["sampling_seed"], physical, plan["solver"], plan["steps"], signature_count)
