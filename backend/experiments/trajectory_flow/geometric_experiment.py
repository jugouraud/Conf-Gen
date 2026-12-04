"""Calibrate and evaluate the frozen geometric bank; never fit on final test."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from backend.experiments.trajectory_flow.geometric_bank import CONFIG, load_model, source_fingerprints
from backend.experiments.trajectory_flow.geometric_calibration import run_geometric_calibration
from backend.experiments.trajectory_flow.geometric_detection import GeometricBank
from backend.experiments.trajectory_flow.geometric_evaluation import run_geometric_evaluation
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints
from backend.src.expert.storage import publish_record, read_record


def _retained_counts(receipt: dict, *, allow_incomplete_bank: bool) -> dict[str, int]:
    count = receipt["count"]
    if type(count) is not int or not 100 <= count <= 10_000 or count % 10:
        raise ValueError("Invalid requested bank count")
    quotas = {"absent:nominal": count // 5, "nonblocking:nominal": count // 5,
              "blocking:left": 3 * count // 10, "blocking:right": 3 * count // 10}
    retained = receipt["retained_by_group"]
    if (receipt["quotas"] != quotas or not isinstance(retained, dict)
            or retained.keys() != quotas.keys()
            or any(type(n) is not int or not 1 <= n <= quotas[key]
                   for key, n in retained.items())
            or receipt["shortfall_by_group"] != {key: quota - retained[key]
                                                 for key, quota in quotas.items()}):
        raise ValueError("Invalid retained bank quotas or missing group")
    expected_status = "complete" if retained == quotas else "insufficient_bank"
    if receipt["status"] != expected_status:
        raise ValueError("Bank status differs from retained quotas")
    if expected_status == "insufficient_bank" and not allow_incomplete_bank:
        raise ValueError("Incomplete bank; use --allow-incomplete-bank for a pilot experiment")
    return retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--allow-incomplete-bank", action="store_true",
                        help="Allow quota shortfalls for a pilot; all four groups must be present")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-count", type=int, default=4096)
    parser.add_argument("--test-count", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261240)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--lambda-intervals", type=int, default=10)
    args = parser.parse_args()
    output = args.output.resolve()
    if (output.exists() or not 1 <= args.lambda_intervals <= 20
            or not 100 <= args.calibration_count <= 20_000 or not 100 <= args.test_count <= 20_000
            or any(output == p.resolve() or output in p.resolve().parents or p.resolve() in output.parents
                   for p in (args.bank, args.checkpoint, args.config))):
        raise ValueError("Invalid output or bounded evaluation settings")
    receipt = read_record(args.bank / "summary.json")
    if (receipt["schema"] != "trajectory-geometric-bank-v2" or receipt["role"] != "development"
            or receipt["checkpoint_sha256"] != args.sha256
            or receipt["config_sha256"] != calculate_file_sha256(args.config)
            or receipt["implementation"] != source_fingerprints()
            or receipt["geometry_weights"] != [.7, .3]
            or receipt["bank_sha256"] != calculate_file_sha256(args.bank / "bank.jsonl")
            or receipt["fingerprints_sha256"] != calculate_file_sha256(args.bank / "fingerprints.json")):
        raise ValueError("Frozen geometry bank receipt differs")
    retained = _retained_counts(receipt, allow_incomplete_bank=args.allow_incomplete_bank)
    if not 0 <= args.seed < 2**32 - 20 or abs(args.seed - receipt["seed"]) < 15:
        raise ValueError("Use disjoint development/calibration/test seed streams")
    torch.set_num_threads(receipt["threads"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=receipt["threads"]), tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "experiment"
        staging.mkdir()
        config, settings, model = load_model(args.config, args.checkpoint, args.sha256)
        if model.revision != receipt["revision"]:
            raise ValueError("Model revision differs")
        bank = GeometricBank.load(args.bank / "bank.jsonl", config, model, args.k, receipt["signature_count"],
                                  receipt["geometry_scales"])
        fingerprints = read_record(args.bank / "fingerprints.json")
        seen = set(fingerprints)
        if len(seen) != len(fingerprints) or len(seen) != receipt["pool_count"] + receipt["coverage_count"]:
            raise ValueError("Bank context manifest differs")
        if (len(bank.rows) != sum(retained.values())
                or {":".join(key): len(group[0]) for key, group in bank.groups.items()} != retained):
            raise ValueError("Retained bank size differs from receipt")
        sampling = {"steps": receipt["steps"], "solver": receipt["solver"], "count": receipt["signature_count"]}
        cutoffs = run_geometric_calibration(config, settings, model, bank, seen,
                   count=args.calibration_count, seed=args.seed, sampling=sampling)
        publish_record(staging / "calibration.json", cutoffs)
        counts = run_geometric_evaluation(config, settings, model, bank, seen,
                   staging / "test.jsonl", cutoffs=cutoffs, count=args.test_count,
                   seed=args.seed + 5, sampling=sampling, intervals=args.lambda_intervals)
        model.assert_frozen()
        report = {"schema": "trajectory-geometric-experiment-v2", "status": "complete",
                  "bank_sha256": receipt["bank_sha256"], "checkpoint_sha256": args.sha256,
                  "bank_status": receipt["status"], "allow_incomplete_bank": args.allow_incomplete_bank,
                  "bank_quotas": receipt["quotas"], "bank_retained_by_group": retained,
                  "config_sha256": receipt["config_sha256"], "k": args.k,
                  "geometry_scales": receipt["geometry_scales"], "geometry_weights": receipt["geometry_weights"],
                  "sampling": sampling, "calibration_seed": args.seed, "test_seed": args.seed + 5,
                  "calibration_count": args.calibration_count, "test_count": args.test_count,
                  "lambda_intervals": args.lambda_intervals, "counts": counts,
                  "implementation": {**receipt["implementation"], **calculate_source_fingerprints([
                      "backend/experiments/trajectory_flow/geometric_detection.py",
                      "backend/experiments/trajectory_flow/geometric_calibration.py",
                      "backend/experiments/trajectory_flow/geometric_evaluation.py",
                      "backend/experiments/trajectory_flow/geometric_repair.py",
                      "backend/experiments/trajectory_flow/geometric_experiment.py",
                      "backend/src/trajectory_flow/geometric_steering.py",
                      "backend/src/detection/calibration.py"])},
                  "calibration_sha256": calculate_file_sha256(staging / "calibration.json"),
                  "test_sha256": calculate_file_sha256(staging / "test.jsonl"),
                  "not_a_safety_certificate": True}
        publish_record(staging / "summary.json", report)
        os.replace(staging, output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
