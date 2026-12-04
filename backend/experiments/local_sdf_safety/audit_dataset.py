"""Validate safety dataset membership and frozen pair contracts before evaluation."""

import argparse
import json
from pathlib import Path

from backend.experiments.local_sdf_safety.read_safety_dataset import read_metadata, run_dataset_audit
from backend.src.common.storage import calculate_file_sha256
from backend.src.trajectory_flow.read_local_dataset import read_local_metadata, read_scene_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--training-dataset", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    _, config = read_local_metadata(args.training_dataset)
    metadata, _ = read_metadata(args.dataset, allow_incomplete=args.allow_incomplete)
    if metadata["model"]["nominal_metadata_sha256"] != calculate_file_sha256(args.training_dataset / "metadata.json"):
        raise ValueError("Different nominal training dataset")
    forbidden = {r["geometry_id"] for r in read_scene_manifest(args.training_dataset, config)}
    print(json.dumps(run_dataset_audit(args.dataset, forbidden, allow_incomplete=args.allow_incomplete), indent=2))


if __name__ == "__main__":
    main()
