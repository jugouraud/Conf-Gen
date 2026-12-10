"""Generate a fresh nominal local-SDF dataset using the experiment configuration."""

import argparse
import json
from pathlib import Path

from backend.src.common.storage import read_toml_config
from backend.src.trajectory_flow.format_local_dataset import run_local_dataset_generation
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("flexible_endpoints.toml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = LocalDatasetConfig.from_record(read_toml_config(args.config))
    def report(progress: dict) -> None:
        print("Dataset group "
              f"{progress['completed']}/{progress['total']} "
              f"({progress['split']}/{progress['scenario']}); "
              f"accepted={progress['accepted_candidates']}, "
              f"discarded={progress['discarded_candidates']}", flush=True)

    result = run_local_dataset_generation(config, args.output, progress=report)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
