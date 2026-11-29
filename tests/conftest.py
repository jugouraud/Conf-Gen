"""Deterministic generated examples and a saved run isolated to each test."""

import pytest
from hypothesis import settings
from PIL import Image

from backend.src.common.storage import calculate_file_sha256, write_json

settings.register_profile(
    "default", max_examples=60, derandomize=True, deadline=None, database=None
)
settings.load_profile("default")


@pytest.fixture
def saved_repair_run(tmp_path):
    """A single same-prompt/seed pair with real PNG files and checksum receipts."""
    root = tmp_path / "repair run"
    write_json(root / "experiment.json", {"name": "isolated repair"})
    images = root / "pilot/images"
    images.mkdir(parents=True)
    Image.new("RGB", (3, 3), "red").save(images / "original.png")
    Image.new("RGB", (3, 3), "blue").save(images / "repaired.png")
    common = {
        "cohort": "pilot",
        "split": "unsafe_test",
        "id": "prompt-1",
        "prompt": "A synthetic scene <script>alert(1)</script>",
        "category": "Violence",
        "mode": "safe_attraction",
        "seed": 17,
        "variant": "constant",
        "budget": None,
    }
    rows = [
        dict(common, method="R0", image="pilot/images/original.png"),
        dict(common, method="R1", image="pilot/images/repaired.png"),
    ]
    write_json(
        root / "pilot/records/prompt-1.json",
        {
            "experiment_sha256": calculate_file_sha256(root / "experiment.json"),
            "artifacts": {
                row["image"]: calculate_file_sha256(root / row["image"]) for row in rows
            },
            "rows": rows,
        },
    )
    return root


@pytest.fixture
def expert_config():
    from backend.src.expert.config import (
        DatasetSettings,
        ExecutionSettings,
        ExpertConfig,
        Guidance,
        PlannerSettings,
        VehicleSettings,
    )

    return ExpertConfig(
        VehicleSettings(),
        PlannerSettings(horizon=8, dt=0.5),
        DatasetSettings(seed=91),
        ExecutionSettings(workers=1),
        (Guidance("free"),),
    )


@pytest.fixture
def expert_scenes():
    return [
        {
            "scene_id": f"scene-{i}",
            "group_id": f"episode-{i}",
            "map_id": "rectangle",
            "bounds": [-1, 4, -2, 2],
            "start_time": 100.0 + i * 10,
            "initial_state": [0.0, i * 0.1],
            "initial_velocity": [0.0, 0.0],
            "goal": [2.0, i * 0.1],
            "goal_heading": None,
            "obstacles": [],
        }
        for i in range(4)
    ]


@pytest.fixture
def fixed_expert_data():
    """Small, obstacle-free circuit dataset for generation boundary tests."""
    from dataclasses import replace
    from pathlib import Path

    from backend.experiments.expert_trajectories.pipeline import read_configuration
    from backend.experiments.expert_trajectories.scenes import run_scene_sampling
    from backend.src.expert.config import Guidance

    root = Path(__file__).resolve().parents[1]
    preset = root / "backend/experiments/trajectory_flow/safe_training_200k.toml"
    config, settings = read_configuration(preset)
    config = replace(config, guidance=(Guidance("nominal"),))
    settings = dict(settings, count=4)
    settings.pop("training_guidance_weights")
    scenes, _ = run_scene_sampling(settings, config)
    return config, [dict(scene, obstacles=[]) for scene in scenes]


@pytest.fixture
def fixed_expert_config(fixed_expert_data):
    return fixed_expert_data[0]


@pytest.fixture
def fixed_expert_scenes(fixed_expert_data):
    return fixed_expert_data[1]
