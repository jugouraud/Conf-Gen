"""Scenario-only roles use distinct streams and preserve independent IDs."""

import json
from pathlib import Path

import pytest

from backend.experiments.trajectory_flow.scenario_suite import run_scenario_suite

pytestmark = pytest.mark.integration
CONFIG = Path("backend/experiments/trajectory_flow/safe_training_200k.toml")


def test_development_calibration_and_test_scenarios_do_not_overlap(tmp_path):
    output = tmp_path / "scenario_suite"
    report = run_scenario_suite(CONFIG, output, counts=(8, 8, 8), base_seed=20261130)
    fingerprints, groups = set(), set()
    for role in ("development", "calibration", "final_test"):
        rows = [json.loads(line) for line in (output / role / "scenes.jsonl").read_text().splitlines()]
        assert len(rows) == report["roles"][role]["validated_scenarios"]
        assert all(row["scenario_id"].startswith(role + ":") for row in rows)
        for row in rows:
            assert row["physical_fingerprint"] not in fingerprints
            assert row["group_id"] not in groups
            fingerprints.add(row["physical_fingerprint"])
            groups.add(row["group_id"])
    assert report["cross_role_duplicate_physical_scenarios"] == 0
    with pytest.raises(ValueError, match="output must be new"):
        run_scenario_suite(CONFIG, output, counts=(8, 8, 8), base_seed=20261130)
