"""Generated safety labels and matched bank retrieval keep their meanings separate."""

from pathlib import Path

import numpy as np
import pytest

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow.bank_data import (
    label_generated_reference,
    retrieve_contextual_pairs,
    select_matched_pairs,
)
from backend.src.expert.config import Guidance
from backend.src.expert.procedural import run_expert_procedural
from backend.src.expert.scenes import Scene

pytestmark = pytest.mark.unit
CONFIG = Path("backend/experiments/trajectory_flow/safe_training_200k.toml")


def test_generated_reference_label_uses_physical_constraints():
    config, settings = read_configuration(CONFIG)
    rows, _ = run_scene_sampling(dict(settings, count=4), config)
    scene = Scene.from_record(dict(rows[0], obstacles=[]))
    guidance = Guidance("nominal")
    generated = run_expert_procedural(scene, guidance, config, guess=0, seed=5)
    assert generated["eligible"]
    safe = label_generated_reference(
        scene, guidance, config, np.asarray(generated["y_ref_star"])
    )
    assert safe["label"] == "safe"
    assert safe["safety_score"] >= 0
    failed = np.asarray(generated["y_ref_star"]).copy()
    failed[len(failed) // 2] += [5.0, 5.0]
    unsafe = label_generated_reference(scene, guidance, config, failed)
    assert unsafe["label"] == "unsafe"
    assert unsafe["safety_score"] < 0


def test_pairs_require_same_context_and_nominal_policy_before_retrieval():
    samples = [
        {"context_id": "scene-a:left", "sampling_policy": "nominal", "label": "safe", "sample_id": "a-s"},
        {"context_id": "scene-a:left", "sampling_policy": "nominal", "label": "unsafe", "sample_id": "a-u"},
        {"context_id": "scene-b:right", "sampling_policy": "nominal", "label": "safe", "sample_id": "b-s"},
        {"context_id": "scene-b:right", "sampling_policy": "nominal", "label": "unsafe", "sample_id": "b-u"},
        {"context_id": "scene-c:left", "sampling_policy": "nominal", "label": "safe", "sample_id": "c-s"},
        {"context_id": "scene-c:left", "sampling_policy": "stress", "label": "unsafe", "sample_id": "c-u"},
        {"context_id": "scene-c:left", "sampling_policy": "stress", "label": "safe", "sample_id": "c-stress-s"},
    ]
    pairs = select_matched_pairs(samples, 3)
    assert {row["context_id"] for row in pairs} == {"scene-a:left", "scene-b:right"}
    assert [row["context_id"] for row in select_matched_pairs(samples, 3, "stress")] == ["scene-c:left"]
    contexts = [
        {"context_id": "scene-a:left", "probe_signature": [[0.0, 0.0]]},
        {"context_id": "scene-b:right", "probe_signature": [[4.0, 0.0]]},
    ]
    selected = retrieve_contextual_pairs(np.asarray([[3.9, 0.0]]), contexts, pairs, 1)
    assert selected[0]["context_id"] == "scene-b:right"
