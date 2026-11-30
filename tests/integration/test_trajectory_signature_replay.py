"""Replay sidecar integrity and retained-pair matching."""

import platform
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.trajectory_flow import anchor_replay
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
)
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.trajectory_signatures import signature_nodes

pytestmark = pytest.mark.integration


def _cache(tmp_path):
    shape = (3, 2)
    args = {"pairs_sha256": "pair-hash", "pair_plan_sha256": "plan-hash",
            "checkpoint_sha256": "model-hash", "model_revision": "revision",
            "steps": 4, "solver": "heun", "count": 3, "pair_count": 2,
            "dimension": 2, "threads": 1}
    plan = {k: v for k, v in args.items() if k not in {"count", "dimension"}}
    plan.update(schema="trajectory-signature-replay-v1", nodes=list(signature_nodes(4, 3)),
                shape=list(shape), path_atol_m=anchor_replay.REPLAY_ATOL_M,
                batch_size=anchor_replay.BATCH_SIZE, device="cpu", torch_version=str(torch.__version__),
                numpy_version=np.__version__, python_version=platform.python_version(),
                implementation=calculate_source_fingerprints([
                    "backend/src/trajectory_flow/sample.py", "backend/src/trajectory_flow/trajectory_signatures.py",
                    "backend/experiments/trajectory_flow/anchor_replay.py", "backend/experiments/trajectory_flow/anchor_data.py",
                ]))
    publish_record(tmp_path / "plan.json", plan)
    plan_hash = calculate_file_sha256(tmp_path / "plan.json")
    batch = tmp_path / "batch-00000.json"
    values = np.arange(24, dtype=float).reshape(2, 2, *shape)
    publish_record(batch, {"plan_sha256": plan_hash, "member_ids": [["s0", "u0"], ["s1", "u1"]],
                          "signatures": values, "latent_states": values + 1,
                          "max_absolute_path_error_m": [[0., 0.], [0., 0.]]})
    publish_record(tmp_path / "summary.json", {"status": "complete", "plan_sha256": plan_hash,
                   "completed_pairs": 2, "batch_sha256": [calculate_file_sha256(batch)]})
    return args, values, batch


def test_completed_cache_reads_pair_order_and_rejects_tampering(tmp_path):
    args, values, batch = _cache(tmp_path)
    rows = list(anchor_replay.iter_replayed_pairs(tmp_path, **args))
    assert [ids for ids, _ in rows] == [["s0", "u0"], ["s1", "u1"]]
    np.testing.assert_array_equal([value for _, value in rows], values)
    with pytest.raises(ValueError, match="does not match"):
        list(anchor_replay.iter_replayed_pairs(tmp_path, **(args | {"count": 2})))
    batch.write_bytes(batch.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum changed"):
        list(anchor_replay.iter_replayed_pairs(tmp_path, **args))


@dataclass
class FakeTrack:
    layout: str = "test"


def test_replay_uses_only_retained_seeds_and_refuses_path_mismatch(monkeypatch):
    scene = SimpleNamespace(group_id="g", scene_id="s", track=FakeTrack())
    monkeypatch.setattr(anchor_replay.Scene, "from_record", lambda row: scene)
    monkeypatch.setattr(anchor_replay, "context_from_scene", lambda scene, config: "context")
    calls = []

    def sample(model, context, guidance, *, seed, steps, solver, count):
        calls.append((seed, steps, solver, count))
        path = np.full((3, 2), seed, dtype=float)
        return SimpleNamespace(sample=SimpleNamespace(reference=path),
                               signature=np.full((count, 2), seed), states=np.zeros((count, 2)))

    monkeypatch.setattr(anchor_replay, "run_signature_sampling", sample)
    guidance = {"side": 0, "speed_scale": 1.0, "obstacle_index": 0}
    model = SimpleNamespace(guidance={"nominal": guidance}, architecture=SimpleNamespace(track={"layout": "test"}))
    row = {"group_id": "g", "scene_id": "s", "observation": {}, "sampling_policy": "adaptive_nominal",
           "guidance": {"name": "nominal", **guidance}}
    for role, label, seed in (("valid", "safe", 5), ("failed", "unsafe", 7)):
        row[role] = {"role": role, "label": label, "seed": seed, "sample_id": role,
                     "validation": {"valid": label == "safe"}, "generated_trajectory": np.full((3, 2), seed).tolist()}
    values, states, errors = anchor_replay.replay_pair(model, None, row, steps=4, solver="heun", count=3)
    assert calls == [(5, 4, "heun", 3), (7, 4, "heun", 3)]
    assert errors == [0., 0.]
    assert np.asarray(values).shape == np.asarray(states).shape == (2, 3, 2)
    row["failed"]["generated_trajectory"][0][0] += 1e-3
    with pytest.raises(ValueError, match="Replay differs"):
        anchor_replay.replay_pair(model, None, row, steps=4, solver="heun", count=3)


def test_replay_resumes_committed_batches_and_does_not_rebless_changed_cache(tmp_path, monkeypatch):
    pairs, checkpoint, output = (tmp_path / name for name in ("pairs", "checkpoint", "replay"))
    pairs.mkdir()
    checkpoint.mkdir()
    config = tmp_path / "config.toml"
    config.write_text("# fixture\n")
    monkeypatch.setattr(anchor_replay, "BATCH_SIZE", 1)
    plan = {"schema": "challenging-paired-plan-v1", "target_pairs": 2,
            "checkpoint_sha256": "trusted", "training_config_sha256": calculate_file_sha256(config),
            "model_revision": "revision", "steps": 4, "solver": "heun"}
    publish_record(pairs / "plan.json", plan)
    publish_jsonl(pairs / "pairs.jsonl", [
        {"valid": {"sample_id": f"s{i}"}, "failed": {"sample_id": f"u{i}"}} for i in range(2)
    ])
    publish_record(pairs / "summary.json", {"schema": "challenging-paired-development-v1",
                   "role": "detection_repair_development", "status": "complete", "completed_pairs": 2,
                   "plan_sha256": calculate_file_sha256(pairs / "plan.json"),
                   "pairs_sha256": calculate_file_sha256(pairs / "pairs.jsonl")})
    monkeypatch.setattr(anchor_replay, "read_configuration", lambda path: (None, None))
    model = SimpleNamespace(revision="revision", codec=SimpleNamespace(dimension=2))
    monkeypatch.setattr(anchor_replay, "load_flow_checkpoint", lambda *args, **kwargs: model)
    calls = []

    def replay(model, config, row, **kwargs):
        key = row["valid"]["sample_id"]
        calls.append(key)
        if key == "s1" and calls.count(key) == 1:
            raise RuntimeError("simulated interruption")
        return np.zeros((2, 3, 2)), np.ones((2, 3, 2)), [0., 0.]

    monkeypatch.setattr(anchor_replay, "replay_pair", replay)
    args = (pairs, checkpoint, config, output)
    kwargs = {"trusted_sha256": "trusted", "count": 3, "threads": 1}
    with pytest.raises(RuntimeError, match="interruption"):
        anchor_replay.run_anchor_replay(*args, **kwargs)
    assert not (output / "summary.json").exists()
    result = anchor_replay.run_anchor_replay(*args, **kwargs, resume=True)
    assert result["completed_pairs"] == 2
    assert calls == ["s0", "s1", "s1"]
    assert anchor_replay.run_anchor_replay(*args, **kwargs, resume=True) == result
    assert calls == ["s0", "s1", "s1"]
    path = output / "batch-00000.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Completed replay batch changed"):
        anchor_replay.run_anchor_replay(*args, **kwargs, resume=True)
