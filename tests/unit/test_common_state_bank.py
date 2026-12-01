"""Development eligibility uses a shared seed and a shared validator."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.trajectory_flow import common_state_bank as stage

pytestmark = pytest.mark.unit


def test_qualification_keeps_only_same_seed_guided_safe_nominal_unsafe(tmp_path, monkeypatch):
    rows = []
    for i, name in enumerate(("left", "right", "nominal", "left")):
        rows.append({"observation": {"scene": i}, "guidance": {"name": name},
                     "valid": {"sample_id": f"s{i}", "seed": 100 + i, "label": "safe",
                               "validation": {"valid": True}, "generated_trajectory": [[i, 1.]]},
                     "failed": {"sample_id": f"u{i}", "seed": 900 + i}})
    source = tmp_path / "pairs.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    receipt = {"pairs_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    names = ("nominal", "left", "right")
    nominal = SimpleNamespace(name="nominal", side=0)
    config = SimpleNamespace(guidance=(nominal, SimpleNamespace(name="left"), SimpleNamespace(name="right")))
    model = SimpleNamespace(guidance=dict.fromkeys(names), assert_frozen=lambda: None)
    bank = SimpleNamespace(safe_ids=tuple(f"s{i}" for i in range(4)) + ("extra",),
                           unsafe_ids=tuple(f"u{i}" for i in range(4)), paired_count=4)
    inputs = SimpleNamespace(config=config, model=model, bank=bank, steps=32, solver="heun")
    monkeypatch.setattr(stage, "Scene", SimpleNamespace(from_record=lambda row: row["scene"]))
    monkeypatch.setattr(stage, "context_from_scene", lambda scene, config: scene)
    calls = []

    def sample(model, context, guidance, *, seed, steps, solver):
        calls.append((context, guidance, seed, steps, solver))
        return SimpleNamespace(reference=np.array([[context, float(context != 0)]]))

    def label(scene, guidance, config, path):
        assert guidance is nominal
        return {"label": "safe" if path[0, 1] == 1 and scene != 3 else "unsafe"}

    monkeypatch.setattr(stage, "run_flow_sampling", sample)
    monkeypatch.setattr(stage, "label_generated_reference", label)
    result = stage.run_common_state_bank(inputs, tmp_path, receipt)
    assert tuple(result) == ("s0",)
    assert result["s0"] == stage.GuidanceContrast(0, "left", 100)
    assert calls == [(0, "nominal", 100, 32, "heun"), (1, "nominal", 101, 32, "heun")]
    with pytest.raises(ValueError, match="file changed"):
        stage.run_common_state_bank(inputs, tmp_path, {"pairs_sha256": "wrong"})
