"""Safe-only bank receipts preserve balanced rows across resume."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.trajectory_flow import obstacle_free_safe_bank as bank
from backend.experiments.trajectory_flow.anchor_data import iter_records
from backend.src.expert.track import TrackSpec


def test_safe_only_bank_balances_arc_bins_and_validates_resume(tmp_path, monkeypatch):
    config_path = Path(bank.__file__).with_name("safe_training_200k.toml")
    config, settings = read_configuration(config_path)
    model = SimpleNamespace(
        architecture=SimpleNamespace(
            track=asdict(TrackSpec(**settings["track"])),
            horizon=config.planner.horizon,
            dt=config.planner.dt,
        ),
        guidance={"nominal": {"side": 0, "speed_scale": 1.0, "obstacle_index": 0}},
        codec=SimpleNamespace(dimension=2),
        revision="test-model",
    )
    monkeypatch.setattr(bank, "load_flow_checkpoint", lambda *args, **kwargs: model)

    def sample(_model, context, _guidance, *, seed, **_kwargs):
        path = np.repeat(np.asarray(context.state[:2])[None, :], 97, axis=0)
        return SimpleNamespace(
            sample=SimpleNamespace(reference=path),
            signature=np.full((3, 2), seed),
            states=np.zeros((3, 2)),
        )

    monkeypatch.setattr(bank, "run_signature_sampling", sample)
    monkeypatch.setattr(
        bank,
        "label_generated_reference",
        lambda *_args: {
            "label": "safe",
            "safety_score": 0.2,
            "minimum_obstacle_clearance_m": None,
            "minimum_track_clearance_m": 0.2,
            "validation": {"valid": True},
        },
    )
    output = tmp_path / "safe-bank"
    kwargs = dict(
        target=4, arc_bins=2, max_candidates=100, batch_size=20, signature_count=3
    )
    result = bank.run_obstacle_free_safe_bank(
        config_path, tmp_path / "checkpoint", output, "trusted-hash", **kwargs
    )
    assert result["status"] == "complete"
    assert result["arc_bin_counts"] == {"0": 2, "1": 2}
    rows = [
        row
        for batch in sorted((output / "batches").iterdir())
        for row in iter_records(batch / "samples.jsonl")
    ]
    assert len(rows) == 4
    assert all(
        row["label"] == "safe"
        and not row["observation"]["obstacles"]
        and np.asarray(row["signature"]).shape == (3, 2)
        and np.asarray(row["signature_latent_states"]).shape == (3, 2)
        for row in rows
    )
    assert (
        bank.run_obstacle_free_safe_bank(
            config_path,
            tmp_path / "checkpoint",
            output,
            "trusted-hash",
            resume=True,
            **kwargs,
        )
        == result
    )

    first = next((output / "batches").iterdir()) / "samples.jsonl"
    with first.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="checksum"):
        bank.run_obstacle_free_safe_bank(
            config_path,
            tmp_path / "checkpoint",
            output,
            "trusted-hash",
            resume=True,
            **kwargs,
        )
