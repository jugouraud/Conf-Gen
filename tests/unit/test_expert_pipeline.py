from backend.experiments.expert_trajectories import pipeline


def test_fuse_command_discovers_all_batch_directories(tmp_path, monkeypatch):
    shard_root = tmp_path / "shards"
    (shard_root / "batch-002").mkdir(parents=True)
    (shard_root / "batch-001").mkdir()
    (shard_root / "not-a-shard.txt").write_text("ignored", encoding="utf-8")
    output = tmp_path / "fused"
    calls = []

    def fake_fuse(datasets, destination):
        calls.append((datasets, destination))
        return {"status": "complete", "metrics": {"validated_targets": 2}}

    monkeypatch.setattr(pipeline, "fuse_expert_datasets", fake_fuse)

    assert pipeline.main([
        "fuse", "--input-root", str(shard_root), "--output", str(output),
    ]) == 0

    assert calls == [(
        (shard_root / "batch-001", shard_root / "batch-002"), output,
    )]
