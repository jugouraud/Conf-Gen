# Offline procedural trajectory targets

The shared scenario generator samples start state, initial velocity, goal and obstacle position on one fixed Silverstone circuit. The vehicle model, circuit and obstacle geometry come from the TOML preset. `backend/src/expert/procedural.py` proposes smooth routes; the independent validator rejects trajectories that violate obstacle clearance, track boundaries or vehicle dynamics. Only validated targets enter vector-field training.

Use the training-data command in [trajectory_flow/README.md](../trajectory_flow/README.md) for the 200,000-scenario run. It writes resumable shards, then fuses them into a scenario-split dataset. The configured count means sampled scenarios, so the accepted target count may be lower. Training and bank construction are separate commands.

For a small direct generation run, copy `config.toml`, adjust `[scenes].count`, and run:

```bash
uv run python -m backend.experiments.expert_trajectories.pipeline generate \
  --config backend/experiments/expert_trajectories/config.toml \
  --output .cache/expert-smoke
uv run python -m backend.experiments.expert_trajectories.pipeline validate \
  --output .cache/expert-smoke
```

The `generate-batches` and `fuse` commands remain available to the training-data script. Dataset manifests, attempt receipts, split assignments and target checksums are frozen for replay and audit. Historical optimizer datasets retain their original artifacts, but the optimizer and its runner are no longer part of generation.