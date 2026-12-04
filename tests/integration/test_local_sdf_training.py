import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.trajectory_flow.dynamic_loss import DynamicLoss
from backend.src.trajectory_flow.format_local_dataset import (
    run_local_dataset_generation,
)
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import (
    SDFArchitecture,
    SDFTrajectoryFlowModel,
)
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_scene_manifest,
    run_local_training_preparation,
)
from backend.src.trajectory_flow.train import (
    TrainingSettings,
    load_flow_checkpoint,
    run_flow_training,
)


@pytest.mark.parametrize("dynamic_weight", [0., .01])
def test_local_dataset_training_and_weight_only_reload(tmp_path, dynamic_weight):
    cfg = LocalDatasetConfig()
    cfg = replace(cfg, dataset=replace(cfg.dataset, train_groups_per_scenario=1,
                                       validation_groups_per_scenario=1, test_groups_per_scenario=1))
    root = tmp_path / 'dataset'
    meta = run_local_dataset_generation(cfg, root)
    assert meta['scene_count'] == 24 and meta['target_count'] == 48
    _, frozen = read_local_metadata(root)
    rows = read_scene_manifest(root, frozen)
    families = {split: {r['geometry_id'] for r in rows if r['split'] == split}
                for split in ('train', 'validation', 'test')}
    assert all(len(group) == 4 for group in families.values())
    assert not (families['train'] & families['validation'] or families['train'] & families['test']
                or families['validation'] & families['test'])
    prepared = run_local_training_preparation(root)
    assert len(prepared.fit) == len(prepared.validation) == 16
    assert all(row.guidance == 'nominal' for row in (*prepared.fit, *prepared.validation))
    arch = SDFArchitecture(horizon=cfg.dataset.horizon, dt=cfg.dataset.dt,
                           knots=cfg.dataset.horizon - 1, grid=cfg.grid,
                           width=32, depth=1, context_width=16)
    output = tmp_path / 'model'
    safety = SafetySettings()
    dynamics = DynamicLoss(cfg, device=torch.device("cpu"), velocity_tolerance=safety.velocity_tolerance,
                           steering_tolerance=safety.steering_tolerance)
    settings = TrainingSettings(epochs=1, batch_size=8, threads=1, dynamic_weight=dynamic_weight)
    result = run_flow_training(prepared, arch, settings, output, dynamics=dynamics)
    history = json.loads((output / "history.json").read_text())
    if dynamic_weight:
        assert history[0]["dynamic_weight_effective"] == dynamic_weight / settings.dynamic_warmup_epochs
        assert history[0]["train_objective"] > history[0]["train_mse"]
        assert history[0]["validation_objective"] == pytest.approx(
            history[0]["validation_mse"] + dynamic_weight * history[0]["validation_dynamic_loss"])
        assert result["dynamic_config"]["vehicle"]["wheelbase"] == cfg.vehicle.wheelbase
    model = load_flow_checkpoint(output, expected_sha256=result['weights_sha256'])
    assert isinstance(model, SDFTrajectoryFlowModel)
    row = prepared.validation[0]
    with torch.no_grad():
        latent = model.normalize(torch.as_tensor(row.target.copy())[None], [row.context])
        decoded = model.decode(latent).cpu().numpy()[0]
    np.testing.assert_allclose(decoded, row.target, atol=1e-5, rtol=1e-5)
