"""Persisted bank reload and actual frozen SDF drift/sampler integration."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_detection.prepare_detection import run_prepare_detection
from backend.experiments.local_sdf_repair.evaluate_repair import repair_one
from backend.experiments.local_sdf_repair.load_detector import run_load_detector
from backend.experiments.local_sdf_safety.read_safety_dataset import restore_condition
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
from backend.src.codre.select_anchors import CONFIGURATIONS
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene, rasterize_sdf
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import NOMINAL_GUIDANCE, SDFArchitecture, SDFTrajectoryFlowModel
from backend.src.trajectory_flow.sample import run_flow_sampling


def test_reload_frozen_bank_and_repair_actual_sdf_field(tmp_path):
    cfg, safety = LocalDatasetConfig(), SafetySettings(steps=6)
    scene = LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -2.], [10., -2.], [10., 2.], [-2., 2.]]),
                       np.array([[4., .3, .35]]), np.array([8., 0.]), 1., 'detour', 'reference', 1)

    def entry(label, local):
        context = dict(scene_id='reference-' + label, geometry_id='reference', scenario='detour',
                       origin=[0., 0.], heading=0., polygon=local.polygon.tolist(),
                       circles=local.circles.tolist(), goal=local.goal.tolist(), speed=local.speed,
                       sdf=rasterize_sdf(local, cfg.grid).tolist())
        # Fixture labels for constructing the reference bank, not trained-model outcomes.
        return dict(context=context, generation=dict(scene_id=context['scene_id'], seed=11,
                                                     label=label, dynamic_feasible=True))

    safe = entry('safe', scene)
    unsafe_scene = replace(scene, circles=np.array([[4., 0., .35]]))
    unsafe = entry('unsafe', unsafe_scene)
    pair = dict(split='reference', geometry_id='reference', pair_id='reference', safe=safe, unsafe=unsafe)
    (tmp_path / 'reference.jsonl').write_text(json.dumps(pair) + '\n')
    arch = SDFArchitecture(horizon=cfg.dataset.horizon, dt=cfg.dataset.dt, knots=cfg.dataset.horizon-1,
                           grid=cfg.grid, width=32, depth=1, context_width=16)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = SDFTrajectoryFlowModel(arch, NOMINAL_GUIDANCE)
    model.freeze('test-only')
    metadata = dict(dataset_id='test-data', model={'model_revision': model.revision},
                    statistics={'reference': {'completed': 1}}, settings={'steps': 6, 'solver': 'heun'})
    (tmp_path / 'metadata.json').write_text(json.dumps(metadata))
    output = tmp_path / 'detector'
    output.mkdir()
    inputs = run_prepare_detection(tmp_path, metadata, cfg, model, output, seed=3, probe_paths=1,
                                   probes_per_path=3, k=1, method='euclidean', rcond=1e-10)
    distance = float(np.linalg.norm(inputs.bank.safe-inputs.bank.unsafe)/np.sqrt(inputs.bank.shape[0]))
    assert distance > 0
    # Deliberately constructed positive cutoffs for a deterministic repair regression,
    # not an empirical coverage claim or a calibration on the test outcome.
    thresholds = {name: {'r_safe': distance*.4, 'r_unsafe': distance*.2} for name in CONFIGURATIONS}
    (output / 'calibration.json').write_text(json.dumps(thresholds))
    (output / 'status.json').write_text(json.dumps({'status': 'complete'}))
    sources = [f'backend/experiments/local_sdf_detection/{name}.py' for name in (
        'pipeline', 'prepare_detection', 'score_cohort', 'calibrate_detection', 'evaluate_detection')]
    sources += [f'backend/src/codre/{name}.py' for name in (
        'evaluate_signatures', 'select_anchors', 'score_anchor_distances', 'calibrate_thresholds')]
    sources += ['backend/experiments/local_sdf_safety/read_safety_dataset.py',
                'backend/experiments/local_sdf_safety/validate_generated_path.py',
                'backend/src/trajectory_flow/read_local_dataset.py']
    experiment = dict(schema='local-sdf-detection-v1', dataset_id=metadata['dataset_id'], model=metadata['model'],
                      safety_metadata_sha256=calculate_file_sha256(tmp_path / 'metadata.json'),
                      implementation=calculate_source_fingerprints(sources),
                      settings=dict(probe_paths=1, probes_per_path=3, k=1, method='euclidean', rcond=1e-10))
    (output / 'experiment.json').write_text(json.dumps(experiment))
    receipt = {key + '_sha256': calculate_file_sha256(output / file) for key, file in (
        ('reference_bank', 'reference_bank.npz'), ('calibration', 'calibration.json'))}
    (output / 'comparison.json').write_text(json.dumps(receipt))
    frozen = run_load_detector(output, tmp_path, metadata, cfg, model)
    np.testing.assert_array_equal(frozen.inputs.states, inputs.states)
    np.testing.assert_array_equal(frozen.inputs.bank.eraser.dual, inputs.bank.eraser.dual)
    context = restore_condition(unsafe['context'], cfg)
    path = run_flow_sampling(model, context, 'nominal', seed=11, steps=6, solver='heun').reference
    _, report = run_generated_path_validation(path, unsafe_scene, cfg, safety)
    generation = dict(seed=11, trajectory=path.tolist(), **report)
    for mode in ('mixed', 'directional_leace'):
        result = repair_one(frozen, unsafe['context'], generation, 'leace', safety, mode=mode,
                            repair_k=1, beta=1., intervals=4, profile='constant')
        assert result['status'] == 'signature_accepted'
        assert result['selected_schedule']['integrated_strength'] == .75
        assert result['signature_max_abs_error'] < 1e-6
        np.testing.assert_array_equal(np.asarray(result['repaired_trajectory'])[[0, -1]], path[[0, -1]])
        assert result['repaired'] is not None
    model.assert_frozen()
    assert calculate_file_sha256(output / 'reference_bank.npz') == receipt['reference_bank_sha256']
    (output / 'calibration.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum mismatch'):
        run_load_detector(output, tmp_path, metadata, cfg, model)
