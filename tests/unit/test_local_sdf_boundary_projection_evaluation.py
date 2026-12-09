"""Exercise the persisted projection experiment with the real physical validator."""

import json
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.experiments.local_sdf_independent.evaluate_boundary_projection import (
    run_boundary_projection_evaluation,
)
from backend.experiments.local_sdf_independent.plot_final_references import (
    run_plot_final_references,
)
from backend.experiments.local_sdf_safety.read_safety_dataset import restore_scene
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig


@pytest.mark.parametrize('strength', [0., .625, .9, 1.])
def test_projection_preserves_source_and_counts_repair_abstentions(tmp_path, strength):
    preset = Path(__file__).resolve().parents[2] / 'backend/experiments/local_sdf_training/wide_detour.toml'
    with preset.open('rb') as stream:
        config = LocalDatasetConfig.from_record(tomllib.load(stream))
    safety = SafetySettings()
    source = tmp_path / 'run'
    source.mkdir()
    t = np.arange(config.dataset.horizon + 1)*config.dataset.dt
    u = t/t[-1]
    original = np.column_stack((t, np.zeros_like(t)))
    repaired = np.column_stack((t, -1.65*64*u**3*(1-u)**3))
    primary, repairs = [], []
    for i in range(5):
        nominal = repaired if i in (3, 4) else original
        candidate = repaired if i == 0 else original if i == 2 else None
        flagged = None if i == 4 else i < 3
        row = dict(scene_id=f'test-{i}', geometry_id=f'geometry-{i}', seed=i,
                   origin=[0., 0.], heading=0., polygon=[[-2., -3.], [10., -3.], [10., 3.], [-2., 3.]],
                   goal=[8., 0.], speed=1., scenario='detour', circles=[[4., .2, .45]],
                   trajectory=nominal.tolist())
        scene = restore_scene(row)
        _, before = run_generated_path_validation(nominal, scene, config, safety)
        _, after = run_generated_path_validation(repaired, scene, config, safety)
        assert before['label'] == ('safe' if i in (3, 4) else 'unsafe') and after['label'] == 'safe'
        primary.append(dict(row, **before))
        repairs.append(dict(scene_id=row['scene_id'], geometry_id=row['geometry_id'], seed=i,
                            original_trajectory=nominal.tolist(), flagged=flagged,
                            status=('signature_accepted' if candidate is not None else
                                    {1: 'no_physical_candidate', 3: 'unchanged', 4: 'unscorable'}[i]),
                            repaired_trajectory=candidate.tolist() if candidate is not None else None,
                            repaired=after if i == 0 else before if i == 2 else None,
                            anchor_ids=['reference-0'] if candidate is not None else [],
                            selected_schedule={'integrated_strength': strength, 'times': [0., 1.],
                                               'strengths': [strength, strength], 'interpolation': 'smoothstep'}
                            if candidate is not None else None))
    publish_record(source / 'experiment.json', dict(schema='local-sdf-independent-poc-v1',
                   settings={'test': 5, 'seed': 123, 'final_strength': strength}, nominal_config=asdict(config), safety=asdict(safety),
                   model_revision='test-only', weights_sha256='test-only'))
    publish_record(source / 'status.json', {'status': 'complete'})
    publish_jsonl(source / 'generalization_test.jsonl', primary)
    publish_jsonl(source / 'repairs.jsonl', repairs)
    publish_jsonl(source / 'reference.jsonl', [dict(scene_id='reference-0', selected=True,
                                                  trajectory=repaired.tolist(), **after)])
    hashes = {name: calculate_file_sha256(source / name) for name in
              ('experiment.json', 'generalization_test.jsonl', 'repairs.jsonl', 'reference.jsonl')}
    publish_record(source / 'comparison.json', {'artifacts': hashes})
    output = tmp_path / 'projection'
    report = run_boundary_projection_evaluation(source, output, smoothness=10.)
    assert report['nominal']['total_n'] == 5
    assert not (output / 'successful_repairs_with_anchors.png').exists()
    assert report['flagged_unsafe']['total_n'] == 3
    assert report['flagged_unsafe']['projected_n'] == 2
    assert report['flagged_unsafe']['missing_n'] == 1
    assert report['flagged_unsafe']['feasible_safe_after_rate'] <= 1/3
    records = [json.loads(line) for line in (output / 'repaired_projection.jsonl').read_text().splitlines()]
    assert records[0]['after']['label'] == 'safe'
    assert records[1]['projected_trajectory'] is None
    assert all(calculate_file_sha256(source / name) == value for name, value in hashes.items())
    final = tmp_path / 'final'
    result = run_boundary_projection_evaluation(source, final, smoothness=10., export_final=True)
    rows = [json.loads(line) for line in (final / 'final_references.jsonl').read_text().splitlines()]
    assert result['final']['fixed_strength'] == strength
    assert result['final']['validated_n'] == 2 and result['final']['abstained_n'] == 3
    assert result['final']['unsafe_to_feasible_safe_rate'] == 1/3
    assert rows[0]['status'] == 'validated' and rows[0]['validation']['dynamic_feasible']
    assert rows[0]['reference'] is not None
    assert rows[1]['status'] == 'abstained' and rows[1]['reference'] is None
    assert rows[2]['status'] == 'abstained' and rows[2]['reference'] is None
    assert rows[2]['validation']['label'] == 'unsafe'
    assert rows[3]['status'] == 'validated' and rows[3]['reference'] is not None
    assert rows[4]['status'] == 'abstained' and rows[4]['reference'] is None
    assert all(calculate_file_sha256(final / name) == value
               for name, value in result['output_sha256'].items())
    visual = 'successful_repairs_with_anchors.png'
    assert visual in result['output_sha256']
    with Image.open(final / visual) as image:
        assert image.format == 'PNG' and image.size == (2700, 1980)
        image.verify()
    assert result['input_sha256']['reference.jsonl'] == hashes['reference.jsonl']
    assert all(calculate_file_sha256(source / name) == value for name, value in hashes.items())
    with pytest.raises(ValueError, match='smoothness=10'):
        run_boundary_projection_evaluation(source, tmp_path / 'wrong-beta', smoothness=0., export_final=True)
    with (source / 'reference.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        run_boundary_projection_evaluation(source, tmp_path / 'corrupt-anchor', smoothness=10., export_final=True)
    assert not (tmp_path / 'corrupt-anchor').exists()
    with (source / 'repairs.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        run_boundary_projection_evaluation(source, tmp_path / 'corrupt')
    assert not (tmp_path / 'corrupt').exists()


def test_final_visual_handles_no_successful_repairs(tmp_path):
    output = tmp_path / 'empty.png'
    run_plot_final_references({}, {}, [], {}, output, strength=0., smoothness=10., footprint_radius=.25)
    with Image.open(output) as image:
        assert image.format == 'PNG' and image.size == (2700, 1980)
        image.verify()
