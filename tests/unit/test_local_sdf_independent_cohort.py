"""Exercise real scene generation and physical validation at the sampler boundary."""

import json
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.experiments.local_sdf_independent.generate_cohort import (
    run_independent_cohort,
)
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.trajectory_flow.generate_local_scenes import rasterize_sdf
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.sample_local_references import build_reference_spline

ROOT = Path(__file__).resolve().parents[2]


def settings():
    with (ROOT / 'backend/experiments/local_sdf_training/wide_detour.toml').open('rb') as stream:
        config = LocalDatasetConfig.from_record(tomllib.load(stream))
    return config, SafetySettings(safe_margin=.3, unsafe_margin=.1, minimum_safe_detour_m=1.25)


def sample(scene_id, scene, sdf, seed):
    # Inference boundary double, not evidence of actual model yield. Safe side
    # avoids the obstacle; the other behavior is a genuine colliding spline.
    amplitude = (1.65 if scene.circles[0, 1] <= 0 else -1.65) if len(scene.circles) and seed % 2 else 0.
    x, y = build_reference_spline(scene, 8., amplitude, 0., 0.)
    u = np.linspace(0, 1, 33)
    return np.column_stack((x(u), y(u)))


def test_independent_cohorts_reserve_all_attempts_and_keep_unselected_primaries(tmp_path):
    config, safety = settings()
    used = set()
    refs = run_independent_cohort(config, safety, sample, tmp_path, 'reference', seed=23,
                                 count=2, budget=100, used_geometries=used)
    assert sorted(g.report['label'] for g in refs) == ['safe', 'safe', 'unsafe', 'unsafe']
    assert len({g.scene.geometry_id for g in refs}) == 4
    before = used.copy()
    cal = run_independent_cohort(config, safety, sample, tmp_path, 'calibration', seed=23,
                                count=12, budget=24, used_geometries=used)
    test = run_independent_cohort(config, safety, sample, tmp_path, 'generalization_test', seed=23,
                                 count=12, budget=24, used_geometries=used)
    families = [{g.scene.geometry_id for g in rows} for rows in (cal, test)]
    assert not (before & families[0] or before & families[1] or families[0] & families[1])
    records = [json.loads(s) for s in (tmp_path / 'calibration.jsonl').read_text().splitlines()]
    assert len(records) == 12 and all(r['selected'] and r['anchor_label'] is None for r in records)
    assert [r['label'] for r in records] == [g.report['label'] for g in cal]
    # Every attempted scene, not just retained anchors, uses the shared stress geometry.
    for split in ('reference', 'calibration', 'generalization_test'):
        for line in (tmp_path / f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            assert len(row['circles']) == 1
            x, y, radius = row['circles'][0]
            assert .60 <= x / row['goal'][0] <= .65
            assert .30 <= y <= .55
            assert .50 <= radius <= .70
    # Unsuccessful physical samples remain in representative cohorts.
    def failed(*args):
        raise FloatingPointError('test failure')
    other = tmp_path / 'failed'
    other.mkdir()
    draws = run_independent_cohort(config, safety, failed, other, 'calibration', seed=24,
                                   count=3, budget=6, used_geometries=set())
    assert len(draws) == 3 and all(g.report['label'] == 'unavailable' for g in draws)


def test_reference_budget_exhaustion_is_explicit(tmp_path):
    config, safety = settings()
    def failed(*args):
        raise FloatingPointError('test failure')
    with pytest.raises(ValueError, match='insufficient yield'):
        run_independent_cohort(config, safety, failed, tmp_path, 'reference', seed=3,
                               count=2, budget=4, used_geometries=set())
    receipt = json.loads((tmp_path / 'reference_receipt.json').read_text())
    assert not receipt['complete'] and receipt['labels'] == {'unavailable': 4}


def test_fault_omits_only_model_obstacle_and_labels_actual_path(tmp_path):
    config, safety = settings()
    captured = {}

    def straight_sampler(scene_id, scene, sdf, seed):
        # Deliberately return the same type of colliding path for BOTH visibility
        # states: labels must come from the real geometry, not fault assignment.
        captured[scene_id] = sdf.copy()
        x, y = build_reference_spline(scene, 8., 0., 0., 0.)
        u = np.linspace(0, 1, 33)
        return np.column_stack((x(u), y(u)))

    used = set()
    for split in ('calibration', 'generalization_test'):
        draws = run_independent_cohort(config, safety, straight_sampler, tmp_path, split,
                                       seed=27, count=16, budget=32, used_geometries=used,
                                       obstacle_fault=True)
        rows = [json.loads(line) for line in (tmp_path / f'{split}.jsonl').read_text().splitlines()]
        assert {row['obstacle_visible'] for row in rows} == {True, False}
        assert len(rows) == len(draws) == 16
        assert all(row['selected'] and row['label'] == 'unsafe' for row in rows)
        for g, row in zip(draws, rows, strict=True):
            x, y, radius = g.scene.circles[0]
            assert .45 <= x / g.scene.goal[0] <= .55
            assert .10 <= y <= .25 and .40 <= radius <= .55
            physical = rasterize_sdf(g.scene, config.grid)
            clear = rasterize_sdf(replace(g.scene, circles=np.empty((0, 3))), config.grid)
            assert not np.array_equal(physical, clear)
            expected = physical if row['obstacle_visible'] else clear
            np.testing.assert_array_equal(captured[g.scene_id], expected)
            np.testing.assert_array_equal(g.sdf, expected)
            assert g.report['clearance_upper_m'] < -.10
            assert row['circles'] == g.scene.circles.tolist()
        receipt = json.loads((tmp_path / f'{split}_receipt.json').read_text())
        assert sum(v['unsafe'] for v in receipt['visibility_labels'].values()) == 16
    assert len(used) == 32


def test_mixed_obstacle_population_keeps_direct_safe_anchors_and_all_primaries(tmp_path):
    config, safety = settings()
    config = replace(config, dataset=replace(config.dataset, include_nonblocking=True))

    def mixed_sampler(scene_id, scene, sdf, seed):
        if scene.scenario == 'nonblocking':
            x, y = build_reference_spline(scene, 8., 0., 0., 0.)
            u = np.linspace(0, 1, 33)
            return np.column_stack((x(u), y(u)))
        return sample(scene_id, scene, sdf, seed)

    used = set()
    refs = run_independent_cohort(config, safety, mixed_sampler, tmp_path, 'reference',
                                  seed=23, count=4, budget=300, used_geometries=used)
    safe = [g for g in refs if g.report['label'] == 'safe']
    assert sorted(g.scene.scenario for g in safe) == ['detour', 'detour', 'nonblocking', 'nonblocking']
    assert len(refs) == 8
    before = used.copy()
    for split in ('calibration', 'generalization_test'):
        draws = run_independent_cohort(config, safety, mixed_sampler, tmp_path, split,
                                       seed=23, count=32, budget=64, used_geometries=used,
                                       obstacle_fault=True)
        assert len(draws) == 32
        assert {g.scene.scenario for g in draws} == {'detour', 'nonblocking'}
        rows = [json.loads(line) for line in (tmp_path / f'{split}.jsonl').read_text().splitlines()]
        assert all(row['selected'] for row in rows)
        for g, row in zip(draws, rows, strict=True):
            assert g.scene.geometry_id not in before and len(g.scene.circles) == 1
            if g.scene.scenario == 'nonblocking':
                assert g.report['label'] == 'safe'
                expected = rasterize_sdf(g.scene if row['obstacle_visible'] else
                                         replace(g.scene, circles=np.empty((0, 3))), config.grid)
                np.testing.assert_array_equal(g.sdf, expected)
        before = used.copy()


def test_clear_mixture_reserves_quota_without_filtering_primaries(tmp_path):
    config, safety = settings()
    used = set()
    refs = run_independent_cohort(config, safety, sample, tmp_path, 'reference',
                                  seed=23, count=4, budget=300, used_geometries=used, regime='mixed')
    assert len(refs) == 8
    assert sum(g.scene.scenario == 'clear' for g in refs) == 2
    assert all(g.report['label'] == 'safe' for g in refs if not len(g.scene.circles))
    before = used.copy()

    def failed(*args):
        raise FloatingPointError('test failure')

    for split in ('calibration', 'generalization_test'):
        draws = run_independent_cohort(config, safety, failed, tmp_path, split, seed=23,
                                       count=12, budget=24, used_geometries=used,
                                       obstacle_fault=True, regime='mixed')
        assert len(draws) == 12 and all(g.report['label'] == 'unavailable' for g in draws)
        assert sum(not len(g.scene.circles) for g in draws) == 3
        assert not before.intersection(g.scene.geometry_id for g in draws)
        rows = [json.loads(line) for line in (tmp_path / f'{split}.jsonl').read_text().splitlines()]
        assert all(row['selected'] and not row['obstacle_visible'] for row in rows if not row['circles'])
        before = used.copy()


def test_counterfactual_quota_keeps_both_directions_and_clear_controls(tmp_path):
    from backend.experiments.local_sdf_independent.counterfactual_reference import counterfactual_replay_eligible
    from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
    config, safety = settings()
    config = replace(config, dataset=replace(config.dataset, include_nonblocking=True))
    used = set()

    def primary(scene_id, scene, sdf, seed):
        x, y = build_reference_spline(scene, 8., 0., 0., 0.)
        u = np.linspace(0, 1, 33)
        return np.column_stack((x(u), y(u)))

    def builder(g, *, bend, cubic):
        target = 'safe' if g.report['label'] == 'unsafe' else 'unsafe'
        for amplitude in (-2.5, -2., -1.65, 1.65, 2., 2.5, 3., -3.):
            x, y = build_reference_spline(g.scene, 8., amplitude, 0., 0., bend=bend, cubic=cubic)
            u = np.linspace(0, 1, 33)
            path = np.column_stack((x(u), y(u)))
            diagnostics, report = run_generated_path_validation(path, g.scene, config, safety)
            if counterfactual_replay_eligible(report, 0., safety, target_label=target,
                                              diagnostics=diagnostics, scene=g.scene):
                return replace(g, scene_id=g.scene_id+'-counterfactual', path=path,
                               diagnostics=diagnostics, report=report, embedding_delta=(.5,),
                               counterfactual_of=g.scene_id), {'status': 'validated', 'replay_xy_rms_m': 0.}
        return None, {'status': 'no_target'}

    refs = run_independent_cohort(config, safety, primary, tmp_path, 'reference', seed=23,
                                  count=4, budget=400, used_geometries=used, regime='mixed',
                                  counterfactual_pairs=4, counterfactual_builder=builder)
    derived = [g for g in refs if g.counterfactual_of is not None]
    assert len(refs) == 10 and len(derived) == 4
    assert sum(g.scene.scenario == 'clear' for g in refs) == 2
    directions = []
    for g in derived:
        parent = next(p for p in refs if p.scene_id == g.counterfactual_of)
        assert parent.scene is g.scene and parent.seed == g.seed
        directions.append((parent.report['label'], g.report['label']))
    assert sorted(directions) == [('safe', 'unsafe')]*2 + [('unsafe', 'safe')]*2
    receipt = json.loads((tmp_path / 'reference_receipt.json').read_text())
    assert receipt['counterfactual_pairs'] == 4 and receipt['selected'] == {'safe': 6, 'unsafe': 4}
    rows = [json.loads(line) for line in (tmp_path / 'reference.jsonl').read_text().splitlines()]
    assert all(r['obstacle_visible'] for r in rows if r['selected'] and r['circles'])
    before = used.copy()
    test = run_independent_cohort(config, safety, primary, tmp_path, 'generalization_test', seed=23,
                                  count=12, budget=24, used_geometries=used, regime='mixed')
    assert all(not g.embedding_delta and g.scene.geometry_id not in before for g in test)
    with pytest.raises(ValueError, match='Counterfactual pair quota'):
        run_independent_cohort(config, safety, primary, tmp_path, 'calibration', seed=23,
                               count=4, budget=8, used_geometries=used, regime='mixed',
                               counterfactual_pairs=4, counterfactual_builder=builder)
