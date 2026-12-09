"""Offline boundary-projection ablation on an existing independent POC run."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_independent.plot_final_references import (
    run_plot_final_references,
)
from backend.experiments.local_sdf_independent.project_boundaries import (
    run_boundary_projection,
)
from backend.experiments.local_sdf_safety.read_safety_dataset import restore_scene
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.storage import parse_json, publish_jsonl, publish_record
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig

POLICIES = ('minimum', 'strength_075', 'strength_080', 'strength_090', 'strength_100', 'physical_gate')
MAX_ROW_BYTES = 1024 * 1024
MAX_COHORT_BYTES = 128 * 1024 * 1024


def _read_object(path: Path) -> dict:
    with path.open('rb') as stream:
        value = parse_json(stream.read(MAX_ROW_BYTES + 1), maximum_bytes=MAX_ROW_BYTES)
    if not isinstance(value, dict):
        raise ValueError('Expected JSON object')
    return value


def _read_rows(path: Path, count: int, *, exact: bool = True) -> dict:
    rows = {}
    with path.open('rb') as stream:
        while line := stream.readline(MAX_ROW_BYTES + 1):
            row = parse_json(line, maximum_bytes=MAX_ROW_BYTES)
            if not isinstance(row, dict) or row['scene_id'] in rows or len(rows) >= count:
                raise ValueError('Invalid or duplicate cohort row')
            rows[row['scene_id']] = row
    if exact and len(rows) != count:
        raise ValueError('Incomplete cohort')
    return rows


def _evaluate(path, report, scene, config, safety, smoothness):
    if path is None:
        if report is not None and (report['label'] != 'unavailable' or report['dynamic_feasible']):
            raise ValueError('Missing path with resolved physical outcome')
        before = None if report is None else {key: report[key] for key in (
            'label', 'dynamic_feasible', 'failure_types')}
        return dict(before=before, after=None, projected_trajectory=None, rms_change_m=None)
    path = np.asarray(path, dtype=np.float64)
    _, before = run_generated_path_validation(path, scene, config, safety)
    if any(before[key] != report[key] for key in ('label', 'dynamic_feasible', 'failure_types')):
        raise ValueError('Stored path labels do not reproduce with current validator')
    projected = run_boundary_projection(path, scene.goal, scene.speed, config.dataset.dt,
                                        smoothness=smoothness)
    _, after = run_generated_path_validation(projected, scene, config, safety)
    return dict(before=before, after=after, projected_trajectory=projected.tolist(),
                rms_change_m=float(np.sqrt(np.mean(np.sum((projected - path)**2, axis=1)))))


def _summary(rows):
    def feasible(report):
        return report is not None and report['label'] == 'safe' and report['dynamic_feasible']

    def safe(report):
        return report is not None and report['label'] == 'safe'

    n = len(rows)
    before = [r['before'] for r in rows]
    after = [r['after'] for r in rows]
    projected = [r for r in rows if r['after'] is not None]
    return dict(total_n=n, projected_n=len(projected), missing_n=n-len(projected),
                safe_before_n=sum(map(safe, before)), safe_after_n=sum(map(safe, after)),
                feasible_safe_before_n=sum(map(feasible, before)),
                feasible_safe_after_n=sum(map(feasible, after)),
                feasible_safe_after_rate=sum(map(feasible, after))/n if n else None,
                safe_to_non_safe_n=sum(safe(a) and not safe(b) for a, b in zip(before, after, strict=True)),
                feasible_to_non_feasible_n=sum(feasible(a) and not feasible(b)
                                               for a, b in zip(before, after, strict=True)),
                failure_types_before=dict(Counter(reason for p in before if p is not None
                                                  for reason in p['failure_types'])),
                failure_types_after=dict(Counter(reason for p in after if p is not None
                                                 for reason in p['failure_types'])),
                mean_rms_change_m=float(np.mean([r['rms_change_m'] for r in projected])) if projected else None)


def run_boundary_projection_evaluation(source: Path, output: Path, *, repair_policy: str = 'minimum',
                                       smoothness: float = 0., export_final: bool = False) -> dict:
    """Evaluate every nominal path and every flagged repair, including abstentions.

    Never modifies the run, recomputes signatures, or chooses steering. Final
    export is a validated reference artifact, not MPC execution.
    """
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Projection output must be separate from source run')
    if output.exists() or repair_policy not in POLICIES or not np.isfinite(smoothness) or not 0 <= smoothness <= 1000:
        raise ValueError('Invalid projection output or options')
    if _read_object(source / 'status.json')['status'] != 'complete':
        raise ValueError('Source experiment is not complete')
    manifest = _read_object(source / 'comparison.json')['artifacts']
    repair_file = ('repairs.jsonl' if repair_policy == 'minimum'
                   else f'repair_ablation/{repair_policy}/repairs.jsonl')
    inputs = ('experiment.json', 'generalization_test.jsonl', repair_file)
    if export_final:
        inputs += ('reference.jsonl',)
    if any((source / name).stat().st_size > MAX_COHORT_BYTES for name in inputs):
        raise ValueError('Source artifact exceeds projection byte budget')
    hashes = {name: calculate_file_sha256(source / name) for name in inputs}
    if any(hashes[name] != manifest.get(name) for name in inputs):
        raise ValueError('Source artifact checksum mismatch')
    experiment = _read_object(source / 'experiment.json')
    count = experiment['settings']['test']
    if experiment['schema'] != 'local-sdf-independent-poc-v1' or type(count) is not int or not 1 <= count <= 2000:
        raise ValueError('Unsupported source experiment')
    expected_strength = None
    if export_final:
        expected_strength = ({'strength_075': .75, 'strength_080': .8,
                              'strength_090': .9, 'strength_100': 1.}.get(repair_policy)
                             if repair_policy != 'minimum' else experiment['settings'].get('final_strength'))
        if (smoothness != 10. or not isinstance(expected_strength, (int, float))
                or not 0 <= expected_strength <= 1):
            raise ValueError('Final export requires a finite fixed strength in [0, 1] and smoothness=10')
    config = LocalDatasetConfig.from_record(experiment['nominal_config'])
    safety = SafetySettings(**experiment['safety'])
    if config.dataset.experiment_mode != 'wide_detour':
        raise ValueError('Projection assumes aligned wide-detour initial state')
    primary = _read_rows(source / 'generalization_test.jsonl', count)
    repairs = _read_rows(source / repair_file, count)
    anchors = _read_rows(source / 'reference.jsonl', 10000, exact=False) if export_final else {}
    if primary.keys() != repairs.keys():
        raise ValueError('Repair and nominal cohort IDs differ')
    nominal_rows, repaired_rows, final_rows = [], [], []
    for scene_id, row in primary.items():
        repair = repairs[scene_id]
        if (row['geometry_id'] != repair['geometry_id'] or row['seed'] != repair['seed']
                or row['trajectory'] != repair['original_trajectory']):
            raise ValueError('Repair and nominal primary mismatch')
        scene = restore_scene(row)
        identity = dict(scene_id=scene_id, geometry_id=row['geometry_id'], seed=row['seed'])
        nominal = dict(identity, **_evaluate(row['trajectory'], row, scene, config, safety, smoothness))
        nominal_rows.append(nominal)
        selected = None
        if repair['flagged'] is True:
            # A failed repair is an abstention, not an original path to project.
            accepted = repair['status'] == 'signature_accepted'
            if accepted != (repair['repaired_trajectory'] is not None and repair['repaired'] is not None):
                raise ValueError('Repair status and output disagree')
            if export_final and accepted:
                schedule = repair['selected_schedule']
                if (schedule['times'] != [0., 1.] or schedule['interpolation'] != 'smoothstep'
                        or len(schedule['strengths']) != 2
                        or not np.allclose(schedule['strengths'], [expected_strength]*2, rtol=0, atol=1e-12)
                        or not np.isclose(schedule['integrated_strength'], expected_strength, rtol=0, atol=1e-12)):
                    raise ValueError('Final repair schedule is not the declared fixed strength')
            repaired_rows.append(dict(identity, repair_status=repair['status'],
                                      original_label=row['label'], selected_schedule=repair['selected_schedule'],
                                      **_evaluate(repair['repaired_trajectory'] if accepted else None,
                                                  repair['repaired'] if accepted else None,
                                                  scene, config, safety, smoothness)))
            selected = repaired_rows[-1] if accepted else None
        elif repair['flagged'] is False and repair['status'] == 'unchanged':
            selected = nominal
        if export_final:
            # Failed repair, unscorable detection and physical rejection
            # never fall back to the original reference.
            validation = None if selected is None else selected['after']
            admissible = (validation is not None and validation['label'] == 'safe'
                          and validation['dynamic_feasible'])
            final_rows.append(dict(identity, original_label=row['label'], flagged=repair['flagged'],
                                   repair_status=repair['status'], selected_schedule=repair['selected_schedule'],
                                   validation=validation, status='validated' if admissible else 'abstained',
                                   reference=selected['projected_trajectory'] if admissible else None))
    # Keep non-emitted repairs in the denominator; separate collision repair from
    # improvements caused solely by output-space projection.
    unsafe = [r for r in repaired_rows if r['original_label'] == 'unsafe']
    nominal_safe = [r for r in nominal_rows if r['before'] is not None and r['before']['label'] == 'safe']
    report = dict(schema='local-sdf-boundary-projection-v1', source=str(source),
                  input_sha256=hashes, repair_policy=repair_policy, smoothness=smoothness,
                  model_revision=experiment['model_revision'], source_seed=experiment['settings']['seed'],
                  weights_sha256=experiment['weights_sha256'],
                  code_sha256={str(p.name): calculate_file_sha256(p) for p in
                               (Path(__file__), Path(__file__).with_name('project_boundaries.py'))},
                  validator_sha256=calculate_file_sha256(Path(__file__).parents[1] /
                                                         'local_sdf_safety/validate_generated_path.py'),
                  nominal=_summary(nominal_rows), nominal_original_safe=_summary(nominal_safe),
                  flagged=_summary(repaired_rows),
                  flagged_unsafe=_summary(unsafe),
                  scope='offline output projection; not CoDRe steering, MPC execution or conformal output coverage')
    output.mkdir(parents=True, exist_ok=False)
    publish_jsonl(output / 'nominal_projection.jsonl', nominal_rows)
    publish_jsonl(output / 'repaired_projection.jsonl', repaired_rows)
    if export_final:
        validated = [r for r in final_rows if r['status'] == 'validated']
        unsafe = [r for r in final_rows if r['original_label'] == 'unsafe']
        recovered = sum(r['flagged'] is True and r['original_label'] == 'unsafe' for r in validated)
        report['final'] = dict(fixed_strength=expected_strength, total_n=count,
                               validated_n=len(validated), abstained_n=count-len(validated),
                               validated_rate=len(validated)/count, original_unsafe_n=len(unsafe),
                               repaired_unsafe_n=recovered,
                               unsafe_to_feasible_safe_rate=recovered/len(unsafe) if unsafe else None)
        publish_jsonl(output / 'final_references.jsonl', final_rows)
        visual = 'successful_repairs_with_anchors.png'
        run_plot_final_references(primary, repairs, final_rows, anchors, output / visual,
                                  strength=expected_strength, smoothness=smoothness,
                                  footprint_radius=config.vehicle.footprint_radius)
        report['code_sha256']['plot_final_references.py'] = calculate_file_sha256(
            Path(__file__).with_name('plot_final_references.py'))
        report['output_sha256'] = {name: calculate_file_sha256(output / name) for name in (
            'nominal_projection.jsonl', 'repaired_projection.jsonl', 'final_references.jsonl', visual)}
        report['scope'] = 'fixed-strength CoDRe and offline validated reference export; no MPC or conformal output coverage'
    publish_record(output / 'comparison.json', report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repair-policy', choices=POLICIES, default='minimum')
    parser.add_argument('--smoothness', type=float, default=0.,
                        help='Nonnegative third-difference penalty; 0 is boundary-only')
    parser.add_argument('--export-final', action='store_true',
                        help='Export only physically validated references from a fixed strength in [0, 1]')
    args = parser.parse_args(argv)
    print(json.dumps(run_boundary_projection_evaluation(args.run, args.output,
                                                        repair_policy=args.repair_policy,
                                                        smoothness=args.smoothness, export_final=args.export_final),
                     indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
