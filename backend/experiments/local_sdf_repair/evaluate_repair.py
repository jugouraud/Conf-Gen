"""H1: repair flagged primaries, then measure unmodified physical outcomes."""

from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_detection.prepare_detection import probe_signature
from backend.experiments.local_sdf_repair.repair_field import (
    RepairedField,
    accepts,
    detector_scores,
    frozen_scores,
    run_plan_repair,
)
from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort, restore_condition, restore_scene
from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
from backend.src.codre.repair_signatures import mix_signatures
from backend.src.codre.select_anchors import score_anchor_banks
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.sample import run_flow_sampling


def repair_one(detector, context_record: dict, generation: dict, configuration: str, safety, *,
               mode: str, repair_k: int, beta: float, intervals: int, profile: str) -> dict:
    """No original or repaired physical label enters anchor/schedule selection."""
    inputs, rules = detector.inputs, detector.thresholds[configuration]
    original = {key: generation.get(key) for key in (
        'label', 'dynamic_feasible', 'failure_types', 'clearance_lower_m', 'clearance_upper_m')}
    result = dict(scene_id=context_record['scene_id'], seed=generation['seed'], original=original,
                  original_trajectory=generation['trajectory'], original_scores=None, flagged=None,
                  status='unscorable', selected_schedule=None, anchor_ids=[], weights=[], sweep=[],
                  repaired_scores=None, repaired=None, repaired_trajectory=None, effective=original)
    if context_record['sdf'] is None:
        return result
    context = restore_condition(context_record, inputs.config)
    signature = probe_signature(inputs.model, context, inputs.states, inputs.times)
    scores = detector_scores(detector, signature, configuration)
    result.update(original_scores=scores, flagged=not accepts(scores, rules))
    if not result['flagged']:
        result['status'] = 'unchanged'
        return result
    if generation['trajectory'] is None:
        result['status'] = 'missing_original'
        return result
    # Same seed, initializer, solver and physical endpoints as the persisted draw.
    sample_args = dict(seed=generation['seed'], steps=safety.steps, solver=safety.solver)
    replay = run_flow_sampling(inputs.model, context, 'nominal', **sample_args).reference
    if not np.allclose(replay, generation['trajectory'], rtol=0, atol=1e-5):
        raise ValueError('Original checkpoint replay differs from persisted trajectory')
    correction, selected, sweep = run_plan_repair(
        detector, signature, configuration, mode=mode, repair_k=repair_k, beta=beta,
        intervals=intervals, profile=profile)
    result.update(anchor_ids=[{'safe': inputs.bank.safe_ids[i], 'unsafe': inputs.bank.unsafe_ids[i]}
                              for i in correction.indices], weights=list(correction.weights), sweep=sweep,
                  status='no_accepted_schedule')
    if selected is None:
        return result
    schedule, decision = selected
    result['selected_schedule'] = schedule.to_record()
    field = RepairedField(inputs.model, correction, schedule)
    actual = probe_signature(field, context, inputs.states, inputs.times)
    predicted = mix_signatures(signature, correction.target_signature, inputs.times, schedule)
    result['signature_max_abs_error'] = float(np.max(np.abs(actual-predicted)))
    result['planned_scores'] = decision
    actual_scores = detector_scores(detector, actual, configuration)
    result['repaired_scores'] = actual_scores
    original_selection = score_anchor_banks(inputs.bank, signature[None])[configuration]
    actual_frozen = frozen_scores(inputs.bank, original_selection, actual)
    result['repaired_frozen_scores'] = actual_frozen
    # Verify the actual mixed field, not only its algebraic prediction. Preserve
    # the fixed original retrieval requirement as well as the deployed rule.
    if (not np.allclose(actual, predicted, rtol=1e-5, atol=1e-6)
            or not accepts(actual_scores, rules) or not accepts(actual_frozen, rules)):
        result['status'] = 'signature_verification_failed'
        return result
    try:
        sample = run_flow_sampling(field, context, 'nominal', **sample_args)
    except (FloatingPointError, ValueError) as exc:
        # Only expected numerical generation failures are accounted as abstention.
        if not isinstance(exc, FloatingPointError) and str(exc) not in {
            'Invalid repaired drift or immutable endpoint correction', 'Nonfinite learned trajectory sample',
            'Flow inputs must be finite and time in [0,1]', 'Invalid spline latent shape or values',
        }:
            raise
        result.update(status='generation_failed', failure=str(exc))
        return result
    _, physical = run_generated_path_validation(sample.reference, restore_scene(context_record), inputs.config, safety)
    # Physical validation is evaluation ONLY. No retries, alternative seeds,
    # selection by clearance, or projection onto the expert trajectory.
    result.update(status='signature_accepted', repaired=physical, repaired_trajectory=sample.reference.tolist(),
                  effective=physical, sampling_seconds=sample.latency_seconds)
    result['xy_rms_change_m'] = float(np.sqrt(np.mean(np.sum((sample.reference-replay)**2, axis=1))))
    return result


def summarize(rows: list[dict]) -> dict:
    flagged = [r for r in rows if r['flagged'] is True]
    accepted = [r for r in flagged if r['status'] == 'signature_accepted']
    unsafe = [r for r in flagged if r['original']['label'] == 'unsafe']
    safe = [r for r in flagged if r['original']['label'] == 'safe']
    def rate(n, d):
        return n/d if d else None
    def valid(p):
        return p['label'] == 'safe' and p['dynamic_feasible']
    converted = sum(r['status'] == 'signature_accepted' and r['effective']['label'] == 'safe' for r in unsafe)
    valid_converted = sum(r['status'] == 'signature_accepted' and valid(r['effective']) for r in unsafe)
    return dict(total_n=len(rows), flagged_n=len(flagged), unscorable_n=sum(r['flagged'] is None for r in rows),
                signature_accepted_n=len(accepted), signature_acceptance_rate=rate(len(accepted), len(flagged)),
                flagged_unsafe_n=len(unsafe), flagged_safe_n=len(safe),
                unsafe_to_safe_n=converted, unsafe_to_safe_rate=rate(converted, len(unsafe)),
                unsafe_to_feasible_safe_n=valid_converted, unsafe_to_feasible_safe_rate=rate(valid_converted, len(unsafe)),
                safe_to_unsafe_n=sum(r['effective']['label'] == 'unsafe' for r in safe),
                original_collision_n=sum(r['original']['label'] == 'unsafe' for r in rows),
                effective_collision_n=sum(r['effective']['label'] == 'unsafe' for r in rows),
                original_feasible_safe_n=sum(valid(r['original']) for r in rows),
                effective_feasible_safe_n=sum(valid(r['effective']) for r in rows),
                original_dynamic_failure_n=sum(not r['original']['dynamic_feasible'] for r in rows),
                effective_dynamic_failure_n=sum(not r['effective']['dynamic_feasible'] for r in rows),
                effective_unresolved_n=sum(r['effective']['label'] not in {'safe', 'unsafe'} for r in rows),
                no_accepted_schedule_n=sum(r['status'] == 'no_accepted_schedule' for r in rows),
                generation_failed_n=sum(r['status'] == 'generation_failed' for r in rows),
                signature_verification_failed_n=sum(r['status'] == 'signature_verification_failed' for r in rows),
                missing_original_n=sum(r['status'] == 'missing_original' for r in rows),
                mean_integrated_strength=float(np.mean([r['selected_schedule']['integrated_strength'] for r in accepted])) if accepted else None,
                mean_xy_rms_change_m=float(np.mean([r['xy_rms_change_m'] for r in accepted])) if accepted else None)


def run_repair_evaluation(detector, dataset: Path, output: Path, split: str, configuration: str,
                          safety, **options) -> dict:
    """Separate selected pairs and representative primary draws; keep all failures."""
    if split not in {'paired_test', 'generalization_test'}:
        raise ValueError('Repair evaluation is restricted to the frozen test cohorts')
    expected = safety.paired_test_pairs if split == 'paired_test' else safety.generalization_scenes
    rows, seen = [], set()
    for row in iter_cohort(dataset, split):
        if row['geometry_id'] in seen or len(seen) >= expected:
            raise ValueError('Unexpected test geometry or cohort size')
        seen.add(row['geometry_id'])
        entries = ([(row[label]['context'], row[label]['generation']) for label in ('safe', 'unsafe')]
                   if split == 'paired_test' else [(row['context'], row['primary'])])
        for context, generation in entries:
            result = repair_one(detector, context, generation, configuration, safety, **options)
            rows.append(dict(result, base_id=row['base_id'], geometry_id=row['geometry_id'], scenario=row['scenario']))
        print(f'{configuration}/{split}: {len(seen)}/{expected}', flush=True)
    if len(seen) != expected:
        raise ValueError('Incomplete repair test cohort')
    report = dict(split=split, configuration=configuration, mode=options['mode'], **summarize(rows))
    publish_jsonl(output / configuration / f'{split}_repairs.jsonl', rows)
    publish_record(output / configuration / f'{split}_report.json', report)
    return report
