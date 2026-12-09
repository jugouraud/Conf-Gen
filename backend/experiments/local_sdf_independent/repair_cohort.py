"""H1: mixed-only repair; same query, seed, endpoints and solver."""

from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_detection.prepare_detection import probe_signature
from backend.experiments.local_sdf_repair.evaluate_repair import summarize
from backend.experiments.local_sdf_repair.repair_field import (
    Correction,
    RepairedField,
    accepts,
    schedule_grid,
)
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.codre.build_steering_schedules import build_constant_steering_schedule
from backend.src.codre.repair_signatures import choose_accepted_schedule, mix_signatures
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.sample import run_flow_sampling

# Fixed before evaluation; no tuning on the generalization cohort.
FIXED_STRENGTHS = {'strength_075': .75, 'strength_080': .8, 'strength_090': .9, 'strength_100': 1.}


def _repair(scored, detector, rules, safety, intervals, strength_ablation, fixed_strength):
    g, signature, selection = scored.generation, scored.signature, scored.scores
    original = g.report
    result = dict(scene_id=g.scene_id, geometry_id=g.scene.geometry_id, seed=g.seed, original=original,
                  original_trajectory=None if g.path is None else g.path.tolist(), flagged=None,
                  status='unscorable', effective=original, selected_schedule=None, anchor_ids=[],
                  repaired=None, repaired_trajectory=None)
    policies = ('minimum', *FIXED_STRENGTHS, 'physical_gate') if strength_ablation else ('minimum',)
    if selection is None:
        return dict.fromkeys(policies, result)
    result['flagged'] = not accepts((selection.safe, selection.unsafe), rules)
    if not result['flagged']:
        return dict.fromkeys(policies, dict(result, status='unchanged'))
    if g.path is None:
        return dict.fromkeys(policies, dict(result, status='missing_original'))
    index = selection.nearest_safe
    target = detector.safe.signatures[index]
    correction = Correction('mixed', (index,), (1.,), (detector.safe.contexts[index],), (), target)
    result['anchor_ids'] = [detector.safe.ids[index]]
    # Context KNN is independent of the signature, hence unchanged by steering.
    def score(value):
        local = detector.score(g, value)
        return local.safe, local.unsafe

    schedules = (schedule_grid(intervals, 'constant', detector.times) if fixed_strength is None
                 else (build_constant_steering_schedule(fixed_strength, 'constant'),))
    selected = choose_accepted_schedule(signature, target, detector.times, schedules, score,
                                        lambda value: accepts(value, rules))
    candidates = {'minimum': selected}
    if strength_ablation:
        for name, strength in FIXED_STRENGTHS.items():
            schedule = build_constant_steering_schedule(strength, 'constant')
            predicted = mix_signatures(signature, target, detector.times, schedule)
            scores = score(predicted)
            candidates[name] = (schedule, scores) if accepts(scores, rules) else None

    context = detector.context(g)
    args = dict(seed=g.seed, steps=safety.steps, solver=safety.solver)
    replay = None

    def evaluate(candidate):
        nonlocal replay
        if candidate is None:
            return dict(result, status='no_accepted_schedule')
        schedule, predicted_scores = candidate
        row = dict(result, selected_schedule=schedule.to_record(), planned_scores=predicted_scores)
        field = RepairedField(detector.model, correction, schedule)
        # Verify the actual field against its analytical probe interpolation.
        actual = probe_signature(field, context, detector.states, detector.times)
        predicted = mix_signatures(signature, target, detector.times, schedule)
        actual_scores = score(actual)
        row['repaired_scores'] = actual_scores
        if not np.allclose(actual, predicted, rtol=1e-5, atol=1e-6) or not accepts(actual_scores, rules):
            return dict(row, status='signature_verification_failed')
        if replay is None:
            replay = run_flow_sampling(detector.model, context, 'nominal', **args).reference
            if not np.allclose(replay, g.path, rtol=0, atol=1e-5):
                raise ValueError('Original frozen model replay differs from persisted trajectory')
        try:
            sample = run_flow_sampling(field, context, 'nominal', **args)
        except (FloatingPointError, ValueError) as exc:
            if not isinstance(exc, FloatingPointError) and str(exc) not in {
                    'Invalid repaired drift or immutable endpoint correction', 'Nonfinite learned trajectory sample',
                    'Flow inputs must be finite and time in [0,1]', 'Invalid spline latent shape or values'}:
                raise
            return dict(row, status='generation_failed', failure=str(exc))
        _, physical = run_generated_path_validation(sample.reference, g.scene, detector.config, safety)
        return dict(row, status='signature_accepted', repaired=physical, effective=physical,
                    repaired_trajectory=sample.reference.tolist(),
                    xy_rms_change_m=float(np.sqrt(np.mean(np.sum((sample.reference-replay)**2, axis=1)))))

    rows, evaluated = {}, {}
    for name, candidate in candidates.items():
        # Constant schedules with the same amplitude are identical, including seed.
        key = None if candidate is None else candidate[0].integrate_strength()
        if key not in evaluated:
            evaluated[key] = evaluate(candidate)
        rows[name] = evaluated[key]
    if strength_ablation:
        feasible = [row for row in rows.values() if row['status'] == 'signature_accepted'
                    and row['repaired']['label'] == 'safe' and row['repaired']['dynamic_feasible']]
        # Offline equivalent of trying the fixed candidate set in ascending order.
        # Original is retained for outcome accounting only; no reference is released.
        rows['physical_gate'] = (min(feasible, key=lambda row: row['selected_schedule']['integrated_strength'])
                                 if feasible else dict(result, status='no_physical_candidate'))
    return rows


def run_independent_repair(scored, detector, rules, safety, output: Path, *, intervals: int,
                           fixed_strength: float | None = None,
                           strength_ablation: bool = False) -> dict:
    """Baseline plus optional paired strength comparison; at most five repair draws per flag."""
    policies = ('minimum', *FIXED_STRENGTHS, 'physical_gate') if strength_ablation else ('minimum',)
    if fixed_strength is not None and (strength_ablation or not 0 <= fixed_strength <= 1):
        raise ValueError('Fixed final strength must be finite and in [0, 1], without ablation')
    rows = {name: [] for name in policies}
    for g in scored:
        for name, row in _repair(g, detector, rules, safety, intervals, strength_ablation, fixed_strength).items():
            rows[name].append(row)
    report = summarize(rows['minimum'])
    publish_jsonl(output / 'repairs.jsonl', rows['minimum'])
    publish_record(output / 'repair_report.json', report)
    if strength_ablation:
        comparisons = {'minimum': report}
        for name in policies[1:]:
            local = summarize(rows[name])
            if name == 'physical_gate':
                local['no_physical_candidate_n'] = sum(r['status'] == 'no_physical_candidate' for r in rows[name])
                local['any_signature_accepted_n'] = sum(
                    any(rows[policy][i]['status'] == 'signature_accepted' for policy in policies[:-1])
                    for i in range(len(rows[name])))
            publish_jsonl(output / 'repair_ablation' / name / 'repairs.jsonl', rows[name])
            publish_record(output / 'repair_ablation' / name / 'repair_report.json', local)
            comparisons[name] = local
        publish_record(output / 'repair_ablation' / 'comparison.json', comparisons)
        paired = {'total_n': len(scored), 'policies': {}}
        for name in ('minimum', 'strength_090'):
            cohort = rows[name]
            unsafe = [r for r in cohort if r['original']['label'] == 'unsafe']
            def admissible(r):
                return (r['status'] in ('unchanged', 'signature_accepted')
                        and r['effective']['label'] == 'safe' and r['effective']['dynamic_feasible'])
            recovered = sum(admissible(r) for r in unsafe)
            paired['policies'][name] = dict(
                original_unsafe_n=len(unsafe), recovered_n=recovered,
                unsafe_to_feasible_safe_rate=recovered/len(unsafe) if unsafe else None,
                validated_n=sum(admissible(r) for r in cohort),
                abstained_n=sum(not admissible(r) for r in cohort),
                **{key: comparisons[name][key] for key in (
                    'signature_acceptance_rate', 'mean_integrated_strength',
                    'effective_dynamic_failure_n', 'safe_to_unsafe_n')})
        publish_record(output / 'repair_ablation' / 'minimum_vs_fixed_090.json', paired)
        return dict(report, strength_ablation=comparisons, minimum_vs_fixed_090=paired)
    return report
