"""H1: mixed-only repair; same query, seed, endpoints and solver."""

from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_detection.prepare_detection import probe_signature
from backend.experiments.local_sdf_independent.score_context import score_fixed_neighbors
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
from backend.src.codre.repair_signatures import choose_accepted_schedule, mix_signatures
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.sample import run_flow_sampling


def _repair(scored, detector, rules, safety, intervals):
    g, signature, selection = scored.generation, scored.signature, scored.scores
    original = g.report
    result = dict(scene_id=g.scene_id, geometry_id=g.scene.geometry_id, seed=g.seed, original=original,
                  original_trajectory=None if g.path is None else g.path.tolist(), flagged=None,
                  status='unscorable', effective=original, selected_schedule=None, anchor_ids=[],
                  repaired=None, repaired_trajectory=None)
    if selection is None:
        return result
    result['flagged'] = not accepts((selection.safe, selection.unsafe), rules)
    if not result['flagged']:
        return dict(result, status='unchanged')
    if g.path is None:
        return dict(result, status='missing_original')
    index = selection.nearest_safe
    target = detector.safe.signatures[index]
    correction = Correction('mixed', (index,), (1.,), (detector.safe.contexts[index],), (), target)
    result['anchor_ids'] = [detector.safe.ids[index]]
    # Context KNN is independent of steering. Reuse the original selected IDs.
    def score(value):
        local = score_fixed_neighbors(value, detector.safe, detector.unsafe,
                                      selection.safe_indices, selection.unsafe_indices)
        return local.safe, local.unsafe

    schedules = schedule_grid(intervals, 'constant', detector.times)
    selected = choose_accepted_schedule(signature, target, detector.times, schedules, score,
                                        lambda value: accepts(value, rules))
    if selected is None:
        return dict(result, status='no_accepted_schedule')

    context = detector.context(g)
    args = dict(seed=g.seed, steps=safety.steps, solver=safety.solver)
    schedule, predicted_scores = selected
    row = dict(result, selected_schedule=schedule.to_record(), planned_scores=predicted_scores)
    field = RepairedField(detector.model, correction, schedule)
    # Verify the actual field against its analytical probe interpolation.
    actual = probe_signature(field, context, detector.states, detector.times)
    predicted = mix_signatures(signature, target, detector.times, schedule)
    actual_scores = score(actual)
    row['repaired_scores'] = actual_scores
    if not np.allclose(actual, predicted, rtol=1e-5, atol=1e-6) or not accepts(actual_scores, rules):
        return dict(row, status='signature_verification_failed')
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


def run_independent_repair(scored, detector, rules, safety, output: Path, *, intervals: int) -> dict:
    """Choose one minimum signature-accepted constant strength per flag."""
    rows = [_repair(g, detector, rules, safety, intervals) for g in scored]
    report = summarize(rows)
    publish_jsonl(output / 'repairs.jsonl', rows)
    publish_record(output / 'repair_report.json', report)
    return report
