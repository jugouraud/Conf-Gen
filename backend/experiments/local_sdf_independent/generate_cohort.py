"""H1: independent obstacle scenes and original frozen-model generations."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_independent.counterfactual_reference import (
    contrast_safety, counterfactual_quotas, counterfactual_replay_eligible, pair_contrast,
    stress_scene, stress_scene_settings, strong_pair_eligible,
)
from backend.experiments.local_sdf_safety.sample_safety_pairs import (
    Generation,
    generate_model_reference,
)
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.generate_local_scenes import (
    rasterize_sdf,
    road_displacement,
    run_local_scene_generation,
    wide_road_shape,
)
from backend.src.trajectory_flow.sample_local_references import nominal_lateral

# Shared late, positive-lateral obstacle stress population. The failed reference
# run showed substantially more collisions here; all splits still use it unchanged.
OBSTACLE_X_FRACTION = (.60, .65)
OBSTACLE_Y_M = (.30, .55)
OBSTACLE_RADIUS_M = (.50, .70)

# In-distribution obstacle geometry for the controlled conditioning fault.
FAULT_X_FRACTION = (.45, .55)
FAULT_Y_M = (.10, .25)
FAULT_RADIUS_M = (.40, .55)


def generation_record(g: Generation) -> dict:
    """Retain physical geometry and original XY; caller records raster visibility."""
    s = g.scene
    return dict(scene_id=g.scene_id, geometry_id=s.geometry_id, seed=g.seed,
                origin=list(s.frame.origin), heading=s.frame.heading, polygon=s.polygon.tolist(),
                circles=s.circles.tolist(), goal=s.goal.tolist(), speed=s.speed, scenario=s.scenario,
                sdf_available=g.sdf is not None, trajectory=None if g.path is None else g.path.tolist(),
                **({'embedding_delta': g.embedding_delta, 'counterfactual_of': g.counterfactual_of}
                   if g.counterfactual_of is not None else {}), **g.report)


def anchor_label(g: Generation, safety, *, bend: float = 0., cubic: float = 0.) -> str | None:
    """Selection only: feasible nominal safe, wide safe, or obstacle collision."""
    report = g.report
    if not report['dynamic_feasible'] or g.path is None or g.diagnostics is None:
        return None
    clear = len(g.scene.circles) == 0
    direct_allowed = clear or g.scene.scenario == 'nonblocking'
    # Measure obstacle detours relative to the road-aware nominal spline.
    u = np.linspace(0., 1., len(g.path))
    nominal_y = nominal_lateral(g.scene.goal[1], bend, u, cubic=cubic)
    if (report['label'] == 'safe' and report['clearance_lower_m'] >= safety.safe_margin
            and (direct_allowed or np.max(np.abs(g.path[:, 1] - nominal_y)) >= safety.minimum_safe_detour_m)):
        return 'safe'
    if clear:
        return None  # No artificial obstacle-free unsafe references.
    if report['label'] == 'unsafe' and report['clearance_upper_m'] <= -safety.unsafe_margin:
        center, radius = g.scene.circles[0, :2], g.scene.circles[0, 2]
        # A sampled point on the existing cubic is a witness of obstacle overlap,
        # not merely a road-boundary violation or a lower-bound warning.
        obstacle_upper = (np.linalg.norm(g.diagnostics.dense - center, axis=1).min()
                          - radius - g.diagnostics.radius + g.diagnostics.guard)
        if obstacle_upper <= -safety.unsafe_margin:
            return 'unsafe'
    return None


def safe_scenario_quotas(count: int, include_nonblocking: bool, regime: str) -> dict[str, int]:
    """Clear anchors occupy one quarter of the two-class bank (rounded down)."""
    if regime == 'clear':
        return {'clear': count}
    clear = count//2 if regime == 'mixed' else 0
    obstacle = count-clear
    nonblocking = obstacle//2 if include_nonblocking else 0
    return {'clear': clear, 'detour': obstacle-nonblocking, 'nonblocking': nonblocking}


def run_independent_cohort(config, safety, sampler, output: Path, split: str, *,
                           seed: int, count: int, budget: int,
                           used_geometries: set[str], obstacle_fault: bool = False,
                           regime: str = 'obstacle', counterfactual_pairs: int = 0,
                           counterfactual_builder=None, strong_contrast: bool = False) -> list[Generation]:
    """Reference: count per class. Other splits: count unconditional primary draws.

    Reserve every attempted geometry across splits, including rejected references.
    A duplicate geometry consumes budget but never produces an overlapping row.
    No seed retries or class-based selection in calibration/test. Fault mode
    assigns a hidden obstacle independently of the physical scene and seed.
    Output is a record of every generated candidate, plus an explicit completeness receipt.
    """
    if split not in ('reference', 'calibration', 'generalization_test'):
        raise ValueError('Unknown independent cohort')
    if not 1 <= count <= 5000 or not count <= budget <= 10000:
        raise ValueError('Invalid cohort count or budget')
    if regime not in ('obstacle', 'clear', 'mixed') or (regime == 'clear' and obstacle_fault):
        raise ValueError('Invalid physical scene regime or fault mode')
    entropy = [seed, ('reference', 'calibration', 'generalization_test').index(split)]
    if regime == 'clear':
        entropy.append(1)  # Preserve existing obstacle RNG stream exactly.
    elif regime == 'mixed':
        entropy.append(2)
    streams = np.random.SeedSequence(entropy).spawn(3)
    scene_rng, seed_rng, fault_rng = map(np.random.default_rng, streams)
    references = split == 'reference'
    nonblocking = regime != 'clear' and config.dataset.include_nonblocking
    if nonblocking and references and count < (3 if regime == 'mixed' else 2):
        raise ValueError('Reference bank too small for the requested safe scenario quotas')
    scenario_rng = np.random.default_rng(np.random.SeedSequence([*entropy, 3]))
    safe_quotas = safe_scenario_quotas(count, nonblocking, regime)
    if (type(counterfactual_pairs) is not int or counterfactual_pairs not in (0, count)
            or (counterfactual_pairs and (not references or regime == 'clear' or counterfactual_builder is None))
            or (not counterfactual_pairs and counterfactual_builder is not None)):
        raise ValueError('Counterfactual pair quota must equal the reference count in a two-class regime')
    if strong_contrast and not counterfactual_pairs:
        raise ValueError('Strong pair contrast requires counterfactual references')
    pair_safety = contrast_safety(safety, strong_contrast)
    pair_quotas = counterfactual_quotas(count, nonblocking, regime) if counterfactual_pairs else {}
    pair_selected = Counter()
    target_total = (2*count+pair_quotas['clear'] if counterfactual_pairs else
                    count*(2 if references and regime != 'clear' else 1))
    stress_rng = np.random.default_rng(np.random.SeedSequence([*entropy, 4]))
    stress_settings = stress_scene_settings(config.dataset) if counterfactual_pairs else None
    paired = 0
    pair_attempts = []
    stress_rejected = 0
    clear_draws = (scenario_rng.permutation(np.arange(count) < count//4)
                   if regime == 'mixed' and not references else None)
    safe_selected = Counter()
    accepted, rows, labels, selected = [], [], Counter(), Counter()
    duplicate = 0
    fault_counts = {'visible': Counter(), 'hidden': Counter(), 'clear': Counter()}
    x_range, y_range, r_range = ((FAULT_X_FRACTION, FAULT_Y_M, FAULT_RADIUS_M)
                                 if obstacle_fault else (OBSTACLE_X_FRACTION, OBSTACLE_Y_M, OBSTACLE_RADIUS_M))
    for attempt in range(budget):
        stress = False
        scenario = 'clear' if regime == 'clear' else 'detour'
        if counterfactual_pairs:
            pending = [name for name, quota in pair_quotas.items() if pair_selected[name] < quota]
            scenario = str(scenario_rng.choice(pending))
            stress = scenario == 'detour'
        else:
            if regime == 'mixed':
                clear = scenario_rng.random() < .25 if references else clear_draws[len(accepted)]
                if clear:
                    scenario = 'clear'
            if scenario != 'clear' and nonblocking and scenario_rng.integers(2):
                scenario = 'nonblocking'
        scene = run_local_scene_generation(scene_rng, scenario,
                                           stress_settings if counterfactual_pairs and scenario != 'clear' else config.dataset,
                                           int(scene_rng.choice((-1, 1))))
        if scene.geometry_id in used_geometries:
            duplicate += 1
            continue
        used_geometries.add(scene.geometry_id)
        # Both visibility states share the same road-relative obstacle law.
        curvature = sweep = 0.
        road_y = (scene.polygon[:, 1].min() + scene.polygon[:, 1].max()) / 2
        if config.dataset.curvature != (0., 0.):
            road_y, _, curvature, sweep = wide_road_shape(scene.polygon)
        bend = .5*curvature*scene.goal[0]**2
        cubic = sweep*scene.goal[0]**2/3
        if stress:
            geometry = scene.geometry_id
            scene, stress_kind = stress_scene(scene, config, pair_safety, stress_rng, road_y, curvature, sweep)
            if scene is None:
                stress_rejected += 1
                pair_attempts.append(dict(geometry_id=geometry, stress=stress_kind, status='invalid_stress_geometry'))
                continue
        elif scenario == 'detour':
            ox = scene.goal[0] * scene_rng.uniform(*x_range)
            center = road_y + road_displacement(ox, scene.goal[0], curvature, sweep)
            circle = np.array([[ox, center + scene_rng.uniform(*y_range),
                                scene_rng.uniform(*r_range)]])
            scene = replace(scene, circles=circle)
        hidden = not counterfactual_pairs and scenario != 'clear' and obstacle_fault and bool(fault_rng.integers(2))
        # Keep the real obstacle in scene for validation and context KNN. Only
        # the model input raster loses the obstacle; the road remains visible.
        sdf = (rasterize_sdf(replace(scene, circles=np.empty((0, 3))), config.grid)
               if hidden else None)
        g = generate_model_reference(scene, f'{split}-{attempt:06d}',
                                     int(seed_rng.integers(2**32)), config, safety, sampler, sdf=sdf)
        labels[g.report['label']] += 1
        visibility = 'clear' if scenario == 'clear' else 'hidden' if hidden else 'visible'
        fault_counts[visibility][g.report['label']] += 1
        label = anchor_label(g, safety, bend=bend, cubic=cubic) if references else None
        keep = not references or (label is not None and selected[label] < count)
        derived = None
        if counterfactual_pairs:
            expected = 'unsafe' if scenario == 'detour' else 'safe'
            primary_safety = safety if scenario == 'clear' else pair_safety
            label = expected if counterfactual_replay_eligible(
                g.report, 0., primary_safety, target_label=expected, diagnostics=g.diagnostics, scene=g.scene) else None
            keep = label is not None and scenario == 'clear'
            if scenario != 'clear':
                fit = {'status': 'primary_not_'+('strong_' if strong_contrast else '')+expected}
                if label is not None:
                    derived, fit = counterfactual_builder(g, bend=bend, cubic=cubic)
                    target = 'safe' if expected == 'unsafe' else 'unsafe'
                    if derived is not None and not (
                            derived.scene is g.scene and derived.seed == g.seed
                            and derived.scene_id != g.scene_id and derived.counterfactual_of == g.scene_id
                            and np.array_equal(derived.sdf, g.sdf) and derived.embedding_delta
                            and counterfactual_replay_eligible(derived.report, fit.get('replay_xy_rms_m'), pair_safety,
                                target_label=target, diagnostics=derived.diagnostics, scene=g.scene)):
                        derived, fit = None, dict(fit, status='replay_not_eligible_opposite_anchor')
                    if derived is not None:
                        metrics = pair_contrast(g.path, derived.path, primary_label=expected)
                        fit = dict(fit, replay_pair_contrast=metrics)
                        if strong_contrast and not strong_pair_eligible(metrics):
                            derived, fit = None, dict(fit, status='replay_pair_contrast_insufficient')
                keep = derived is not None
                pair_attempts.append(dict(fit, geometry_id=g.scene.geometry_id, scene_id=g.scene_id,
                                          scenario=scenario, direction=expected+'_to_'+('safe' if expected == 'unsafe' else 'unsafe'),
                                          selected=keep, paired=keep))
        elif references and label == 'safe':
            keep = keep and safe_selected[scenario] < safe_quotas[scenario]
        rows.append(dict(generation_record(g), selected=keep, anchor_label=label,
                         obstacle_visible=visibility == 'visible',
                         **({'stress_type': stress_kind} if stress else {})))
        if keep:
            accepted.append(g)
            if references:
                selected[label] += 1
                if label == 'safe':
                    safe_selected[scenario] += 1
            if counterfactual_pairs:
                pair_selected[scenario] += 1
            if derived is not None:
                accepted.append(derived)
                opposite = derived.report['label']
                selected[opposite] += 1
                if opposite == 'safe':
                    safe_selected[scenario] += 1
                paired += 1
                rows.append(dict(generation_record(derived), selected=True, anchor_label=opposite,
                                 obstacle_visible=True))
        if len(accepted) == target_total:
            break
    complete = (len(accepted) == target_total and paired == counterfactual_pairs
                and (not counterfactual_pairs or all(pair_selected[s] == q for s, q in pair_quotas.items())))
    publish_jsonl(output / f'{split}.jsonl', rows)
    if counterfactual_pairs:
        publish_jsonl(output / 'counterfactual_attempts.jsonl', pair_attempts)
    publish_record(output / f'{split}_receipt.json', dict(complete=complete, requested=count,
                   attempts=len(rows)-paired+duplicate+stress_rejected, duplicate_geometries=duplicate,
                   labels=dict(labels), selected=dict(selected), completed=len(accepted),
                   safe_selected_by_scenario=dict(safe_selected),
                   selected_by_scenario=dict(Counter(g.scene.scenario for g in accepted)),
                   visibility_labels={name: dict(counts) for name, counts in fault_counts.items()},
                   **({'counterfactual_pairs_requested': counterfactual_pairs, 'counterfactual_pairs': paired,
                       'stress_rejected_before_generation': stress_rejected,
                       'pair_quotas_including_clear_controls': pair_quotas, 'pair_selected': dict(pair_selected),
                       'strong_pair_contrast': strong_contrast,
                       'counterfactual_status': dict(Counter(r['status'] for r in pair_attempts))}
                      if counterfactual_pairs else {})))
    if not complete:
        raise ValueError(f'{split}: insufficient yield; labels={dict(labels)}, selected={dict(selected)}; '
                         'see cohort receipt; no manufactured failures or relaxed criteria')
    return accepted
