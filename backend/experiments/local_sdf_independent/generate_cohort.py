"""H1: independent obstacle scenes and original frozen-model generations."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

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
                **g.report)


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
                           regime: str = 'obstacle') -> list[Generation]:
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
    clear_draws = (scenario_rng.permutation(np.arange(count) < count//4)
                   if regime == 'mixed' and not references else None)
    safe_selected = Counter()
    accepted, rows, labels, selected = [], [], Counter(), Counter()
    duplicate = 0
    fault_counts = {'visible': Counter(), 'hidden': Counter(), 'clear': Counter()}
    x_range, y_range, r_range = ((FAULT_X_FRACTION, FAULT_Y_M, FAULT_RADIUS_M)
                                 if obstacle_fault else (OBSTACLE_X_FRACTION, OBSTACLE_Y_M, OBSTACLE_RADIUS_M))
    for attempt in range(budget):
        scenario = 'clear' if regime == 'clear' else 'detour'
        if regime == 'mixed':
            clear = scenario_rng.random() < .25 if references else clear_draws[len(accepted)]
            if clear:
                scenario = 'clear'
        if scenario != 'clear' and nonblocking and scenario_rng.integers(2):
            scenario = 'nonblocking'
        scene = run_local_scene_generation(scene_rng, scenario, config.dataset,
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
        if scenario == 'detour':
            ox = scene.goal[0] * scene_rng.uniform(*x_range)
            center = road_y + road_displacement(ox, scene.goal[0], curvature, sweep)
            circle = np.array([[ox, center + scene_rng.uniform(*y_range),
                                scene_rng.uniform(*r_range)]])
            scene = replace(scene, circles=circle)
        hidden = scenario != 'clear' and obstacle_fault and bool(fault_rng.integers(2))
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
        if references and label == 'safe':
            keep = keep and safe_selected[scenario] < safe_quotas[scenario]
        rows.append(dict(generation_record(g), selected=keep, anchor_label=label,
                         obstacle_visible=visibility == 'visible'))
        if keep:
            accepted.append(g)
            if references:
                selected[label] += 1
                if label == 'safe':
                    safe_selected[scenario] += 1
        if len(accepted) == count * (2 if references and regime != 'clear' else 1):
            break
    complete = len(accepted) == count * (2 if references and regime != 'clear' else 1)
    publish_jsonl(output / f'{split}.jsonl', rows)
    publish_record(output / f'{split}_receipt.json', dict(complete=complete, requested=count,
                   attempts=len(rows)+duplicate, duplicate_geometries=duplicate, labels=dict(labels),
                   selected=dict(selected), completed=len(accepted),
                   safe_selected_by_scenario=dict(safe_selected),
                   selected_by_scenario=dict(Counter(g.scene.scenario for g in accepted)),
                   visibility_labels={name: dict(counts) for name, counts in fault_counts.items()}))
    if not complete:
        raise ValueError(f'{split}: insufficient yield; labels={dict(labels)}, selected={dict(selected)}; '
                         'see cohort receipt; no manufactured failures or relaxed criteria')
    return accepted
