"""Bounded scene-space search with identical seed, pose, track and goal per pair."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import PathDiagnostics, run_generated_path_validation
from backend.src.trajectory_flow.generate_local_scenes import LocalScene, rasterize_sdf
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig

Sampler = Callable[[str, LocalScene, np.ndarray, int], np.ndarray]


@dataclass
class Generation:
    scene: LocalScene
    scene_id: str
    sdf: np.ndarray | None
    seed: int
    path: np.ndarray | None
    diagnostics: PathDiagnostics | None
    report: dict


def scene_identity(base_id: str, circles: np.ndarray) -> str:
    return base_id + "-" + sha256(np.asarray(circles, dtype="<f8").tobytes()).hexdigest()


def generate_model_reference(scene: LocalScene, base_id: str, seed: int, config: LocalDatasetConfig,
                             settings: SafetySettings, sampler: Sampler, *, sdf: np.ndarray | None = None) -> Generation:
    """Sampler owns frozen inference; all recorded paths are original outputs."""
    scene_id = scene_identity(base_id, scene.circles)
    try:
        sdf = rasterize_sdf(scene, config.grid) if sdf is None else sdf
    except ValueError:
        return Generation(scene, scene_id, None, seed, None, None,
                          {"label": "unavailable", "failure_types": ["invalid_sdf"], "dynamic_feasible": False})
    try:
        path = np.asarray(sampler(scene_id, scene, sdf, seed), dtype=np.float64)
    except FloatingPointError:
        return Generation(scene, scene_id, sdf, seed, None, None,
                          {"label": "unavailable", "failure_types": ["generation_failure"], "dynamic_feasible": False})
    except ValueError as exc:
        if str(exc) not in {"Nonfinite learned trajectory sample", "Flow inputs must be finite and time in [0,1]"}:
            raise
        return Generation(scene, scene_id, sdf, seed, None, None,
                          {"label": "unavailable", "failure_types": ["nonfinite_generation"], "dynamic_feasible": False})
    if not np.isfinite(path).all():
        return Generation(scene, scene_id, sdf, seed, None, None,
                          {"label": "unavailable", "failure_types": ["nonfinite_generation"], "dynamic_feasible": False})
    diagnostics, report = run_generated_path_validation(path, scene, config, settings)
    # Runtime/device/checkpoint errors propagate; they are not physical failures.
    return Generation(scene, scene_id, sdf, seed, path, diagnostics, report)


def scene_distance(a: LocalScene, b: LocalScene) -> float:
    """Euclidean distance over corresponding circle (x,y,r) in metres."""
    return float(np.linalg.norm(a.circles - b.circles))


def choose_compatible_pair(generations: list[Generation], settings: SafetySettings):
    """Return best sampled compatible pair; prefer full cross margin, then distance."""
    safe = [g for g in generations if g.report.get("dynamic_feasible") and
            g.report["clearance_lower_m"] >= settings.safe_margin]
    unsafe = [g for g in generations if g.report.get("dynamic_feasible") and
              g.report["clearance_upper_m"] <= -settings.unsafe_margin]
    best, rejected = None, Counter()
    for s in safe:
        for u in unsafe:
            distance = scene_distance(s.scene, u.scene)
            if distance <= 0 or np.array_equal(s.sdf, u.sdf):
                rejected["identical_condition"] += 1
                continue
            cross_lower, cross_upper = s.diagnostics.clearance(u.scene)
            improvement = cross_lower - u.report["clearance_upper_m"]
            # The original model-generated safe path is the feasibility witness
            # under the unsafe scene. No external planner or repaired output.
            if cross_lower <= 0 or improvement < settings.compatibility_improvement:
                rejected["no_cross_scene_feasibility_witness"] += 1
                continue
            preferred = cross_lower >= settings.safe_margin
            key = (not preferred, distance, -cross_lower, s.scene_id, u.scene_id)
            if best is None or key < best[0]:
                best = (key, s, u, {"scene_distance_m": distance,
                    "cross_clearance_lower_m": cross_lower, "cross_clearance_upper_m": cross_upper,
                    "improvement_lower_m": improvement, "cross_margin_met": bool(preferred)})
    if best is None:
        if not safe:
            rejected["no_feasible_safe_candidate"] += 1
        if not unsafe:
            rejected["no_feasible_collision_candidate"] += 1
        return None, rejected
    return best[1:], rejected


def run_pair_search(base: LocalScene, base_id: str, seed: int, rng: np.random.Generator,
                    config: LocalDatasetConfig, settings: SafetySettings, sampler: Sampler):
    """One fixed-seed search; coarse signed axes then refine closest observed transitions."""
    generated, rejected, seen = [], Counter(), set()
    attempts = 0

    def evaluate(circles):
        nonlocal attempts
        key = np.asarray(circles, dtype="<f8").tobytes()
        if key in seen or attempts >= settings.candidate_budget:
            return False
        seen.add(key)
        attempts += 1
        radius_floor = max(settings.minimum_radius, config.grid.resolution / np.sqrt(2))
        if np.any(circles[:, 2] < radius_floor):
            rejected["radius_out_of_range"] += 1
            return False
        g = generate_model_reference(replace(base, circles=circles.copy()), base_id, seed, config, settings, sampler)
        generated.append(g)
        rejected.update(g.report["failure_types"])
        return True

    if not len(base.circles):
        return None, {"attempts": 0, "generations": 0, "reasons": {"no_obstacle": 1}}
    evaluate(base.circles)
    axes = np.eye(3)
    order = rng.permutation(len(base.circles))
    for index in range(settings.coarse_directions):
        obstacle = order[index % len(order)]
        direction = axes[index // len(order)] if index < 3 * len(order) else rng.normal(size=3)
        direction = direction / np.linalg.norm(direction)
        displacement = direction * [settings.position_range, settings.position_range, settings.radius_range]
        for sign in (-1, 1):
            circles = base.circles.copy()
            circles[obstacle] += sign * displacement
            evaluate(circles)
    for _ in range(settings.refinement_rounds):
        # Do not require margins here: near-boundary observations guide search.
        positive = [g for g in generated if g.report["label"] == "safe"]
        negative = [g for g in generated if g.report["label"] == "unsafe"]
        transitions = sorted(((scene_distance(s.scene, u.scene), s.scene_id, u.scene_id, s, u)
                              for s in positive for u in negative), key=lambda entry: entry[:3])
        progress = False
        for _, _, _, s, u in transitions[:settings.coarse_directions]:
            for fraction in (0.25, 0.5, 0.75):
                progress |= evaluate((1-fraction)*s.scene.circles + fraction*u.scene.circles)
                if attempts >= settings.candidate_budget:
                    break
            if attempts >= settings.candidate_budget:
                break
        if not progress or attempts >= settings.candidate_budget:
            break
    pair, pair_rejections = choose_compatible_pair(generated, settings)
    return pair, {"attempts": attempts, "generations": len(generated),
                  "reasons": dict(rejected), "pair_rejections": dict(pair_rejections),
                  "candidate_labels": dict(Counter(g.report["label"] for g in generated))}
