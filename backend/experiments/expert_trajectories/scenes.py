"""Experiment-specific map distribution, separate from general planning stages."""

from pathlib import Path

import numpy as np

from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.config import ExpertConfig
from backend.src.expert.storage import MAX_EXPERT_TRAJECTORIES, json_data, read_record


def _read_supplied_scenes(path: Path) -> tuple[list[dict], dict]:
    record = read_record(path)
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "scenes"}
        or record["schema"] != "expert-scenes-v1"
    ):
        raise ValueError("Unknown user scene schema")
    return record["scenes"], {
        "kind": "user_provided",
        "sha256": calculate_file_sha256(path),
    }


def run_scene_sampling(
    settings: dict, config: ExpertConfig, supplied: Path | None = None
) -> tuple[list[dict], dict]:
    """Sample forward arcs with one fixed obstacle on a fixed circuit."""
    if supplied is not None:
        return _read_supplied_scenes(supplied)
    if "track" not in settings:
        raise ValueError("Fixed-circuit sampling requires a track")
    from dataclasses import asdict

    from backend.src.expert.track import TrackSpec, track_for

    ranges = (
        "goal_arc_range", "obstacle_fraction_range", "obstacle_lateral_range",
        "obstacle_radius_range",
    )
    allowed = {
        *ranges, "count", "track", "centerline_endpoints", "centerline_fraction",
        "start_index", "total_count", "training_guidance_weights", "initial_speed_range",
    }
    if not set(settings) <= allowed or not {*ranges, "count", "track"} <= set(settings):
        raise ValueError("Unknown fixed-circuit sampling settings")
    for name in ranges:
        values = np.asarray(settings[name], dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or values[0] > values[1]:
            raise ValueError(f"Invalid {name}")
    if type(settings["count"]) is not int or not 4 <= settings["count"] <= MAX_EXPERT_TRAJECTORIES:
        raise ValueError(f"Scene count must be 4..{MAX_EXPERT_TRAJECTORIES}")
    start_index = settings.get("start_index", 0)
    total_count = settings.get("total_count", settings["count"])
    if (
        type(start_index) is not int or type(total_count) is not int
        or start_index < 0 or total_count < settings["count"]
        or start_index + settings["count"] > total_count
    ):
        raise ValueError("Invalid fixed-circuit sampling shard")
    centerline_endpoints = settings.get("centerline_endpoints", False)
    centerline_fraction = settings.get("centerline_fraction", 0.0)
    if type(centerline_endpoints) is not bool:
        raise ValueError("centerline_endpoints must be boolean")
    if (isinstance(centerline_fraction, bool) or not isinstance(centerline_fraction, (int, float))
            or not np.isfinite(centerline_fraction) or not 0 <= centerline_fraction <= 1
            or (centerline_endpoints and centerline_fraction)):
        raise ValueError("Invalid or conflicting centerline_fraction")
    guidance_weights = settings.get("training_guidance_weights")
    if guidance_weights is not None:
        weights = np.asarray(guidance_weights, dtype=float)
        if (weights.shape != (3,) or not np.isfinite(weights).all()
                or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
                or [(g.name, g.side) for g in config.guidance]
                != [("nominal", 0), ("left", 1), ("right", -1)]):
            raise ValueError("Training guidance mix requires nominal/left/right weights")
    speed_range = settings.get("initial_speed_range", [0.0, 0.0])
    if (not isinstance(speed_range, list) or len(speed_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not np.isfinite(v) for v in speed_range)
            or not 0 <= speed_range[0] <= speed_range[1] <= config.vehicle.max_speed):
        raise ValueError("Invalid initial_speed_range")
    spec = TrackSpec(**settings["track"])
    track = track_for(spec)
    margin = config.vehicle.footprint_radius + config.planner.required_clearance
    left_limit, right_limit = spec.left_width - margin, spec.right_width - margin
    if min(left_limit, right_limit) <= 0:
        raise ValueError("Track is too narrow for vehicle and clearance")
    goal_min, goal_max = settings["goal_arc_range"]
    frac_min, frac_max = settings["obstacle_fraction_range"]
    lateral_min, lateral_max = settings["obstacle_lateral_range"]
    radius_min, radius_max = settings["obstacle_radius_range"]
    if not 0 < goal_min <= goal_max < track.length:
        raise ValueError("Forward goal arc must be shorter than one full lap")
    if not 0 < frac_min <= frac_max < 1:
        raise ValueError("Obstacle must lie strictly between start and goal")
    if (radius_min <= 0 or max(abs(lateral_min), abs(lateral_max))
            + radius_max + config.vehicle.footprint_radius
            + config.planner.required_clearance >= min(spec.left_width, spec.right_width)):
        raise ValueError("Obstacle and clearance margin do not fit on the track")
    if max(abs(lateral_min), abs(lateral_max)) >= (
        radius_min + config.vehicle.footprint_radius + config.planner.required_clearance
    ):
        raise ValueError("Obstacle lateral range must stay near the centerline")

    duration = config.planner.dt * config.planner.horizon
    times = np.linspace(0.0, duration, config.planner.horizon + 1).tolist()
    bounds = [
        spec.center[0] - spec.radii[0] - max(spec.left_width, spec.right_width),
        spec.center[0] + spec.radii[0] + max(spec.left_width, spec.right_width),
        spec.center[1] - spec.radii[1] - max(spec.left_width, spec.right_width),
        spec.center[1] + spec.radii[1] + max(spec.left_width, spec.right_width),
    ]
    track_record = json_data(asdict(spec))
    scenes = []
    guidance_indices = []
    for local_index in range(settings["count"]):
        index = start_index + local_index
        sequence = np.random.SeedSequence(config.dataset.seed, spawn_key=(index,))
        rng = np.random.default_rng(sequence)
        guidance_index = int(rng.choice(3, p=weights)) if guidance_weights is not None else None
        if guidance_index is not None:
            guidance_indices.append(guidance_index)
        on_centerline = centerline_endpoints or (
            centerline_fraction > 0 and rng.random() < centerline_fraction
        )
        # Offset normals near polyline corners can project onto a neighboring
        # segment; resample rather than changing the requested forward distance.
        for _ in range(16):
            start_arc = float(rng.uniform(0.0, track.length))
            distance = float(rng.uniform(goal_min, goal_max))
            goal_arc = start_arc + distance
            if on_centerline:
                start, goal = track.point(start_arc), track.point(goal_arc)
            else:
                start_d, goal_d = rng.uniform(-right_limit, left_limit, size=2)
                start = track.point(start_arc) + start_d * track.normal(start_arc)
                goal = track.point(goal_arc) + goal_d * track.normal(goal_arc)
            projected, _ = track.project(np.stack((start, goal)))
            expected = np.mod((start_arc, goal_arc), track.length)
            residual = (projected - expected + track.length / 2) % track.length
            residual -= track.length / 2
            if np.max(np.abs(residual)) < 1e-6:
                break
        else:
            raise ValueError("Unable to sample unambiguous track endpoints")
        obstacle_arc = start_arc + distance * rng.uniform(frac_min, frac_max)
        lateral = rng.uniform(lateral_min, lateral_max)
        obstacle_center = track.point(obstacle_arc) + lateral * track.normal(obstacle_arc)
        obstacle = {
            "obstacle_id": "obstacle-0", "times": times,
            "centers": np.repeat(obstacle_center[None, :], len(times), axis=0).tolist(),
            "radius": float(rng.uniform(radius_min, radius_max)),
        }
        initial_tangent = track.tangent(start_arc)
        initial_velocity = (
            (float(rng.uniform(*speed_range)) * initial_tangent).tolist()
            if speed_range[1] > 0 else [0.0, 0.0]
        )
        goal_tangent = track.tangent(goal_arc)
        bicycle = config.vehicle.kind == "bicycle"
        state = ([*start.tolist(), np.arctan2(initial_tangent[1], initial_tangent[0]),
                  0.0, 0.0] if bicycle else start.tolist())
        scenes.append({
            "scene_id": f"scene-{index:06d}", "group_id": f"episode-{index:06d}",
            "map_id": "fixed-silverstone-v1" if spec.layout == "silverstone" else "fixed-ellipse-v3",
            "bounds": bounds, "track": track_record, "start_time": 0.0,
            "initial_state": state,
            "initial_velocity": initial_velocity,
            "goal": goal.tolist(),
            "goal_heading": float(np.arctan2(goal_tangent[1], goal_tangent[0])) if bicycle else None,
            "obstacles": [] if guidance_index == 0 else [obstacle],
        })
    source = {
        "kind": "fixed_circuit", "settings": settings,
        "seed": config.dataset.seed,
        "rng": "numpy.SeedSequence child streams / PCG64",
    }
    if guidance_weights is not None:
        source["_guidance_indices"] = guidance_indices
    return scenes, source
