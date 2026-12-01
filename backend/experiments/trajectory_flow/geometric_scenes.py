"""H1: independent finite stratified static-obstacle geometry sampling."""

from dataclasses import dataclass, replace

import numpy as np

from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow.anchor_data import physical_fingerprint
from backend.src.expert.scenes import Scene
from backend.src.expert.track import TrackSpec, track_for
from backend.src.trajectory_flow.geometric_support import GeometricSupport


@dataclass(frozen=True)
class GeometricScene:
    observation: dict
    support: GeometricSupport
    guidance: str
    fingerprint: str
    cell: tuple[int, int, int]


def scene_support(scene, config, model) -> GeometricSupport:
    if len(scene.obstacles) > 1:
        raise ValueError("Single static obstacle required")
    obstacle = scene.obstacles[0] if scene.obstacles else None
    if obstacle is not None and not np.allclose(obstacle.centers, obstacle.centers[0], rtol=0, atol=1e-10):
        raise ValueError("Moving obstacles are outside the geometric bank contract")
    endpoints = np.r_[scene.initial_state[:2], scene.goal]
    # Zero physical spline residual: exactly the frozen codec's track baseline.
    baseline = model.codec.decode(np.r_[endpoints, np.zeros(model.codec.dimension - 4)][None])[0]
    clearance = (config.vehicle.footprint_radius + config.planner.required_clearance
                 + (obstacle.radius if obstacle is not None else 0))
    track = track_for(scene.track)
    arcs, _ = track.project(np.asarray([scene.initial_state[:2], scene.goal]))
    stations = arcs[0] + np.linspace(0., (arcs[1] - arcs[0]) % track.length, 5)
    centers, normals = track.point(stations), track.normal(stations)
    road = np.stack((centers + track.spec.left_width * normals,
                     centers - track.spec.right_width * normals), axis=1).reshape(10, 2)
    return GeometricSupport.from_scene(scene.initial_state[:2], scene.goal,
                                      None if obstacle is None else obstacle.centers[0],
                                      baseline, clearance, road)


def run_geometric_scenes(config, settings: dict, model, *, count: int, seed: int):
    """Five length bins, eight signed progress bins, five lateral bins, absent stratum.

    Each length bin gives 20% to absent scenes and distributes the remainder
    evenly across obstacle cells. Random track position/endpoints within cells.
    Cell coverage is sampled, not a claim of exhaustive continuous coverage.
    """
    if not 100 <= count <= 100_000 or not 0 <= seed < 2**32 - 5 or seed <= config.dataset.seed <= seed + 4:
        raise ValueError("Invalid independent geometry sampling budget/seed")
    track = track_for(TrackSpec(**settings["track"]))
    length_edges = np.linspace(*settings["goal_arc_range"], 6)
    progress_edges = np.linspace(-0.3, 1.3, 9)
    lateral_edges = np.linspace(*settings["obstacle_lateral_range"], 6)
    if len(set(settings["obstacle_radius_range"])) != 1:
        raise ValueError("Geometry v1 requires fixed obstacle radius")
    seen = set()
    for length_bin, indices in enumerate(np.array_split(np.arange(count), 5)):
        size = len(indices)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(length_bin,)))
        local = replace(config, dataset=replace(config.dataset, seed=seed + length_bin))
        options = dict(settings, count=size, goal_arc_range=length_edges[length_bin:length_bin + 2].tolist())
        options.pop("training_guidance_weights", None)
        absent = size // 5
        cells = [(-1, -1)] * absent + [(i % 40 // 5, i % 5) for i in range(size - absent)]
        rng.shuffle(cells)
        def observations():
            # Bound the physical prediction arrays materialized by the existing sampler.
            for batch in np.array_split(np.arange(size), (size + 999) // 1000):
                scenes, _ = run_scene_sampling(dict(options, count=len(batch),
                    start_index=int(batch[0]), total_count=size), local)
                yield from scenes
        for index, row, (progress_bin, lateral_bin) in zip(indices, observations(), cells, strict=True):
            row["scene_id"] = f"geometry-{seed}-{index}"
            row["group_id"] = row["scene_id"]
            if progress_bin == -1:
                row["obstacles"] = []
            else:
                arcs, _ = track.project(np.asarray([row["initial_state"][:2], row["goal"]]))
                distance = (arcs[1] - arcs[0]) % track.length
                fraction = rng.uniform(*progress_edges[progress_bin:progress_bin + 2])
                lateral = rng.uniform(*lateral_edges[lateral_bin:lateral_bin + 2])
                arc = arcs[0] + distance * fraction
                center = track.point(arc) + lateral * track.normal(arc)
                obstacle = row["obstacles"][0]
                obstacle["centers"] = np.repeat(center[None], len(obstacle["times"]), axis=0).tolist()
            scene = Scene.from_record(row)
            support = scene_support(scene, config, model)
            # Nonblocking scenes use nominal; guided pairs preserve the same
            # guidance on both members and balance requested sides independently.
            name = str(rng.choice(["left", "right"])) if support.kind == "blocking" else "nominal"
            fingerprint = physical_fingerprint(row)
            if fingerprint in seen:
                raise ValueError("Duplicate physical geometry")
            seen.add(fingerprint)
            yield GeometricScene(row, support, name, fingerprint, (length_bin, progress_bin, lateral_bin))
