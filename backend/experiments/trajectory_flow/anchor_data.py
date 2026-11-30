"""Shared immutable input contracts for the anchor experiment and replay."""

from pathlib import Path

import numpy as np

from backend.src.control.contracts import Context
from backend.src.expert.storage import digest, parse_json
from backend.src.mpc.geometry import Obstacle

MAX_ROWS = 200_000
MAX_LINE = 2 * 1024 * 1024
MAX_FILE = 8 * 1024**3


def iter_records(path: Path):
    """Bounded streaming JSONL; reject empty/malformed records."""
    if path.stat().st_size > MAX_FILE:
        raise ValueError("Input JSONL exceeds byte budget")
    with path.open("rb") as stream:
        for index in range(MAX_ROWS + 1):
            line = stream.readline(MAX_LINE + 1)
            if not line:
                return
            if index == MAX_ROWS or len(line) > MAX_LINE:
                raise ValueError("Input JSONL exceeds record budget")
            row = parse_json(line, maximum_bytes=MAX_LINE)
            if not isinstance(row, dict):
                raise ValueError("Expected a JSON object per line")
            yield row


def physical_fingerprint(observation: dict, guidance: str | None = None) -> str:
    # Same physical fields as scenario_suite; also compare without guidance
    # so changing guidance does not turn a reused physical scene into a new one.
    fields = {
        "start": observation["initial_state"], "velocity": observation["initial_velocity"],
        "goal": observation["goal"],
        "obstacles": [(item["centers"][0], item["radius"]) for item in observation["obstacles"]],
    }
    if guidance is not None:
        fields["guidance"] = guidance
    return digest(fields)


def context_from_scene(scene, config):
    horizon, dt = config.planner.horizon, config.planner.dt
    times = scene.start_time + dt * np.arange(horizon + 1)
    return Context(
        episode=scene.group_id, k=0, state=scene.initial_state, goal=scene.goal,
        obstacles=tuple(Obstacle(tuple(map(tuple, obstacle.at(times))), obstacle.radius)
                        for obstacle in scene.obstacles),
        dt=dt, horizon=horizon, compatibility=f"velocity_disc-xy-H{horizon}-dt{dt:.8g}",
        features=(*scene.initial_velocity, *scene.bounds),
    )
