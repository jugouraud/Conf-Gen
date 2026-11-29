"""Read-only viewer for the first 100 committed challenging-scene pairs."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import digest, parse_json, read_record
from backend.src.expert.track import track_for

PAIR_LIMIT = 100
MAX_PAIR_LINE_BYTES = 1_048_576
MAX_RECEIPT_BYTES = 65_536
CHALLENGE_CONFIG = (Path(__file__).resolve().parents[1] / "backend" / "experiments"
                    / "trajectory_flow" / "challenging_paired_10k.toml")


@dataclass(frozen=True)
class PairSample:
    points: np.ndarray
    seed: int
    safety_score: float
    obstacle_clearance: float | None
    track_clearance: float


@dataclass(frozen=True)
class PairedScene:
    scene: Scene
    guidance: str
    valid: PairSample
    failed: PairSample
    clearance_margin: float


def _receipt(path: Path) -> dict:
    if path.stat().st_size > MAX_RECEIPT_BYTES:
        raise ValueError(f"Oversized paired-data receipt: {path}")
    value = read_record(path)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid paired-data receipt: {path}")
    return value


def _pair_sample(value: dict, label: str, scene: Scene) -> PairSample:
    if not isinstance(value, dict) or value.get("label") != label:
        raise ValueError("Pair member has the wrong physical label")
    points = np.asarray(value.get("generated_trajectory"), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not 2 <= len(points) <= 129
            or not np.isfinite(points).all()):
        raise ValueError("Pair member has invalid trajectory coordinates")
    seed = value.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Pair member has an invalid sampling seed")
    score = value.get("safety_score")
    track_clearance = value.get("minimum_track_clearance_m")
    obstacle_clearance = value.get("minimum_obstacle_clearance_m")
    if (any(type(number) not in (float, int) or not np.isfinite(number)
            for number in (score, track_clearance))
            or (obstacle_clearance is not None and
                (type(obstacle_clearance) not in (float, int)
                 or not np.isfinite(obstacle_clearance)))):
        raise ValueError("Pair member has invalid safety metrics")
    if scene.track is None:
        raise ValueError("Paired scene has no circuit")
    return PairSample(points, seed, float(score),
                      None if obstacle_clearance is None else float(obstacle_clearance),
                      float(track_clearance))


def _paired_scene(row: dict, clearance_margin: float) -> PairedScene:
    if not isinstance(row, dict) or row.get("sampling_policy") != "adaptive_nominal":
        raise ValueError("Expected an adaptive challenging-scene pair")
    scene = Scene.from_record(row.get("observation"))
    guidance = row.get("guidance")
    if (row.get("scene_id") != scene.scene_id or row.get("group_id") != scene.group_id
            or not isinstance(guidance, dict)
            or guidance.get("name") not in {"nominal", "left", "right"}):
        raise ValueError("Pair scene or guidance identity differs")
    valid = _pair_sample(row.get("valid"), "safe", scene)
    failed = _pair_sample(row.get("failed"), "unsafe", scene)
    if valid.seed == failed.seed or valid.points.shape != failed.points.shape:
        raise ValueError("Pair members need distinct seeds and equal horizons")
    return PairedScene(scene, guidance["name"], valid, failed, clearance_margin)


def read_first_pairs(directory: Path) -> tuple[PairedScene, ...]:
    """Read the first 100 pairs from checksum-verified, completed batches."""
    plan = _receipt(directory / "plan.json")
    if plan.get("schema") != "challenging-paired-plan-v1":
        raise ValueError("Expected a challenging-paired plan")
    if plan.get("config_sha256") != calculate_file_sha256(CHALLENGE_CONFIG):
        raise ValueError("Paired scene configuration differs from the local preset")
    config, _ = read_configuration(CHALLENGE_CONFIG)
    clearance_margin = config.vehicle.footprint_radius + config.planner.required_clearance
    plan_sha = digest(plan)
    pairs = []
    seen = set()
    for batch in sorted((directory / "batches").glob("batch-*")):
        summary_path = batch / "summary.json"
        if not summary_path.is_file():
            continue  # The generator may be writing this batch now.
        summary = _receipt(summary_path)
        pair_path = batch / "pairs.jsonl"
        if (summary.get("schema") != "challenging-paired-batch-v1"
                or summary.get("plan_sha256") != plan_sha
                or summary.get("pairs_sha256") != calculate_file_sha256(pair_path)):
            raise ValueError(f"Completed pair batch failed its receipt: {batch.name}")
        with pair_path.open("rb") as stream:
            while len(pairs) < PAIR_LIMIT:
                line = stream.readline(MAX_PAIR_LINE_BYTES + 1)
                if not line:
                    break
                row = parse_json(line, maximum_bytes=MAX_PAIR_LINE_BYTES)
                pair = _paired_scene(row, clearance_margin)
                if pair.scene.scene_id in seen:
                    raise ValueError("Duplicate paired scene in selected batch rows")
                seen.add(pair.scene.scene_id)
                pairs.append(pair)
        if len(pairs) == PAIR_LIMIT:
            break
    if len(pairs) < PAIR_LIMIT:
        raise ValueError(f"Only {len(pairs)} committed pairs found; need {PAIR_LIMIT}")
    return tuple(pairs)


def render_pair_svg(pair: PairedScene) -> str:
    """Draw a local, metre-scaled view of one pair on its fixed circuit."""
    scene = pair.scene
    track = track_for(scene.track)
    arc = np.linspace(0, track.length, 512, endpoint=False)
    center = track.point(arc)
    normal = track.normal(arc)
    outer = center - scene.track.right_width * normal
    inner = center + scene.track.left_width * normal
    visible = [pair.valid.points, pair.failed.points,
               np.asarray((scene.initial_state[:2], scene.goal))]
    for obstacle in scene.obstacles:
        visible.append(obstacle.centers)
    points = np.concatenate(visible)
    low = points.min(axis=0) - 1.8
    high = points.max(axis=0) + 1.8

    def xy(path: np.ndarray) -> str:
        return " ".join(f"{x:.3f},{-y:.3f}" for x, y in path)

    def shape(path: np.ndarray) -> str:
        return "M" + xy(path).replace(" ", " L") + " Z"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        f'viewBox="{low[0]:.3f} {-high[1]:.3f} {high[0]-low[0]:.3f} '
        f'{high[1]-low[1]:.3f}" style="width:100%;display:block">',
        '<title>Valid solid green and failed dashed pink generated trajectories '
        'on the same circuit and obstacle</title>',
        f'<path d="{shape(outer)} {shape(inner[::-1])}" fill="#334155" '
        'fill-rule="evenodd"/>',
        f'<path d="{shape(outer)}" fill="none" stroke="#cbd5e1" stroke-width="0.035"/>',
        f'<path d="{shape(inner)}" fill="none" stroke="#cbd5e1" stroke-width="0.035"/>',
    ]
    for obstacle in scene.obstacles:
        x, y = obstacle.centers[0]
        parts.append(f'<circle data-kind="clearance" cx="{x:.3f}" cy="{-y:.3f}" '
                     f'r="{obstacle.radius + pair.clearance_margin:.3f}" fill="none" '
                     'stroke="#fdba74" stroke-width="0.035" stroke-dasharray="0.10 0.07"/>')
        parts.append(f'<circle cx="{x:.3f}" cy="{-y:.3f}" r="{obstacle.radius:.3f}" '
                     'fill="#f97316" stroke="#fff7ed" stroke-width="0.04"/>')
    for sample, color, dash in ((pair.valid, "#4ade80", ""),
                                (pair.failed, "#fb7185", ' stroke-dasharray="0.16 0.10"')):
        parts.append(f'<polyline points="{xy(sample.points)}" fill="none" '
                     f'stroke="{color}" stroke-width="0.095" stroke-linecap="round"'
                     f'{dash}/>')
    for point, color in ((scene.initial_state, "#4ade80"), (scene.goal, "#ffffff")):
        parts.append(f'<circle cx="{point[0]:.3f}" cy="{-point[1]:.3f}" r="0.12" '
                     f'fill="{color}" stroke="#0f172a" stroke-width="0.04"/>')
    return "".join(parts) + "</svg>"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".cache/challenging-paired-10k"))
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be in 1..65535")
    pairs = read_first_pairs(args.dataset)
    from nicegui import ui

    @ui.page("/")
    def page() -> None:
        ui.query("body").style("background:#0f172a;color:#f8fafc")
        with ui.column().classes("w-full max-w-5xl mx-auto p-5 gap-4"):
            ui.label("Challenging scene pairs").classes("text-2xl font-bold")
            ui.label("First 100 completed pairs · same scene and guidance, different model seeds")\
                .classes("text-slate-300")
            options = {
                index: f"{index + 1:03d} · {pair.scene.scene_id} · {pair.guidance}"
                for index, pair in enumerate(pairs)
            }
            chooser = ui.select(options, value=0, label="Pair").classes("w-full max-w-md").props(
                'dark outlined popup-content-style="background:#1e293b;color:#f8fafc"'
            )
            with ui.card().classes("w-full").style("background:#1e293b"):
                drawing = ui.html(render_pair_svg(pairs[0]), sanitize=False).classes("w-full")
                ui.label("Solid green: valid · Dashed pink: failed · Orange: obstacle · "
                         "Dashed orange ring: obstacle + vehicle + required clearance · "
                         "Green dot: start · White dot: goal").classes("text-sm text-slate-200")
            details = ui.label().classes("text-sm text-slate-200")

            def show_pair(index: int) -> None:
                pair = pairs[index]
                drawing.set_content(render_pair_svg(pair))
                def clearance(sample: PairSample) -> str:
                    value = sample.obstacle_clearance
                    return "none" if value is None else f"{value:.3f} m"
                details.set_text(
                    f"Valid seed {pair.valid.seed}: score {pair.valid.safety_score:.3f} m, "
                    f"obstacle {clearance(pair.valid)}, track {pair.valid.track_clearance:.3f} m. "
                    f"Failed seed {pair.failed.seed}: score {pair.failed.safety_score:.3f} m, "
                    f"obstacle {clearance(pair.failed)}, track {pair.failed.track_clearance:.3f} m."
                )

            chooser.on_value_change(
                lambda event: show_pair(int(event.value)) if event.value is not None else None
            )
            show_pair(0)

    ui.run(host="127.0.0.1", port=args.port, title="Challenging trajectory pairs",
           reload=False, show=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
