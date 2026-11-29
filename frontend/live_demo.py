"""Interactive, local closed-loop velocity-disc demonstration on the fixed circuit."""

from __future__ import annotations

import argparse
import base64
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from backend.experiments.trajectory_flow.paired_detection_repair import _flag
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Context
from backend.src.expert.config import PlannerSettings, VehicleSettings
from backend.src.expert.storage import read_record
from backend.src.expert.track import ClosedTrack, TrackSpec, track_for
from backend.src.mpc.dynamics import LinearDynamics, TrackingConfig
from backend.src.mpc.geometry import Obstacle, minimum_clearance
from backend.src.mpc.solver import TrackingFailure, solve_tracking
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint

DEFAULT_CHECKPOINT = Path(".cache/trained-short-dstar-200k-arbitrary-1k-cached")
DEFAULT_DETECTOR = Path(".cache/short-dstar-200k-arbitrary-cached-joint-detection-cap05")
LOOKAHEAD_METRES = 8.0
MPC_WINDOW = 8
MAX_OBSTACLES = 8
TRACKING_SPEED = 0.6
SVG_SIZE = 800


@dataclass(frozen=True)
class PlacedObstacle:
    arc: float
    lateral: float
    radius: float = 0.16


@dataclass(frozen=True)
class RepairEvent:
    step: int
    original: np.ndarray
    repaired: np.ndarray
    obstacles: tuple[PlacedObstacle, ...]
    reason: str


@dataclass(frozen=True)
class LiveStep:
    position: np.ndarray
    control: np.ndarray
    prediction: np.ndarray
    original: np.ndarray
    reference: np.ndarray
    repair: RepairEvent | None
    minimum_clearance: float


class LiveStepFailure(RuntimeError):
    def __init__(self, message: str, repair: RepairEvent | None = None) -> None:
        super().__init__(message)
        self.repair = repair


def load_detector(directory: Path, checkpoint: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Verify the pilot receipt and reject a bank from another frozen model."""
    summary = read_record(directory / "summary.json")
    metadata = read_record(checkpoint / "metadata.json")
    artifact = directory / "detector.npz"
    if (summary.get("schema") != "short-dstar-joint-detection-repair-pilot-v1"
            or summary.get("checkpoint_weights_sha256") != metadata.get("weights_sha256")
            or summary.get("checkpoint_dataset_id") != metadata.get("dataset_id")
            or calculate_file_sha256(artifact) != summary.get("detector_artifact_sha256")):
        raise ValueError("Detector receipt, bank, and checkpoint do not agree")
    with np.load(artifact, allow_pickle=False) as bank:
        if not {"safe_references", "unsafe_references", "r_safe", "r_unsafe"} <= set(bank.files):
            raise ValueError("Detector bank is incomplete")
        safe = np.asarray(bank["safe_references"], dtype=np.float64)
        unsafe = np.asarray(bank["unsafe_references"], dtype=np.float64)
        r_safe, r_unsafe = float(bank["r_safe"]), float(bank["r_unsafe"])
    width = 2 * (int(metadata["architecture"]["horizon"]) + 1)
    if (safe.ndim != 2 or unsafe.ndim != 2 or safe.shape[1] != width
            or unsafe.shape[1] != width or not len(safe) or not len(unsafe)
            or not np.isfinite(safe).all() or not np.isfinite(unsafe).all()
            or not np.isfinite([r_safe, r_unsafe]).all()
            or min(r_safe, r_unsafe) < 0):
        raise ValueError("Invalid calibrated detector dimensions or values")
    return safe, unsafe, r_safe, r_unsafe


def obstacle_center(track: ClosedTrack, obstacle: PlacedObstacle) -> np.ndarray:
    if (not np.isfinite([obstacle.arc, obstacle.lateral, obstacle.radius]).all()
            or not 0 <= obstacle.arc < track.length or abs(obstacle.lateral) > 0.5
            or not 0.05 <= obstacle.radius <= 0.3):
        raise ValueError("Obstacle must lie on the circuit with a bounded size")
    return track.point(obstacle.arc) + obstacle.lateral * track.normal(obstacle.arc)


def sensed_obstacles(track: ClosedTrack, arc: float,
                     obstacles: tuple[PlacedObstacle, ...]) -> tuple[PlacedObstacle, ...]:
    """Return only obstacles within the forward arc sensor's fixed reach."""
    return tuple(item for item in obstacles
                 if (item.arc - arc) % track.length <= LOOKAHEAD_METRES)


def sample_with_repair(model, context: Context,
                       detector: tuple[np.ndarray, np.ndarray, float, float]
                       ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Compare a nominal sample with a detector-guided diffusion continuation."""
    seed = 49
    original = run_flow_sampling(model, context, "nominal", seed=seed,
                                 steps=16, solver="heun").reference
    if not context.obstacles:
        return original, original, False, False
    safe, unsafe, r_safe, r_unsafe = detector

    def decision(path: np.ndarray):
        for obstacle in context.obstacles:
            centers = np.asarray(obstacle.centers)
            feature = (path - centers).ravel()
            safe_distances = np.sqrt(np.mean((safe - feature) ** 2, axis=1))
            d_safe = float(safe_distances.min())
            d_unsafe = float(np.sqrt(np.mean((unsafe - feature) ** 2, axis=1)).min())
            if _flag(d_safe, d_unsafe, r_safe, r_unsafe):
                return centers, safe_distances
        return None

    # The calibration bank contains completed paths. Apply its decision at the
    # last diffusion stage, where the decoded candidate is closest to that domain.
    if decision(original) is None:
        return original, original, False, False
    modified = False

    def correct_state(state: torch.Tensor, t: float) -> torch.Tensor:
        nonlocal modified
        if t < 0.875:
            return state
        current = model.decode(state).detach().cpu().numpy().astype(np.float64)
        flagged = decision(current)
        if flagged is None:
            return state
        centers, distances = flagged
        phase = np.linspace(0.0, 1.0, len(current))[:, None]
        candidates = np.argsort(distances)[:64]
        target = None
        for index in candidates:
            # Align bank path endpoints to this live scene before converting it
            # to the model's spline latent; prefer an unflagged decoded anchor.
            anchor = safe[index].reshape(current.shape) + centers
            anchor += (1 - phase) * (np.asarray(context.state[:2]) - anchor[0])
            anchor += phase * (np.asarray(context.goal) - anchor[-1])
            candidate = model.normalize(torch.as_tensor(anchor[None], dtype=torch.float32),
                                        [context])[0]
            target = candidate
            projected = model.decode(candidate).detach().cpu().numpy()
            if decision(projected) is None:
                break
        modified = True
        return torch.lerp(state, target, 1.0 if t >= 1.0 else 0.5)

    model.assert_frozen()
    with torch.inference_mode():
        state = model.initialize(context, np.random.default_rng(seed), None)
        for index in range(16):
            t = index / 16
            first = model.drift(state, t, context, "nominal")
            forecast = state + first / 16
            second = model.drift(forecast, (index + 1) / 16, context, "nominal")
            state = correct_state(state + (first + second) / 32, (index + 1) / 16)
            if not bool(torch.isfinite(state).all()):
                raise ValueError("Nonfinite repaired diffusion state")
        repaired = model.decode(state).detach().cpu().numpy().astype(np.float64)
    return original, repaired, modified, decision(repaired) is not None


def mpc_target(reference: np.ndarray, window: int, dt: float,
               speed: float = TRACKING_SPEED) -> np.ndarray:
    """Follow the generated spatial route at a useful receding-horizon speed."""
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
    unique, indices = np.unique(distance, return_index=True)
    if len(unique) < 2:
        raise TrackingFailure("Generated trajectory has no forward motion")
    target_distance = np.minimum(np.arange(window + 1) * dt * speed,
                                 unique[-1])
    return np.column_stack((np.interp(target_distance, unique, reference[indices, 0]),
                            np.interp(target_distance, unique, reference[indices, 1])))


def advance_live(
    model, detector: tuple[np.ndarray, np.ndarray, float, float],
    track: ClosedTrack, vehicle: VehicleSettings, planner: PlannerSettings,
    position: np.ndarray, previous_control: np.ndarray,
    obstacles: tuple[PlacedObstacle, ...], step: int,
) -> LiveStep:
    """Sense a forward arc, sample, detect/repair, then apply the first MPC input."""
    if (position.shape != (2,) or previous_control.shape != (2,)
            or not np.isfinite(position).all() or not np.isfinite(previous_control).all()
            or type(step) is not int or step < 0 or len(obstacles) > MAX_OBSTACLES):
        raise ValueError("Invalid live simulation state")
    arc = float(track.project(position[None])[0][0])
    goal = track.point(arc + LOOKAHEAD_METRES)
    horizon, dt = planner.horizon, planner.dt
    visible = sensed_obstacles(track, arc, obstacles)
    centers = tuple(obstacle_center(track, item) for item in visible)
    sensed = tuple(Obstacle(tuple(map(tuple, np.repeat(center[None], horizon + 1, axis=0))),
                            item.radius)
                   for item, center in zip(visible, centers, strict=True))
    context = Context(
        episode="live", k=step, state=tuple(position), goal=tuple(goal),
        obstacles=sensed, dt=dt, horizon=horizon,
        features=(*previous_control, -40.0, 40.0, -40.0, 40.0),
    )
    original, reference, modified, still_flagged = sample_with_repair(
        model, context, detector)
    repair = (RepairEvent(step, original, reference, visible, "detector")
              if modified else None)
    if still_flagged:
        raise LiveStepFailure("Repaired signature remains flagged; vehicle stopped", repair)
    if (reference.shape != (horizon + 1, 2) or not np.isfinite(reference).all()
            or np.linalg.norm(reference[0] - position) > 1e-4):
        raise LiveStepFailure("Generated trajectory has invalid shape or start", repair)
    dynamics = LinearDynamics(np.eye(2), dt * np.eye(2), np.eye(2), dt)
    config = TrackingConfig(
        dynamics, 20.0 * np.eye(2), 0.05 * np.eye(2),
        np.asarray(vehicle.state_lower), np.asarray(vehicle.state_upper),
        np.asarray(vehicle.input_lower), np.asarray(vehicle.input_upper),
        footprint_radius=vehicle.footprint_radius,
        required_clearance=planner.required_clearance,
        tracking_uncertainty=0.0, max_iterations=80,
        max_input_norm=vehicle.max_speed,
        max_input_delta=vehicle.max_acceleration * dt,
    )
    deadline = time.perf_counter() + 5.0

    def track_clearance(states: np.ndarray) -> np.ndarray:
        _, lateral = track.project(states)
        return np.r_[track.spec.left_width - lateral,
                     track.spec.right_width + lateral] - vehicle.footprint_radius - 0.04

    try:
        solution = None
        for window, speed in ((MPC_WINDOW, TRACKING_SPEED), (4, 0.5),
                              (2, 0.4), (1, 0.25)):
            predicted_obstacles = tuple(
                Obstacle(obstacle.centers[:window + 1], obstacle.radius)
                for obstacle in sensed)
            try:
                candidate = solve_tracking(
                    position, mpc_target(reference, window, dt, speed),
                    predicted_obstacles, config, previous_control=previous_control,
                    additional_state_clearance=track_clearance,
                    check_deadline=lambda: (_ for _ in ()).throw(
                        TimeoutError("MPC timed out")) if time.perf_counter() >= deadline else None,
                )
            except TrackingFailure:
                continue
            if np.min(track.boundary_clearance(candidate.states, vehicle.footprint_radius)) >= 0:
                solution = candidate
                break
        if solution is None:
            raise TrackingFailure("MPC has no on-circuit prediction; vehicle stopped")
        control = np.asarray(solution.controls[0])
        next_position = dynamics.rollout(position, control[None])[1]
        segment_obstacles = tuple(
            Obstacle(tuple(map(tuple, np.repeat(obstacle_center(track, item)[None], 2,
                                                 axis=0))), item.radius)
            for item in obstacles
        )
        clearance = minimum_clearance(np.stack((position, next_position)),
                                      segment_obstacles, vehicle.footprint_radius)
        if clearance < 0 or np.min(track.boundary_clearance(
                np.stack((position, next_position)), vehicle.footprint_radius)) < 0:
            raise TrackingFailure("First MPC command fails executed segment check; vehicle stopped")
    except (TrackingFailure, TimeoutError) as error:
        raise LiveStepFailure(str(error), repair) from error
    return LiveStep(next_position, control, solution.states, original, reference,
                    repair, clearance)


def circuit_viewport(track: ClosedTrack) -> tuple[float, float, float]:
    """Square world viewport shared by the SVG and pointer coordinate mapping."""
    spec = track.spec
    extent = max(spec.left_width, spec.right_width) + 1.0
    side = 2 * (max(spec.radii) + extent)
    return spec.center[0] - side / 2, spec.center[1] - side / 2, side


def image_to_world(track: ClosedTrack, image_x: float, image_y: float) -> np.ndarray:
    """Map an interactive-image pointer to circuit metres (Y is inverted in SVG)."""
    if (not np.isfinite([image_x, image_y]).all()
            or not 0 <= image_x <= SVG_SIZE or not 0 <= image_y <= SVG_SIZE):
        raise ValueError("Pointer is outside the circuit view")
    x0, y0, side = circuit_viewport(track)
    return np.array([x0 + side * image_x / SVG_SIZE,
                     y0 + side * (1 - image_y / SVG_SIZE)])


def obstacle_from_image(track: ClosedTrack, image_x: float, image_y: float,
                        radius: float) -> PlacedObstacle:
    """Snap a drop to the drivable circuit; reject drops away from the road."""
    point = image_to_world(track, image_x, image_y)
    arc, lateral = track.project(point[None])
    if abs(float(lateral[0])) > 0.5:
        raise ValueError("Drop obstacle on the circuit")
    item = PlacedObstacle(float(arc[0]), float(lateral[0]), radius)
    obstacle_center(track, item)
    return item


def svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def render_svg(track: ClosedTrack, position: np.ndarray,
               history: list[np.ndarray], obstacles: tuple[PlacedObstacle, ...],
               original: np.ndarray | None = None,
               repaired: np.ndarray | None = None,
               prediction: np.ndarray | None = None) -> str:
    """Render only numeric coordinates from validated simulation state."""
    spec = track.spec
    x0, y0, side = circuit_viewport(track)
    arc = np.linspace(0, track.length, 513)
    middle = track.point(arc)
    normal = track.normal(arc)
    road = np.vstack((middle + spec.left_width * normal,
                      (middle - spec.right_width * normal)[::-1]))
    sensor_start = float(track.project(position[None])[0][0])
    sensor_arc = track.point(np.linspace(sensor_start,
                                         sensor_start + LOOKAHEAD_METRES, 81))

    def points(path: np.ndarray) -> str:
        return " ".join(f"{x:.3f},{-y:.3f}" for x, y in path)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_SIZE}" '
             f'height="{SVG_SIZE}" viewBox="{x0:.3f} {-y0-side:.3f} '
             f'{side:.3f} {side:.3f}" role="img" aria-label="Circuit, obstacles, '
             'vehicle and trajectories" style="background:#081321;width:100%;height:auto">',
             f'<polygon points="{points(road)}" fill="#253b46"/>',
             f'<polyline points="{points(middle)}" fill="none" stroke="#688b96" '
             'stroke-width="0.07" stroke-dasharray="0.4 0.3"/>',
             f'<polyline points="{points(sensor_arc)}" fill="none" stroke="#22d3ee" '
             'stroke-width="0.12" stroke-dasharray="0.2 0.12"/>']
    for index, item in enumerate(obstacles):
        x, y = obstacle_center(track, item)
        parts.append(f'<circle data-kind="obstacle-handle" data-index="{index}" '
                     f'cx="{x:.3f}" cy="{-y:.3f}" r="0.45" fill="#fb923c" '
                     'fill-opacity="0.25" stroke="#fb923c" stroke-width="0.09"/>')
        parts.append(f'<circle cx="{x:.3f}" cy="{-y:.3f}" r="{item.radius:.3f}" '
                     'fill="#fb923c" stroke="#fff" stroke-width="0.035"/>')
    for path, color, dash in ((original, "#facc15", "0.3 0.2"),
                              (repaired, "#38bdf8", ""),
                              (prediction, "#c084fc", "0.1 0.13")):
        if path is not None:
            parts.append(f'<polyline points="{points(path)}" fill="none" stroke="{color}" '
                         f'stroke-width="0.12" stroke-dasharray="{dash}"/>')
    if history:
        parts.append(f'<polyline points="{points(np.asarray(history))}" fill="none" '
                     'stroke="#4ade80" stroke-width="0.16"/>')
    x, y = position
    parts.append(f'<circle cx="{x:.3f}" cy="{-y:.3f}" r="0.2" fill="#4ade80" '
                 'stroke="#fff" stroke-width="0.04"/></svg>')
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    from nicegui import run, ui

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--port", type=int, default=8083)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be in 1..65535")
    detector = load_detector(args.detector, args.checkpoint)
    metadata = read_record(args.checkpoint / "metadata.json")
    model = load_flow_checkpoint(args.checkpoint,
                                 expected_sha256=metadata["weights_sha256"])
    if model.architecture.track is None or "nominal" not in model.guidance:
        raise ValueError("Live demo needs a fixed-track model with nominal guidance")
    track = track_for(TrackSpec(**model.architecture.track))
    vehicle = VehicleSettings(state_lower=(-40, -40), state_upper=(40, 40))
    planner = PlannerSettings(horizon=model.architecture.horizon,
                              dt=model.architecture.dt)

    @ui.page("/")
    def page() -> None:
        ui.query("body").style("background:#081321;color:#e2e8f0")
        position = track.point(0.0).copy()
        previous = np.zeros(2)
        history = [position.copy()]
        obstacles: tuple[PlacedObstacle, ...] = (PlacedObstacle(4.0, 0.0),)
        repairs: list[RepairEvent] = []
        last: LiveStep | None = None
        busy = False
        step_number = 0
        drag_index: int | None = None
        drag_original: PlacedObstacle | None = None
        last_preview = 0.0
        with ui.column().classes("w-full max-w-screen-2xl mx-auto p-4 gap-3"):
            ui.label("LIVE CIRCUIT / DETECTION + REPAIR + MPC").classes(
                "text-xl font-bold text-sky-200")
            ui.label(f"Model: {args.checkpoint.name} · Bank: {args.detector.name}").classes(
                "text-xs text-slate-300 break-all")
            ui.label("Velocity-disc simulation · 8 m forward sensing · 0.4 s per step. "
                     "Only sensed obstacles enter model sampling and MPC. Detection can "
                     "modify the final diffusion stages. The pilot bank was calibrated "
                     "on one-obstacle expert and blind paths; generated-path scores are exploratory."
                     ).classes("text-sm text-amber-200")
            with ui.tabs().classes("w-full") as tabs:
                drive_tab = ui.tab("Drive")
                repairs_tab = ui.tab("Repairs")
            with ui.tab_panels(tabs, value=drive_tab).classes("w-full").style(
                    "background:#081321;color:#e2e8f0"):
                with ui.tab_panel(drive_tab):
                    with ui.row().classes("w-full items-start flex-wrap").style("gap:1rem"):
                        with ui.column().style("flex:1 1 680px;min-width:min(100%,320px)"):
                            drawing = ui.interactive_image(
                                source=svg_data_uri(render_svg(track, position, history,
                                                               obstacles)),
                                size=(SVG_SIZE, SVG_SIZE),
                                events=["pointerdown", "pointermove", "pointerup",
                                        "pointercancel", "pointerleave"],
                                sanitize=False,
                            ).classes("w-full").style(
                                "max-width:72vh;touch-action:none;cursor:grab")
                            ui.label("Drag an orange obstacle marker and drop it on the circuit. "
                                     "The controls also work without dragging.").classes("text-sm")
                            ui.label("Cyan dashed: 8 m sensor reach · Green: driven path · "
                                     "Yellow dashed: original · "
                                     "Blue: repaired · Purple dotted: MPC prediction · "
                                     "Orange: obstacle").classes("text-sm")
                        with ui.card().style(
                                "background:#142337;width:min(100%,288px);flex:0 0 auto"):
                            status = ui.label("Paused at start").classes("text-sm")
                            with ui.row():
                                play = ui.button("Play")
                                pause = ui.button("Pause")
                                advance = ui.button("Step")
                                reset = ui.button("Reset")
                            ui.separator()
                            ui.label("OBSTACLES").classes("font-bold")
                            selected = ui.select({0: "Obstacle 1"}, value=0,
                                                 label="Selected obstacle").classes("w-full").props("dark")
                            arc_input = ui.number("Distance around track (m)", value=4.0,
                                                  min=0, max=track.length, step=0.2).props("dark")
                            lateral_input = ui.number("Lateral offset (m)", value=0,
                                                      min=-0.5, max=0.5, step=0.05).props("dark")
                            with ui.row():
                                add = ui.button("Add")
                                move = ui.button("Move")
                                remove = ui.button("Remove")
                            ui.label("Select an obstacle, change its position, then Move, "
                                     "or drag its orange marker on the circuit."
                                     ).classes("text-xs text-slate-300")
                with ui.tab_panel(repairs_tab):
                    ui.label("Each modified trajectory overlays its original and "
                             "repaired path at that step.").classes("text-sm")
                    repair_choice = ui.select({}, label="Repair event").classes("w-full").props("dark")
                    repair_drawing = ui.html("", sanitize=False).classes("w-full")
                    repair_detail = ui.label("No trajectories have been modified.")

        def draw() -> None:
            drawing.set_source(svg_data_uri(render_svg(
                track, position, history, obstacles,
                None if last is None else last.original,
                None if last is None or last.repair is None else last.reference,
                None if last is None else last.prediction)))

        def show_repair() -> None:
            if repair_choice.value is None:
                return
            event = repairs[int(repair_choice.value)]
            repair_drawing.set_content(render_svg(track, event.original[0], [],
                                                   event.obstacles, event.original,
                                                   event.repaired))
            repair_detail.set_text(f"Step {event.step + 1}: {event.reason}. "
                                   "Yellow dashed is original; blue is repaired.")

        def refresh_obstacles() -> None:
            selected.set_options({i: f"Obstacle {i + 1}" for i in range(len(obstacles))},
                                 value=len(obstacles) - 1 if obstacles else None)
            draw()

        def choose_obstacle() -> None:
            if selected.value is None:
                return
            item = obstacles[int(selected.value)]
            arc_input.set_value(round(item.arc, 2))
            lateral_input.set_value(round(item.lateral, 3))

        def drag_obstacle(event) -> None:
            nonlocal obstacles, drag_index, drag_original, last_preview
            kind = event.type
            if kind == "pointerdown":
                if busy or drag_index is not None or event.button != 0:
                    return
                try:
                    point = image_to_world(track, event.image_x, event.image_y)
                except ValueError:
                    return
                if not obstacles:
                    return
                distances = [float(np.linalg.norm(obstacle_center(track, item) - point))
                             for item in obstacles]
                index = int(np.argmin(distances))
                if distances[index] * SVG_SIZE / circuit_viewport(track)[2] > 22:
                    return
                timer.deactivate()
                drag_index, drag_original = index, obstacles[index]
                selected.set_value(index)
                status.set_text("Paused: drag the obstacle, then release it on the circuit")
                return
            if drag_index is None:
                return
            if kind in {"pointercancel", "pointerleave"}:
                obstacles = tuple(drag_original if i == drag_index else item
                                  for i, item in enumerate(obstacles))
                drag_index, drag_original = None, None
                choose_obstacle()
                draw()
                return
            if kind not in {"pointermove", "pointerup"}:
                return
            try:
                moved = obstacle_from_image(track, event.image_x, event.image_y,
                                            drag_original.radius)
            except ValueError:
                if kind == "pointerup":
                    obstacles = tuple(drag_original if i == drag_index else item
                                      for i, item in enumerate(obstacles))
                    drag_index, drag_original = None, None
                    choose_obstacle()
                    draw()
                    ui.notify("Drop obstacle on the circuit", type="warning")
                return
            obstacles = tuple(moved if i == drag_index else item
                              for i, item in enumerate(obstacles))
            if kind == "pointerup":
                drag_index, drag_original = None, None
                choose_obstacle()
                draw()
                status.set_text("Obstacle moved; next step will sense its new position")
            elif time.perf_counter() - last_preview >= 0.05:
                last_preview = time.perf_counter()
                draw()

        def record_repair(event: RepairEvent) -> None:
            repairs.append(event)
            repair_choice.set_options(
                {i: f"Step {entry.step + 1} · {entry.reason}"
                 for i, entry in enumerate(repairs)}, value=len(repairs) - 1)
            show_repair()
            ui.notify("a trajectory has been modified", type="warning")

        def edit_obstacle(action: str) -> None:
            nonlocal obstacles
            if busy or drag_index is not None:
                ui.notify("Finish dragging or wait for the current step", type="warning")
                return
            if action == "add" and len(obstacles) >= MAX_OBSTACLES:
                ui.notify(f"At most {MAX_OBSTACLES} obstacles", type="warning")
                return
            index = selected.value
            if action != "add" and index is None:
                ui.notify("Select an obstacle first", type="warning")
                return
            try:
                if action == "remove":
                    obstacles = tuple(item for i, item in enumerate(obstacles) if i != index)
                else:
                    item = PlacedObstacle(float(arc_input.value), float(lateral_input.value))
                    obstacle_center(track, item)
                    if action == "add":
                        obstacles += (item,)
                    else:
                        obstacles = tuple(item if i == index else old
                                          for i, old in enumerate(obstacles))
                refresh_obstacles()
            except (TypeError, ValueError) as error:
                ui.notify(str(error), type="warning")

        async def take_step() -> None:
            nonlocal position, previous, last, busy, step_number
            if drag_index is not None:
                timer.deactivate()
                return
            if busy:
                return
            busy = True
            advance.disable()
            status.set_text(f"Step {step_number + 1}: sensing, detecting, repairing and solving MPC...")
            try:
                result = await run.io_bound(advance_live, model, detector, track,
                                            vehicle, planner, position.copy(), previous.copy(),
                                            obstacles, step_number)
                last = result
                position, previous = result.position, result.control
                history.append(position.copy())
                step_number += 1
                if result.repair is not None:
                    record_repair(result.repair)
                status.set_text(f"Step {step_number} · t = {step_number * planner.dt:.1f} s"
                                f" · segment clearance {result.minimum_clearance:+.2f} m")
                draw()
            except (ValueError, RuntimeError, TimeoutError, ArithmeticError) as error:
                timer.deactivate()
                if isinstance(error, LiveStepFailure) and error.repair is not None:
                    record_repair(error.repair)
                status.set_text(f"Stopped: {str(error)[:160]}")
                ui.notify("Vehicle stopped; inspect the status", type="negative")
            finally:
                busy = False
                advance.enable()

        def reset_drive() -> None:
            nonlocal position, previous, history, repairs, last, step_number
            if busy or drag_index is not None:
                ui.notify("Finish dragging or wait for the current step", type="warning")
                return
            timer.deactivate()
            position = track.point(0.0).copy()
            previous = np.zeros(2)
            history = [position.copy()]
            repairs = []
            last = None
            step_number = 0
            repair_choice.set_options({}, value=None)
            repair_drawing.set_content("")
            repair_detail.set_text("No trajectories have been modified.")
            status.set_text("Paused at start")
            draw()

        timer = ui.timer(planner.dt, take_step, active=False)
        play.on_click(timer.activate)
        pause.on_click(timer.deactivate)
        advance.on_click(take_step)
        reset.on_click(reset_drive)
        add.on_click(lambda: edit_obstacle("add"))
        move.on_click(lambda: edit_obstacle("move"))
        remove.on_click(lambda: edit_obstacle("remove"))
        selected.on_value_change(lambda _: choose_obstacle())
        drawing.on_mouse(drag_obstacle)
        repair_choice.on_value_change(lambda _: show_repair())

    ui.run(host="127.0.0.1", port=args.port, title="Live circuit demo",
           reload=False, show=False)
    return 0


if __name__ in {"__main__", "__mp_main__"}:
    raise SystemExit(main())
