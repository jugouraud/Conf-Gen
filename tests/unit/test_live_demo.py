"""Forward sensor behavior for the local closed-loop circuit demo."""

import numpy as np
import pytest

from backend.src.expert.track import TrackSpec, track_for
from frontend.live_demo import (
    LOOKAHEAD_METRES,
    SVG_SIZE,
    PlacedObstacle,
    circuit_viewport,
    mpc_target,
    obstacle_from_image,
    sensed_obstacles,
)


def test_forward_sensor_uses_track_distance_and_wraps_at_lap_end() -> None:
    track = track_for(TrackSpec())
    start = track.length - 2.0
    near_finish = PlacedObstacle(track.length - 1.0, 0.0)
    after_finish = PlacedObstacle(3.0, 0.0)
    behind = PlacedObstacle(start - 0.5, 0.0)
    outside = PlacedObstacle(LOOKAHEAD_METRES + 3.0, 0.0)

    assert sensed_obstacles(track, start, (near_finish, after_finish, behind, outside)) == (
        near_finish, after_finish,
    )


def test_mpc_tracks_generated_spatial_path_at_physical_speed() -> None:
    phase = np.linspace(0, 1, 97)
    quintic = phase**3 * (10 - 15 * phase + 6 * phase**2)
    path = np.column_stack((8 * quintic, np.zeros_like(phase)))

    target = mpc_target(path, window=8, dt=0.4)

    assert target.shape == (9, 2)
    assert np.allclose(target[0], [0, 0])
    assert np.allclose(target[1, 0], 0.24, atol=0.002)
    assert np.all(np.diff(target[:, 0]) > 0)


def test_drag_drop_maps_image_position_to_circuit_and_rejects_off_road() -> None:
    track = track_for(TrackSpec())
    arc = 0.3 * track.length
    point = track.point(arc) + 0.2 * track.normal(arc)
    x0, y0, side = circuit_viewport(track)
    image_x = (point[0] - x0) * SVG_SIZE / side
    image_y = (1 - (point[1] - y0) / side) * SVG_SIZE

    moved = obstacle_from_image(track, image_x, image_y, 0.16)

    assert moved.arc == pytest.approx(arc, abs=0.05)
    assert moved.lateral == pytest.approx(0.2, abs=0.02)
    assert moved in sensed_obstacles(track, arc - 1, (moved,))
    off_road = track.point(arc) + 0.6 * track.normal(arc)
    off_x = (off_road[0] - x0) * SVG_SIZE / side
    off_y = (1 - (off_road[1] - y0) / side) * SVG_SIZE
    with pytest.raises(ValueError, match="Drop obstacle on the circuit"):
        obstacle_from_image(track, off_x, off_y, 0.16)
    with pytest.raises(ValueError, match="Drop obstacle on the circuit"):
        obstacle_from_image(track, SVG_SIZE / 2, SVG_SIZE / 2, 0.16)
