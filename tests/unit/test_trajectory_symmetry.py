import numpy as np
import pytest

from backend.src.expert.track import TrackSpec, track_for
from tools.augment_trajectory_symmetry import (
    _flip_guidance,
    _mirror_points,
    _variant_suffix,
)

pytestmark = pytest.mark.unit


def test_centerline_reflection_negates_local_lateral_offset():
    spec = TrackSpec(
        layout="silverstone",
        radii=(32.0, 36.0),
        left_width=0.7,
        right_width=0.7,
    )
    track = track_for(spec)
    arcs = np.array([1.0, 18.0, 79.0, track.length - 2.0])
    offsets = np.array([-0.25, 0.1, 0.3, -0.15])
    points = track.point(arcs) + offsets[:, None] * track.normal(arcs)

    mirrored = _mirror_points(points, spec)
    expected = track.point(arcs) - offsets[:, None] * track.normal(arcs)

    np.testing.assert_allclose(mirrored, expected, atol=1e-8)


def test_reflection_and_time_inversion_swap_guidance_side_when_needed():
    catalogue = {
        (1, 1.0, 0): "left",
        (-1, 1.0, 0): "right",
    }

    guidance = {"name": "left", "side": 1, "speed_scale": 1.0, "obstacle_index": 0}
    assert _flip_guidance(
        guidance,
        catalogue,
        True,
    ) == {"name": "right", "side": -1, "speed_scale": 1.0, "obstacle_index": 0}
    assert _flip_guidance(guidance, catalogue, False) == guidance
    assert _variant_suffix("reverse-mirror") == "-reverse-mirror"
