"""Relative-geometry retrieval and XY spline-correction alignment."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.trajectory_flow.directional_selection import run_directional_selection
from backend.experiments.trajectory_flow.geometry_selection import (
    build_geometry_bank,
    run_geometry_selection,
)

pytestmark = pytest.mark.unit


def context(start=(0., 0.), goal=(2., 0.), obstacles=()):
    """Minimal immutable-context protocol: physical XY predictions at 0..H."""
    return SimpleNamespace(state=start, goal=goal, horizon=4, obstacles=tuple(
        SimpleNamespace(centers=np.asarray(centers), radius=radius)
        for centers, radius in obstacles))


def obstacle(center, radius=.2):
    return (np.tile(center, (5, 1)), radius)


def bank_and_midpoints():
    # Supply known erased coordinates; test retrieval independently of fitting LEACE.
    mids = np.zeros((4, 6))
    mids[:, 4] = [0., .1, 10., 0.]
    safe = np.zeros_like(mids)
    safe[:, 4] = [2., 1., 3., 4.]
    bank = SimpleNamespace(shape=(1, 6), paired_count=4, safe=safe,
        unsafe=np.zeros_like(safe), safe_ids=("s0", "s1", "s2", "s3"),
        unsafe_ids=("u0", "u1", "u2", "u3"),
        eraser=SimpleNamespace(transform=lambda x: x))
    return bank, mids


def test_relative_geometry_rotation_translation_and_obstacle_order():
    first = context(obstacles=(obstacle((1., .5)), obstacle((.5, -.25))))
    rotation = np.array([[0., -1.], [1., 0.]])
    offset = np.array([8., 4.])
    second = context(tuple(offset), tuple(rotation @ np.array(first.goal) + offset),
        tuple((o.centers @ rotation.T + offset, o.radius) for o in reversed(first.obstacles)))
    groups = build_geometry_bank([first, second], np.zeros((2, 6)))
    np.testing.assert_allclose(groups[2].features[0], groups[2].features[1], atol=1e-12)
    np.testing.assert_allclose(groups[2].frames[1], rotation @ groups[2].frames[0])
    assert groups[2].geometry_scale == 1.


def test_geometry_and_hybrid_choose_compatible_reference_and_rotate_only_correction():
    bank, mids = bank_and_midpoints()
    contexts = [context(obstacles=(obstacle((1., 4.)),)),
                context(goal=(0., 2.), obstacles=(obstacle((0., 1.)),)),
                context(obstacles=(obstacle((1., 2.)),)), context()]
    groups = build_geometry_bank(contexts, mids)
    query = context(obstacles=(obstacle((1., 0.)),))
    scale = np.array([[2., 3.]])
    args = (bank, mids, groups, query, np.zeros((1, 6)))
    leace, geometry, hybrid, aligned = [run_geometry_selection(*args, mode=mode, target_scale=scale)
        for mode in ("leace", "geometry", "hybrid", "aligned")]
    assert leace.correction.pairs == (("s0", "u0"),)
    original = run_directional_selection(bank, mids, np.zeros((1, 6)), beta=1.,
        mode="nearest", eligible=np.array([True, True, True, False]))
    assert original.pairs == leace.correction.pairs
    assert original.distances == leace.correction.distances
    np.testing.assert_array_equal(original.values, leace.correction.values)
    assert geometry.correction.pairs == hybrid.correction.pairs == aligned.correction.pairs == (("s1", "u1"),)
    assert geometry.geometry_distance == 0.
    assert hybrid.correction.distances == aligned.correction.distances
    assert hybrid.correction.weights == aligned.correction.weights == (1.,)
    np.testing.assert_array_equal(hybrid.correction.values, [[0., 0., 0., 0., 1., 0.]])
    # Reference chord +Y, query +X: world +X rotates to -Y, after undoing
    # and restoring anisotropic normalization (2 metres / 3 metres).
    np.testing.assert_allclose(aligned.correction.values, [[0., 0., 0., 0., 0., -2./3.]])
    assert hybrid.leace_distance == pytest.approx(.1)
    assert hybrid.correction.distances[0] == pytest.approx(.5 * .1 / groups[1].leace_scale)
    np.testing.assert_array_equal(bank.safe[:, 4], [2., 1., 3., 4.])


def test_obstacle_free_and_degenerate_queries_have_explicit_compatibility():
    bank, mids = bank_and_midpoints()
    groups = build_geometry_bank([context(), context(), context(), context(goal=(0., 0.))], mids)
    args = (bank, mids, groups)
    def choose(query):
        return run_geometry_selection(*args, query, np.zeros((1, 6)), mode="geometry",
                                      target_scale=np.ones((1, 2)))
    assert choose(context()).correction.pairs == (("s0", "u0"),)  # stable ties
    assert choose(context(obstacles=(obstacle((1., 0.)),))) is None
    assert choose(context(goal=(0., 0.))) is None
    assert groups[0].features.shape == (3, 1)  # no fictitious obstacle


def test_dynamic_predictions_use_physical_start_midpoint_end():
    static = context(obstacles=(obstacle((1., 0.)),))
    moving = context(obstacles=((np.array([[1., 0.], [1., 0.], [1., 1.], [1., 0.], [1., 2.]]), .2),))
    groups = build_geometry_bank([static, moving], np.zeros((2, 6)))
    # Length then longitudinal/lateral at 0, H//2, H and normalized radius.
    differing = np.flatnonzero(groups[1].features[0] != groups[1].features[1])
    np.testing.assert_array_equal(differing, [4, 6])
    assert groups[1].leace_scale == 1.


@pytest.mark.parametrize("scale", [np.zeros((1, 2)), np.ones((2, 2)), np.array([[1., np.nan]])])
def test_alignment_rejects_invalid_normalization(scale):
    bank, mids = bank_and_midpoints()
    groups = build_geometry_bank([context()] * 4, mids)
    with pytest.raises(ValueError, match="alignment"):
        run_geometry_selection(bank, mids, groups, context(), np.zeros((1, 6)),
                               mode="aligned", target_scale=scale)


def test_development_fit_rejects_mismatched_rows():
    with pytest.raises(ValueError, match="rows differ"):
        build_geometry_bank([context()], np.zeros((2, 6)))
