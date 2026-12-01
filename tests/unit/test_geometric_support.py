import numpy as np
import pytest
import torch

from backend.src.trajectory_flow.geometric_support import (
    GeometricSupport, geometry_features, geometry_scales, transport_coefficients,
)


ROAD = np.array([[x, y] for x in range(5) for y in (1., -1.)])
SCALES = np.ones((2, 2))


def test_support_is_translation_and_rotation_invariant():
    start, goal, obstacle = np.array([0., 0.]), np.array([4., 0.]), np.array([2., .2])
    baseline = np.stack((start, goal))
    first = GeometricSupport.from_scene(start, goal, obstacle, baseline, .4, ROAD)
    rotation = np.array([[0., 1.], [-1., 0.]])
    shift = np.array([12., -4.])
    second = GeometricSupport.from_scene(start @ rotation + shift, goal @ rotation + shift,
                    obstacle @ rotation + shift, baseline @ rotation + shift, .4, ROAD @ rotation + shift)
    np.testing.assert_allclose(first.vectors, second.vectors, atol=1e-12)
    assert first.kind == second.kind == "blocking"
    np.testing.assert_allclose(geometry_features(first.vectors, first.kind, SCALES),
                               geometry_features(second.vectors, second.kind, SCALES), atol=1e-12)


def test_absent_and_nonblocking_have_no_infinite_arithmetic():
    baseline = [[0., 0.], [4., 0.]]
    absent = GeometricSupport.from_scene(*baseline, None, baseline, .4, ROAD)
    other_absent = GeometricSupport.from_scene([0., 0.], [5., 0.], None, baseline, .4, ROAD)
    nonblocking = GeometricSupport.from_scene(*baseline, [5., 0.], baseline, .4, ROAD)
    blocking = GeometricSupport.from_scene(*baseline, [2., .4], baseline, .4, ROAD)
    assert np.linalg.norm(geometry_features(absent.vectors, "absent", SCALES)
                          - geometry_features(other_absent.vectors, "absent", SCALES)) == pytest.approx(np.sqrt(.7))
    assert nonblocking.kind == "nonblocking"
    assert blocking.kind == "blocking"
    assert np.isfinite(absent.vectors).all()


def test_blocking_uses_curved_track_baseline_not_chord():
    support = GeometricSupport.from_scene([0., 0.], [4., 0.], [2., 2.],
                                          [[0., 0.], [2., 2.], [4., 0.]], .4, ROAD)
    assert support.kind == "blocking"


def test_drift_signature_rotates_in_physical_units():
    support = GeometricSupport.from_scene([0., 0.], [0., 2.], None, [], .4, ROAD)
    values = np.array([[0., 0., 0., 0., 1., 2.]])
    np.testing.assert_allclose(support.signature(values, [[2., 3.]]), [[6., -2.]])


def test_transport_inverse_and_velocity_with_anisotropic_normalization():
    mean = torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64)
    scale = torch.tensor([[2., 4.], [.5, 3.]], dtype=torch.float64)
    rotation = torch.tensor([[0., 1.], [-1., 0.]], dtype=torch.float64)
    x = torch.tensor([.2, -.3, .4, .5], dtype=torch.float64)
    v = torch.tensor([1., 2., -3., .5], dtype=torch.float64)
    transformed = transport_coefficients(x, mean, scale, rotation)
    torch.testing.assert_close(transport_coefficients(transformed, mean, scale, rotation.T), x)
    torch.testing.assert_close(transport_coefficients(x + v, mean, scale, rotation) - transformed,
                               transport_coefficients(v, mean, scale, rotation, derivative=True))


def test_retrieval_uses_same_context_indices_for_both_classes():
    from backend.experiments.trajectory_flow.geometric_detection import GeometricBank, accepted

    support = GeometricSupport.from_scene([0., 0.], [4., 0.], [2., 0.], [[0., 0.], [4., 0.]], .4, ROAD)
    geometries = geometry_features(
        np.stack((support.vectors + 2, support.vectors, support.vectors + 1)), "blocking", SCALES)
    safe = np.array([[[0., 0.]], [[2., 0.]], [[3., 0.]]])
    unsafe = np.array([[[9., 0.]], [[6., 0.]], [[1., 0.]]])
    bank = GeometricBank(({}, {}, {}), {("blocking", "left"): (np.arange(3), geometries, safe, unsafe)}, 1,
                         {"blocking:left": SCALES})
    ds, du, indices = bank.score(support, "left", [[0., 0.]])
    np.testing.assert_array_equal(indices, [1])
    assert ds == 2 and du == 6
    assert accepted(ds, du, {"r_safe": 2, "r_unsafe": 5})
    with pytest.raises(ValueError, match="No compatible bank"):
        bank.score(support, "right", [[0., 0.]])


def test_safe_only_scoring_does_not_invent_unsafe_distance():
    from backend.experiments.trajectory_flow.geometric_detection import GeometricBank, accepted

    support = GeometricSupport.from_scene([0., 0.], [4., 0.], None, [], .4, ROAD)
    bank = GeometricBank(({},), {("absent", "nominal"): (
        np.array([0]), geometry_features(support.vectors[None], "absent", SCALES),
        np.array([[[1., 0.]]]), None)}, 50, {"absent:nominal": SCALES})
    ds, du, indices = bank.score(support, "nominal", [[0., 0.]])
    np.testing.assert_array_equal(indices, [0])
    assert ds == 1 and du is None
    assert accepted(ds, du, {"r_safe": 1, "r_unsafe": None})
    assert not accepted(ds, du, {"r_safe": .5, "r_unsafe": None})


@pytest.mark.parametrize("kind", ["absent", "blocking", "nonblocking"])
def test_road_geometry_changes_distance_even_with_identical_endpoint_obstacle_vectors(kind):
    base = np.zeros((13, 2))
    changed = base.copy()
    changed[3:, 1] = 2
    features = geometry_features(np.stack((base, changed)), kind, SCALES)
    assert np.linalg.norm(features[0] - features[1]) == pytest.approx(2 * np.sqrt(.3))
    scales = geometry_scales(np.stack((base, changed)), kind)
    np.testing.assert_allclose(scales, [[.05, .05], [.05, 1.]])


def test_absent_embedding_ignores_obstacle_placeholder():
    vectors = np.zeros((2, 13, 2))
    vectors[1, 1:3] = 999
    result = geometry_features(vectors, "absent", SCALES)
    np.testing.assert_array_equal(result[0], result[1])


def test_maximin_replaces_failed_candidate_without_counting_it_as_covered():
    from backend.experiments.trajectory_flow.geometric_selection import MaximinSelection

    selector = MaximinSelection(np.array([[0.], [1.], [2.], [9.], [10.]]))
    first = selector.next_index()
    assert first == 2
    selector.retain(first)
    failed = selector.next_index()
    assert failed == 4
    replacement = selector.next_index()
    assert replacement == 3
    selector.retain(replacement)
    assert selector.next_index() == 0
    assert selector.retained == [2, 3]
    np.testing.assert_allclose(selector.nearest, [4., 1., 0., 0., 1.])


def test_retrieval_prefers_same_road_among_identical_obstacle_geometries():
    from backend.experiments.trajectory_flow.geometric_detection import GeometricBank

    support = GeometricSupport.from_scene([0., 0.], [4., 0.], [2., 0.],
                                          [[0., 0.], [4., 0.]], .4, ROAD)
    different = support.vectors.copy()
    different[3:, 1] += 1
    rows = tuple({"support": vectors, "kind": "blocking", "guidance": "left"}
                 for vectors in (different, support.vectors))
    geometries = geometry_features(np.stack([row["support"] for row in rows]), "blocking", SCALES)
    safe = np.array([[[0., 0.]], [[1., 0.]]])
    unsafe = safe + 2
    bank = GeometricBank(rows, {("blocking", "left"): (np.arange(2), geometries, safe, unsafe)},
                         1, {"blocking:left": SCALES})
    _, _, indices = bank.score(support, "left", [[0., 0.]])
    np.testing.assert_array_equal(indices, [1])
    assert bank.distance_to(support, "left", 1) == 0
    assert bank.distance_to(support, "left", 0) == pytest.approx(np.sqrt(.3))
