"""Binary LEACE and contextual retrieval invariants independent of model inference."""

import numpy as np
import pytest

from backend.src.trajectory_flow.adaptive_anchors import (
    build_anchor_bank,
    fit_leace,
    score_anchor_banks,
    selected_ids,
)

pytestmark = pytest.mark.unit


def test_leace_matches_dense_pdf_projection_with_singular_covariance():
    rng = np.random.default_rng(17)
    base = rng.normal(size=(12, 3))
    s = np.column_stack((base, base[:, 0] + base[:, 1]))
    u = s + [2.0, 0.5, -1.0, 2.5]
    eraser = fit_leace(s, u, 1e-10)
    train = np.concatenate((s, u))
    mean = train.mean(axis=0)
    cov = (train - mean).T @ (train - mean) / len(train)
    eig, vectors = np.linalg.eigh(cov)
    keep = eig > 1e-10 * eig[-1]
    w = (vectors[:, keep] / np.sqrt(eig[keep])) @ vectors[:, keep].T
    b = w @ ((u - s).mean(axis=0)[:, None] / 4)
    query = rng.normal(size=(6, 4))  # includes points outside training span
    expected = query - (np.linalg.pinv(w) @ b @ np.linalg.pinv(b) @ w @ (query - mean).T).T
    np.testing.assert_allclose(eraser.transform(query), expected, atol=1e-10)
    np.testing.assert_allclose(eraser.transform(s).mean(axis=0), eraser.transform(u).mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(eraser.transform(eraser.transform(query)), eraser.transform(query), atol=1e-10)


def _bank(safe, unsafe, k, method="anchor_static"):
    return build_anchor_bank(np.asarray(safe)[:, None, :], np.asarray(unsafe)[:, None, :],
                             tuple(f"s{i}" for i in range(len(safe))),
                             tuple(f"u{i}" for i in range(len(unsafe))),
                             k=k, method=method, rcond=1e-10)


def test_pair_mean_retrieves_both_members_and_scores_original_space():
    bank = _bank([[0., 0.], [10., 0.]], [[0., 8.], [10., 8.]], 1)
    scores = score_anchor_banks(bank, np.array([[[1., 7.]]]))
    pair = scores["pair_mean"]
    assert pair.safe_indices.tolist() == pair.unsafe_indices.tolist() == [[0]]
    assert pair.safe[0] == pytest.approx(np.sqrt(50))
    assert pair.unsafe[0] == pytest.approx(np.sqrt(2))
    assert scores["leace"].safe[0] == pytest.approx(np.sqrt(50))
    assert scores["leace"].unsafe[0] == pytest.approx(np.sqrt(2))


def test_leace_selects_each_class_independently():
    bank = _bank([[0., 0.], [2., 0.], [4., 0.]], [[3., 8.], [0., 8.], [3., 8.]], 1)
    # Mean x is the same in the two classes, so only y is erased (up to obliqueness).
    q = np.array([[[0.1, 0.0]]])
    scores = score_anchor_banks(bank, q)["leace"]
    ps = bank.eraser.transform(q.reshape(1, -1))[0]
    expected_s = np.linalg.norm(bank.projected_safe - ps, axis=1).argmin()
    expected_u = np.linalg.norm(bank.projected_unsafe - ps, axis=1).argmin()
    assert scores.safe_indices[0, 0] == expected_s == 0
    assert scores.unsafe_indices[0, 0] == expected_u == 1
    assert scores.unsafe[0] == pytest.approx(np.linalg.norm(q[0, 0] - bank.unsafe[expected_u]))


@pytest.mark.parametrize("method", ["euclidean", "anchor_static"])
def test_full_k_recovers_fixed_scores(method):
    rng = np.random.default_rng(29)
    bank = _bank(rng.normal(size=(9, 4)), rng.normal(size=(9, 4)), 9, method)
    scores = score_anchor_banks(bank, rng.normal(size=(35, 1, 4)))
    for name in ("pair_mean", "leace"):
        np.testing.assert_allclose(scores[name].safe, scores["fixed"].safe)
        np.testing.assert_allclose(scores[name].unsafe, scores["fixed"].unsafe)


def test_identical_fixed_probe_pairs_have_identity_leace_and_no_class_separation():
    s = np.array([[0., 0.], [2., 0.], [4., 0.]])
    bank = _bank(s, s, 1)
    q = np.array([[[1., 0.]]])
    np.testing.assert_array_equal(bank.eraser.transform(q), q)
    scores = score_anchor_banks(bank, q)
    for item in scores.values():
        np.testing.assert_array_equal(item.safe, item.unsafe)
    assert scores["pair_mean"].safe_indices.tolist() == [[0]]
    assert scores["leace"].safe_indices.tolist() == [[0]]


def test_other_query_does_not_change_selection_or_scores():
    bank = _bank([[0., 0.], [10., 0.]], [[0., 8.], [10., 8.]], 1)
    q = np.array([[[1., 7.]]])
    alone = score_anchor_banks(bank, q)
    together = score_anchor_banks(bank, np.concatenate((q, [[[100., 100.]]])))
    for name in alone:
        assert alone[name].safe[0] == pytest.approx(together[name].safe[0])
        assert alone[name].unsafe[0] == pytest.approx(together[name].unsafe[0])


def test_invalid_k_and_nonfinite_features_are_rejected():
    with pytest.raises(ValueError, match="reference bank"):
        _bank([[0., 0.]], [[1., 1.]], 2)
    bank = _bank([[0., 0.]], [[1., 1.]], 1)
    with pytest.raises(ValueError, match="query signatures"):
        score_anchor_banks(bank, np.array([[[np.nan, 0.]]]))


def test_original_signature_distance_is_frobenius_over_sqrt_probe_count():
    bank = build_anchor_bank(np.zeros((1, 2, 2)), np.ones((1, 2, 2)), ("s",), ("u",),
                             k=1, method="euclidean", rcond=1e-10)
    query = np.array([[[3., 4.], [0., 0.]]])
    scores = score_anchor_banks(bank, query)["fixed"]
    assert scores.safe[0] == pytest.approx(5 / np.sqrt(2))


def test_unpaired_nominal_safe_anchor_is_used_without_an_unsafe_partner():
    paired_safe = np.array([[[0., 0.]], [[10., 0.]]])
    paired_unsafe = paired_safe + [0., 8.]
    bank = build_anchor_bank(paired_safe, paired_unsafe, ("s0", "s1"), ("u0", "u1"),
                             k=1, method="euclidean", rcond=1e-10,
                             extra_safe=np.array([[[4., 0.]]]), extra_safe_ids=("nominal",))
    scores = score_anchor_banks(bank, np.array([[[4.1, 0.]]]))
    assert len(bank.safe) == 3 and len(bank.unsafe) == bank.paired_count == 2
    assert bank.safe_ids == ("s0", "s1", "nominal")
    assert scores["pair_mean"].safe_indices.tolist() == [[2]]
    assert scores["pair_mean"].unsafe_indices.tolist() == [[0]]
    assert selected_ids(bank, scores["pair_mean"], 0) == {
        "safe_anchor_ids": ["nominal"], "unsafe_anchor_ids": ["u0"]}
    assert scores["leace"].safe_indices.tolist() == [[2]]
    assert scores["fixed"].safe[0] == pytest.approx(0.1)
    np.testing.assert_allclose(bank.eraser.transform(paired_safe.reshape(2, 2)).mean(axis=0),
                               bank.eraser.transform(paired_unsafe.reshape(2, 2)).mean(axis=0))


def test_unpaired_safe_ids_and_shapes_must_match():
    with pytest.raises(ValueError, match="reference bank"):
        build_anchor_bank(np.zeros((1, 1, 2)), np.ones((1, 1, 2)), ("s",), ("u",),
                          k=1, method="euclidean", rcond=1e-10,
                          extra_safe=np.zeros((1, 1, 2)), extra_safe_ids=("s",))
