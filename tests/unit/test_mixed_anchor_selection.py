"""Nearest safe anchor and finite joint acceptance semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.trajectory_flow.mixed_anchor_selection import (
    SafeAnchorRecord,
    run_mixed_anchor_selection,
)
from backend.experiments.trajectory_flow.mixed_anchor_sweep import (
    choose_strength,
    joint_accepted,
)

pytestmark = pytest.mark.unit


def test_nearest_compatible_in_retrieved_subset():
    observation = {"track": {"layout": "silverstone"}, "obstacles": [{}]}
    bank = SimpleNamespace(safe=np.array([[0., 0.], [1., 0.], [2., 0.]]),
                           safe_ids=("a", "b", "c"))
    providers = {key: SafeAnchorRecord(key, observation, name, 1, np.zeros((2, 2)))
                 for key, name in zip(bank.safe_ids, ("right", "left", "left"), strict=True)}
    query = np.array([[0., 0.]])
    scores = SimpleNamespace(safe_indices=np.array([[2, 0]]))
    assert run_mixed_anchor_selection(bank, scores, query, providers, observation, "left").sample_id == "c"
    scores.safe_indices = None
    assert run_mixed_anchor_selection(bank, scores, query, providers, observation, "left").sample_id == "b"
    assert run_mixed_anchor_selection(bank, scores, query, providers, observation, "nominal") is None


def test_closed_unsafe_boundary_and_nonmonotone_search():
    thresholds = {"r_safe": 1., "r_unsafe": 2.}
    assert not joint_accepted(1., 2., thresholds)
    assert joint_accepted(1., 2.01, thresholds)
    assert not joint_accepted(1.01, 3., thresholds)
    candidates = [dict(strength=x, signature_accepted=ok, label=label)
                  for x, ok, label in [(0., False, "unsafe"), (.2, True, "unsafe"),
                                       (.6, False, "safe"), (1., True, "safe")]]
    assert choose_strength(candidates) == 1  # physical labels never select the amplitude
    assert choose_strength([candidates[0]]) is None
    assert choose_strength([candidates[0], candidates[-1]]) == 1
