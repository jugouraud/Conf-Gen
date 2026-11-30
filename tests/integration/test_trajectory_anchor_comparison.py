"""Frozen-score calibration and evaluation using real numerical and artifact APIs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.trajectory_flow.anchor_calibration import (
    fit_joint_thresholds,
    run_anchor_calibration,
)
from backend.experiments.trajectory_flow.anchor_evaluation import (
    evaluate_joint,
    run_anchor_evaluation,
)
from backend.src.trajectory_flow.adaptive_anchors import ClassScores, build_anchor_bank

pytestmark = pytest.mark.integration


def test_separate_calibration_and_test_reports(tmp_path):
    safe = np.array([[[0., 0.]], [[5., 0.]], [[10., 0.]]])
    unsafe = safe + [0., 4.]
    bank = build_anchor_bank(safe, unsafe, ("s0", "s1", "s2"), ("u0", "u1", "u2"),
                             k=1, method="anchor_static", rcond=1e-10)
    def cohort(offset):
        signatures = np.concatenate((safe + [0.2, 0.2 + offset], unsafe + [0.2, -0.2 - offset]))
        return SimpleNamespace(signatures=signatures, rows=[
            {"scenario_id": f"{offset}:{i}", "label": "safe" if i < 3 else "unsafe"}
            for i in range(6)])
    thresholds = run_anchor_calibration(bank, cohort(0), tmp_path, alpha=0.3,
                                        unsafe_alpha=0.3, cap_alpha=None)
    before = (tmp_path / "calibration.json").read_bytes()
    report = run_anchor_evaluation(bank, cohort(0.1), thresholds, tmp_path)
    assert len(report) == 3
    assert thresholds["fixed"]["r_safe"] > thresholds["pair_mean"]["r_safe"]
    assert (tmp_path / "calibration.json").read_bytes() == before
    assert (tmp_path / "comparison.csv").is_file()
    for row in report:
        assert row["safe_test_n"] == row["unsafe_test_n"] == 3
        decisions = [json.loads(line) for line in (tmp_path / row["configuration"] / "test_decisions.jsonl").read_text().splitlines()]
        assert len(decisions) == 6
        assert all(d["flagged"] == (d["safe_flag"] or d["unsafe_flag"]) for d in decisions)
        if row["configuration"] != "fixed":
            assert all(len(d["safe_anchor_ids"]) == len(d["unsafe_anchor_ids"]) == 1 for d in decisions)


def test_joint_boundary_and_coverage_use_existing_inequalities():
    scores = ClassScores(np.array([1., 1., 2., 2.]), np.array([2., 1., 2., 1.]))
    metrics, flags, ranking = evaluate_joint(scores, np.array([False, False, True, True]),
        {"r_safe": 1., "r_unsafe": 1., "r_unsafe_uncapped": 1.})
    assert flags.tolist() == [False, True, True, True]
    assert ranking.tolist() == [1., 1., 2., 2.]
    assert metrics["safe_region_coverage"] == 1.
    assert metrics["safe_joint_acceptance"] == 0.5
    assert metrics["unsafe_flagged_rate"] == 1.


def test_small_or_single_class_calibration_fails_before_final_test():
    scores = ClassScores(np.ones(4), np.ones(4))
    with pytest.raises(ValueError, match="both physical classes"):
        fit_joint_thresholds(scores, np.zeros(4, dtype=bool), alpha=.05, unsafe_alpha=.05, cap_alpha=None)
    with pytest.raises(ValueError, match="Too few independent"):
        fit_joint_thresholds(scores, np.array([False, False, True, True]), alpha=.05, unsafe_alpha=.05, cap_alpha=None)


def test_optional_cap_uses_only_safe_calibration_unsafe_scores():
    labels = np.array([False, False, False, True, True, True])
    scores = ClassScores(np.array([1., 2., 3., 8., 9., 10.]), np.array([2., 3., 4., 5., 6., 7.]))
    thresholds = fit_joint_thresholds(scores, labels, alpha=.3, unsafe_alpha=.3, cap_alpha=.3)
    assert thresholds["r_safe"] == 3.
    assert thresholds["r_unsafe_uncapped"] == 7.
    assert thresholds["r_unsafe"] == 2.
    assert thresholds["cap_rank"] == 1
