import numpy as np
import pytest

from backend.experiments.local_sdf_detection.diagnostic_analysis import (
    distance_margin,
    grouped_predictions,
    metrics,
    oracle_diagnostic,
)
from backend.experiments.local_sdf_detection.fresh_calibration import calibrate_rows
from backend.experiments.local_sdf_repair.ungated_diagnostics import summarize_strength


def test_same_condition_oracle_uses_independent_anchors_and_keeps_ties():
    rows = [{"primary": {"seed": 1, "label": label},
             "seed_replicates": [{"seed": 2, "label": "safe"}, {"seed": 3, "label": "unsafe"}]}
            for label in ("safe", "unsafe")]
    result = oracle_diagnostic(rows)
    assert result["eligible"]["auroc"] == .5
    assert result["eligible"]["average_precision"] == .5
    rows[0]["seed_replicates"][0]["seed"] = 1
    with pytest.raises(ValueError, match="seed overlap"):
        oracle_diagnostic(rows)


def test_oracle_reports_missing_anchor_class_without_using_query_label():
    result = oracle_diagnostic([{"primary": {"seed": 1, "label": "unsafe"},
                                "seed_replicates": [{"seed": 2, "label": "safe"}]}])
    assert result["missing_anchor_class"] == 1
    assert result["eligible"]["n"] == 0
    assert result["eligible"]["auroc"] is None


def test_identical_opposite_label_signatures_cannot_be_separated_by_grouped_probe():
    context = np.arange(20, dtype=float).reshape(10, 2)
    x = np.concatenate([context, context])
    labels, groups = np.repeat([0, 1], 10), np.tile(np.arange(10), 2)
    prediction = grouped_predictions(x, labels, groups)
    np.testing.assert_array_equal(prediction[:10], prediction[10:])
    assert metrics(labels, prediction)["auroc"] == .5


def test_distance_margin_is_larger_near_unsafe_anchors():
    score = distance_margin(np.array([[0.], [2.]]), np.array([[0.]]), np.array([[2.]]))
    np.testing.assert_array_equal(score, [-2., 2.])


def test_finite_sample_cutoffs_keep_sign_and_infinite_small_class():
    rows = [{"score": float(i), "physical": {"label": "safe"}} for i in range(19)]
    rows += [{"score": 100., "physical": {"label": "unsafe"}}]
    rows += [{"score": None, "physical": {"label": "unavailable"}}]
    result = calibrate_rows(rows, .05)
    assert result["safe_upper"] == 18.
    assert result["unsafe_negative_upper"] is None and result["unsafe_infinite"]
    assert result["safe_n"] == 19 and result["unsafe_n"] == 1
    rows += [{"score": float(i), "physical": {"label": "unsafe"}} for i in range(101, 119)]
    assert calibrate_rows(rows, .05)["unsafe_negative_upper"] == -100.


def test_ungated_summary_keeps_harms_and_unresolved_outcomes():
    rows = [{"original": {"label": "safe"}, "physical": {"label": "unsafe", "dynamic_feasible": True},
             "signature_improvement": 1., "clearance_improvement_m": -1.},
            {"original": {"label": "unsafe"}, "physical": {"label": "indeterminate", "dynamic_feasible": False},
             "signature_improvement": 0., "clearance_improvement_m": 0.}]
    result = summarize_strength(rows)
    assert result["safe_to_unsafe_n"] == 1 and result["unsafe_to_safe_n"] == 0
    assert result["unresolved_n"] == 1 and result["dynamic_failure_n"] == 1
    assert result["signature_better_clearance_worse_n"] == 1
