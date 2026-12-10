"""Separate nominal safe-only scoring and calibration; no phantom unsafe bank."""

import numpy as np
import pytest

from backend.experiments.local_sdf_independent.score_context import ClassBank, run_context_scoring
from backend.experiments.local_sdf_detection.calibrate_detection import run_detection_calibration
from backend.experiments.local_sdf_detection.evaluate_detection import run_detection_evaluation
from backend.experiments.local_sdf_repair.repair_field import accepts


def test_clear_bank_scores_only_safe_and_rejects_obstacle_query():
    bank = ClassBank(('a', 'b', 'c'), (None,)*3,
                     np.array([[8., 1., 5., 0., 0.], [9., 1., 5., 0., 0.], [10., 1., 5., 0., 0.]]),
                     np.array([[[0.]], [[1.]], [[2.]]]))
    score = run_context_scoring(np.array([8., 1., 5., 0., 0.]), np.array([[.5]]), bank, None, 1)
    assert score.safe == .5 and score.unsafe is None and score.unsafe_indices == ()
    with pytest.raises(ValueError):
        run_context_scoring(np.zeros(8), np.array([[.5]]), bank, None, 1)


def test_safe_only_threshold_and_decisions(tmp_path):
    rows = [dict(label='safe', d_safe=float(i+1), d_unsafe=None,
                 dynamic_feasible=True) for i in range(20)]
    rules = run_detection_calibration({'clear': rows}, tmp_path, alpha=.1,
                                     unsafe_alpha=.05, safe_only=True)
    rule = rules['clear']
    assert rule['r_unsafe'] is None and rule['r_safe'] == 19.
    assert accepts((19., None), rule) and not accepts((20., None), rule)
    test = [dict(rows[0], d_safe=18.), dict(rows[0], d_safe=21.),
            dict(rows[0], label='unsafe', d_safe=25.)]
    report = run_detection_evaluation({'clear': test}, rules, tmp_path, split='test')[0]
    assert report['safe_false_positive_rate'] == .5
    assert report['unsafe_flagged_rate'] == 1.
    assert report['unsafe_region_coverage'] is None
