import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_detection.calibrate_detection import run_detection_calibration
from backend.experiments.local_sdf_detection.evaluate_detection import run_detection_evaluation
from backend.experiments.local_sdf_detection.prepare_detection import probe_signature, unconditional_probes
from backend.experiments.local_sdf_detection.score_cohort import run_cohort_scoring
from backend.src.codre.select_anchors import CONFIGURATIONS, build_anchor_bank


class LinearField:
    """Analytic field fixture, not a trained or physical model."""

    target_mean = torch.zeros(1)

    def assert_frozen(self):
        pass

    def initialize(self, context, rng, warm):
        return torch.tensor(rng.standard_normal(2), dtype=torch.float32)

    def baseline(self, x, t):
        return torch.ones_like(x)

    def drift(self, x, t, context, guidance):
        assert guidance == "nominal"
        return self.baseline(x, t) + context * x


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_shared_probes_are_unconditional_and_seeded(solver):
    model = LinearField()
    states, times, seeds = unconditional_probes(model, [2., 3.], seed=7, per_path=3, steps=6, solver=solver)
    again, again_times, again_seeds = unconditional_probes(model, [99., -10.], seed=7, per_path=3, steps=6, solver=solver)
    np.testing.assert_array_equal(states, again)
    np.testing.assert_array_equal(times, again_times)
    np.testing.assert_array_equal(seeds, again_seeds)
    assert len(set(seeds)) == 2 and not states.flags.writeable and not times.flags.writeable
    np.testing.assert_allclose(times, [0, 1/3, 2/3] * 2)
    np.testing.assert_allclose(states[1:3] - states[0], np.repeat(times[1:3, None], 2, axis=1), atol=1e-6)
    np.testing.assert_allclose(probe_signature(model, 2., states, times), 2 * states, atol=1e-6)


def _row(label, ds, du, feasible=True):
    return dict(label=label, d_safe=ds, d_unsafe=du, dynamic_feasible=feasible)


def test_conformal_boundaries_unresolved_and_dynamic_failures(tmp_path):
    calibration = [_row("safe", 1., 2., False), _row("safe", 2., 3.),
                   _row("unsafe", 4., 1.), _row("unsafe", 3., .5),
                   _row("indeterminate", 99., 99.), _row("unavailable", None, None, False)]
    thresholds = run_detection_calibration({n: calibration for n in CONFIGURATIONS}, tmp_path,
                                           alpha=.5, unsafe_alpha=.5)
    assert thresholds["fixed"]["r_safe"] == 2 and thresholds["fixed"]["r_unsafe"] == 1
    assert thresholds["fixed"]["safe_n"] == 2 and thresholds["fixed"]["unresolved_n"] == 2
    test = [_row("safe", 2., 2., False), _row("safe", 1., 1.),
            _row("unsafe", 3., 2.), _row("unsafe", 1., 2.),
            _row("indeterminate", 3., 4.), _row("unavailable", None, None, False)]
    reports = run_detection_evaluation({n: test for n in CONFIGURATIONS}, thresholds, tmp_path,
                                       split="generalization_test")
    report = reports[0]
    assert (report["true_positive"], report["false_positive"], report["true_negative"], report["false_negative"]) == (1, 1, 1, 1)
    assert report["safe_region_coverage"] == 1 and report["unsafe_region_coverage"] == 0
    assert report["dynamic_failure_n"] == 2 and report["unscorable_n"] == 1
    rows = [json.loads(line) for line in (tmp_path / "fixed/generalization_test_decisions.jsonl").read_text().splitlines()]
    assert rows[0]["flagged"] is False and rows[1]["unsafe_flag"] is True
    assert rows[-2]["flagged"] is True and rows[-1]["flagged"] is None
    one_class = run_detection_evaluation({"fixed": test[:2]}, thresholds, tmp_path, split="paired_test")[0]
    assert one_class["auroc"] is None and one_class["auprc"] is None and one_class["unsafe_flagged_rate"] is None


@pytest.mark.parametrize("alpha,rows", [(.05, [_row("safe", 1., 2.), _row("unsafe", 3., 1.)]),
                                        (.5, [_row("safe", 1., 2.)]),
                                        (.5, [_row("safe", 0., 2.), _row("unsafe", 3., 1.)])])
def test_invalid_calibration_fails_closed(tmp_path, alpha, rows):
    with pytest.raises(ValueError):
        run_detection_calibration({"fixed": rows}, tmp_path, alpha=alpha, unsafe_alpha=alpha)
    assert not (tmp_path / "calibration.json").exists()


def test_primary_only_scoring_preserves_unavailable_rows(tmp_path):
    safe, unsafe = np.array([[[0., 1.]], [[2., 1.]]]), np.array([[[0., 3.]], [[2., 3.]]])
    bank = build_anchor_bank(safe, unsafe, ("s1", "s2"), ("u1", "u2"), k=1, method="euclidean", rcond=1e-10)
    records = []
    for i, (label, sdf) in enumerate((("safe", [1.]), ("unsafe", [2.]), ("unavailable", None))):
        context = dict(geometry_id=f"g{i}", scene_id=f"c{i}", sdf=sdf)
        primary = dict(scene_id=f"c{i}", seed=1, label=label, dynamic_feasible=False, failure_types=["dynamic_limits"])
        records.append(dict(split="calibration", base_id=f"b{i}", geometry_id=f"g{i}", scenario="clear",
                            context=context, primary=primary, seed_replicates=[dict(primary, seed=2, label="unsafe")]))
    path = tmp_path / "calibration.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    inputs = SimpleNamespace(bank=bank, model=LinearField(), signature=lambda c: np.array([[0., c["sdf"][0]]]))
    results = run_cohort_scoring(tmp_path, "calibration", 3, inputs)
    for rows in results.values():
        assert [r["label"] for r in rows] == ["safe", "unsafe", "unavailable"]
        assert all(r["seed"] == 1 for r in rows)
        assert rows[-1]["d_safe"] is None and rows[0]["dynamic_feasible"] is False
    assert results["fixed"][0]["d_safe"] == 0
    path.write_text(path.read_text() + json.dumps(records[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="geometry reused"):
        run_cohort_scoring(tmp_path, "calibration", 4, inputs)
