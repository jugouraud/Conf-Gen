"""Physical labelling and split/pair contracts; sampler doubles only at inference boundary."""

from dataclasses import replace
import hashlib

import numpy as np
import pytest

from backend.experiments.local_sdf_safety.format_safety_dataset import run_safety_dataset_generation, seed_diagnostics
from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort, run_dataset_audit
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.sample_safety_pairs import choose_compatible_pair, generate_model_reference, run_pair_search
from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.sample_local_references import build_reference_spline

pytestmark = pytest.mark.unit


def scene():
    return LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2.,-3.],[10.,-3.],[10.,3.],[-2.,3.]]),
                      np.array([[4., 0., .4]]), np.array([8., 0.]), 1., "detour", "a"*64, 1)


def path_for(s, amplitude):
    u = np.linspace(0, 1, 33)
    x, y = build_reference_spline(s, 8., amplitude, 0., 0.)
    return np.column_stack((x(u), y(u)))


def test_collision_and_dynamic_feasibility_are_separate():
    cfg, settings, s = LocalDatasetConfig(), SafetySettings(), scene()
    _, safe = run_generated_path_validation(path_for(s, 1.4), s, cfg, settings)
    _, unsafe = run_generated_path_validation(path_for(s, 0.), s, cfg, settings)
    assert safe["label"] == "safe" and safe["dynamic_feasible"]
    assert unsafe["label"] == "unsafe" and unsafe["dynamic_feasible"]
    assert unsafe["clearance_upper_m"] < -.05
    bad = path_for(s, 1.4)
    bad[1, 0] += 1.
    _, report = run_generated_path_validation(bad, s, cfg, settings)
    assert not report["dynamic_feasible"]


def test_between_waypoint_collision_detected():
    cfg, s = LocalDatasetConfig(), scene()
    cfg = replace(cfg, vehicle=replace(cfg.vehicle, footprint_radius=.02))
    s = replace(s, circles=np.array([[4.125, 0., .04]]))
    _, report = run_generated_path_validation(path_for(s, 0.), s, cfg, SafetySettings())
    assert report["label"] == "unsafe"  # collision between x=4 and 4.25


def test_pair_search_same_seed_and_geometry_with_cross_scene_witness():
    cfg, settings, base = LocalDatasetConfig(), SafetySettings(), scene()
    # Model boundary double: different physical conditioning changes path choice.
    # Not evidence of real frozen-model pair yield.
    calls = []
    def sampler(scene_id, s, sdf, seed):
        calls.append(seed)
        return path_for(s, 1.4 if s.circles[0, 0] < 4. else 0.)
    pair, report = run_pair_search(base, "reference-000000-0000", 17, np.random.default_rng(42),
                                  cfg, settings, sampler)
    assert pair is not None
    safe, unsafe, compat = pair
    assert set(calls) == {17} and report["attempts"] <= settings.candidate_budget
    np.testing.assert_array_equal(safe.scene.polygon, unsafe.scene.polygon)
    np.testing.assert_array_equal(safe.scene.goal, unsafe.scene.goal)
    assert safe.scene.frame == unsafe.scene.frame and safe.scene.speed == unsafe.scene.speed
    assert safe.scene.geometry_id == unsafe.scene.geometry_id
    assert not np.array_equal(safe.sdf, unsafe.sdf)
    assert compat["cross_clearance_lower_m"] >= settings.safe_margin
    # A distinct physical perturbation with identical conditioning is not a pair.
    unsafe.sdf = safe.sdf.copy()
    result, rejected = choose_compatible_pair([safe, unsafe], settings)
    assert result is None and rejected["identical_condition"] == 1


def test_seed_ambiguity_preserved():
    cfg, settings, s = LocalDatasetConfig(), SafetySettings(), scene()
    def sampler(scene_id, s, sdf, seed):
        return path_for(s, 1.4 if seed == 0 else 0.)
    runs = [generate_model_reference(s, "calibration-000000-0000", i, cfg, settings, sampler) for i in range(3)]
    assert seed_diagnostics(runs) == {"mixed_seed_dynamic_feasibility": False, "mixed_seed_labels": True, "resolved": 3, "safe": 1,
                                    "unsafe": 2, "minimum_binary_errors": 1,
                                    "safe_false_positives_if_all_unsafe_flagged": 1,
                                    "unsafe_false_negatives_if_no_safe_flagged": 2}


def test_incomplete_yield_is_explicit_and_unselected_cohorts_reproducible(tmp_path):
    cfg = LocalDatasetConfig()
    settings = SafetySettings(reference_pairs=1, paired_test_pairs=1, calibration_scenes=4,
                              generalization_scenes=4, seeds_per_scene=2, pair_attempts_per_target=1,
                              candidate_budget=3, coarse_directions=1, refinement_rounds=0,
                              max_total_candidates=22)
    def failed_sampler(scene_id, s, sdf, seed):
        raise FloatingPointError("simulated numerical failure")
    outputs = [tmp_path / name for name in ("one", "two")]
    for output in outputs:
        report = run_safety_dataset_generation(cfg, settings, {"training-id"}, {"model_revision": "test-double"},
                                               failed_sampler, output)
        assert report["status"] == "insufficient_pair_yield"
        assert report["missing"] == {"reference": 1, "paired_test": 1}
        with pytest.raises(ValueError, match="incomplete"):
            run_dataset_audit(output, {"training-id"})
        assert run_dataset_audit(output, {"training-id"}, allow_incomplete=True) == {
            "reference": 0, "calibration": 4, "paired_test": 0, "generalization_test": 4}
        rows = list(iter_cohort(output, "calibration"))
        assert all(r["primary"]["label"] == "unavailable" for r in rows)
        assert all(len(r["seed_replicates"]) == 1 for r in rows)
        with pytest.raises(ValueError, match="leakage"):
            run_dataset_audit(output, {rows[0]["geometry_id"]}, allow_incomplete=True)
    assert (outputs[0] / "metadata.json").read_bytes() == (outputs[1] / "metadata.json").read_bytes()
    for name in ("reference", "calibration", "paired_test", "generalization_test"):
        assert (outputs[0] / f"{name}.jsonl").read_bytes() == (outputs[1] / f"{name}.jsonl").read_bytes()
    with (outputs[0] / "calibration.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        run_dataset_audit(outputs[0], {"training-id"}, allow_incomplete=True)


def test_accepted_pairs_roundtrip_with_cross_clearance_audit(tmp_path, monkeypatch):
    # Fixed scene fixture at the generator boundary; the real search, physical
    # validation, writer, and reader remain under test.
    def fixed_scene(rng, scenario, settings, side):
        identity = hashlib.sha256(rng.bytes(16)).hexdigest()
        return replace(scene(), geometry_id=identity, scenario=scenario, preferred_side=side)
    monkeypatch.setattr("backend.experiments.local_sdf_safety.format_safety_dataset.run_local_scene_generation", fixed_scene)
    cfg = LocalDatasetConfig()
    settings = SafetySettings(reference_pairs=1, paired_test_pairs=1, calibration_scenes=1,
                              generalization_scenes=1, seeds_per_scene=2, pair_attempts_per_target=1,
                              candidate_budget=9, coarse_directions=3, refinement_rounds=0)
    def sampler(scene_id, s, sdf, seed):
        return path_for(s, 1.4 if s.circles[0, 0] < 4. else 0.)
    output = tmp_path / "complete"
    report = run_safety_dataset_generation(cfg, settings, set(), {"model_revision": "test-double"}, sampler, output)
    assert report["status"] == "complete"
    assert run_dataset_audit(output, set()) == {"reference": 1, "calibration": 1, "paired_test": 1, "generalization_test": 1}
    for split in ("reference", "paired_test"):
        row = next(iter_cohort(output, split))
        assert row["safe"]["generation"]["seed"] == row["unsafe"]["generation"]["seed"]
        assert row["compatibility"]["cross_margin_met"]


def test_total_budget_rejected_before_sampling():
    with pytest.raises(ValueError, match="Candidate budget"):
        SafetySettings(max_total_candidates=100)
