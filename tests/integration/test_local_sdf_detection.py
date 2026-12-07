"""Real SDF encoder, physical labels, reader and CoDRe stages; no training required."""

import json
from dataclasses import replace

import numpy as np
import torch

from backend.experiments.local_sdf_detection.calibrate_detection import run_detection_calibration
from backend.experiments.local_sdf_detection.evaluate_detection import run_detection_evaluation
from backend.experiments.local_sdf_detection.prepare_detection import run_prepare_detection
from backend.experiments.local_sdf_detection.score_cohort import run_cohort_scoring
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene, rasterize_sdf
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import NOMINAL_GUIDANCE, SDFArchitecture, SDFTrajectoryFlowModel
from backend.src.trajectory_flow.sample_local_references import build_reference_spline


def test_real_sdf_signatures_calibrate_and_score_both_cohorts(tmp_path):
    config = LocalDatasetConfig()
    safety = SafetySettings(steps=6)
    # Explicit analytic trajectory fixtures, not claimed samples from these random weights.
    # Exercise actual context encoding, raster validation, field evaluation and bank math.
    scene = LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -2.], [10., -2.], [10., 2.], [-2., 2.]]),
                       np.array([[4., .3, .35]]), np.array([8., 0.]), 1., "detour", "reference", 1)

    def entry(base, suffix, obstacle_y, amplitude):
        local = replace(scene, geometry_id=base, circles=np.array([[4., obstacle_y, .35]]))
        context = dict(scene_id=base + suffix, geometry_id=base, scenario="detour", origin=[0., 0.], heading=0.,
                       polygon=local.polygon.tolist(), circles=local.circles.tolist(), goal=local.goal.tolist(),
                       speed=local.speed, sdf=rasterize_sdf(local, config.grid).tolist())
        p = build_reference_spline(local, config.dataset.horizon * config.dataset.dt, amplitude, 0., 0.)
        u = np.linspace(0, 1, config.dataset.horizon + 1)
        path = np.column_stack([poly(u) for poly in p])
        _, report = run_generated_path_validation(path, local, config, safety)
        assert report["dynamic_feasible"]
        return dict(context=context, generation=dict(scene_id=context["scene_id"], seed=11, **report))

    def pair(split, index):
        base = f"{split}-{index}"
        safe = entry(base, "-s", .3, -1.)
        unsafe = entry(base, "-u", 0., 0.)
        assert safe["generation"]["label"] == "safe" and unsafe["generation"]["label"] == "unsafe"
        return dict(split=split, base_id=base, pair_id=base, geometry_id=base, scenario="detour", safe=safe, unsafe=unsafe)

    def primary(split, index, obstacle_y, amplitude):
        base = f"{split}-{index}"
        value = entry(base, "-p", obstacle_y, amplitude)
        return dict(split=split, base_id=base, geometry_id=base, scenario="detour", context=value["context"],
                    primary=value["generation"], seed_replicates=[])

    cohorts = {"reference": [pair("reference", 0)], "paired_test": [pair("paired_test", 0)],
               "calibration": [primary("calibration", 0, 1.2, 0.), primary("calibration", 1, .1, 0.)],
               "generalization_test": [primary("generalization_test", 0, 1.1, 0.), primary("generalization_test", 1, -.1, 0.)]}
    for split, rows in cohorts.items():
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    architecture = SDFArchitecture(horizon=config.dataset.horizon, dt=config.dataset.dt, knots=config.dataset.horizon - 1,
                                   grid=config.grid, width=32, depth=1, context_width=16)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = SDFTrajectoryFlowModel(architecture, NOMINAL_GUIDANCE)
    model.freeze("test-only")
    output = tmp_path / "results"
    output.mkdir()
    metadata = {"statistics": {"reference": {"completed": 1}}, "settings": {"steps": 6, "solver": "heun"}}
    inputs = run_prepare_detection(tmp_path, metadata, config, model, output, seed=3, probe_paths=1,
                                   probes_per_path=3, k=1, method="euclidean", rcond=1e-10)
    with np.load(output / "reference_bank.npz", allow_pickle=False) as bank:
        assert bank["safe_signatures"].shape == (1, 3, model.codec.dimension)
        np.testing.assert_array_equal(bank["states"], inputs.states)
    calibration = run_cohort_scoring(tmp_path, "calibration", 2, inputs)
    thresholds = run_detection_calibration(calibration, output, alpha=.5, unsafe_alpha=.5)
    for split, count in (("paired_test", 1), ("generalization_test", 2)):
        reports = run_detection_evaluation(run_cohort_scoring(tmp_path, split, count, inputs), thresholds, output, split=split)
        assert {r["configuration"] for r in reports} == {"fixed", "pair_mean", "leace"}
        assert all(r["safe_test_n"] == r["unsafe_test_n"] == 1 and r["auroc"] is not None for r in reports)
    model.assert_frozen()
