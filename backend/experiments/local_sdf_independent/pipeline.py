"""Independent-anchor wide-detour proof of concept (no pairing or LEACE)."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from backend.experiments.local_sdf_detection.calibrate_detection import (
    run_detection_calibration,
)
from backend.experiments.local_sdf_detection.evaluate_detection import (
    run_detection_evaluation,
)
from backend.experiments.local_sdf_independent.generate_cohort import (
    FAULT_RADIUS_M,
    FAULT_X_FRACTION,
    FAULT_Y_M,
    OBSTACLE_RADIUS_M,
    OBSTACLE_X_FRACTION,
    OBSTACLE_Y_M,
    run_independent_cohort,
)
from backend.experiments.local_sdf_independent.prepare_banks import (
    run_prepare_independent_banks,
)
from backend.experiments.local_sdf_independent.repair_cohort import (
    run_independent_repair,
)
from backend.experiments.local_sdf_independent.score_cohort import (
    run_independent_scoring,
)
from backend.experiments.local_sdf_independent.score_context import CONTEXT_SCALES
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
)
from backend.src.expert.storage import publish_record
from backend.src.trajectory_flow.continuous_local_sdf import ContinuousSDFArchitecture
from backend.src.trajectory_flow.local_sdf_model import (
    SDFTrajectoryFlowModel,
    make_local_context,
)
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_scene_manifest,
)
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint

NAME = 'context_knn'


def run_independent_poc(args: argparse.Namespace) -> dict:
    """Compose the stages once; no evaluation data enters calibration or selection."""
    if (not 3 <= args.anchors <= 1000 or not 1 <= args.k <= args.anchors
            or not 2*args.anchors <= args.reference_budget <= 10000
            or not 1 <= args.calibration <= 2000 or not 1 <= args.test <= 2000
            or not 0 < args.alpha < 1 or not 0 < args.unsafe_alpha < 1
            or not 1 <= args.intervals <= 100 or not 1 <= args.threads <= 32
            or not 0 <= args.seed < 2**32):
        raise ValueError('Invalid POC sizes, K, alpha or budget')
    obstacle_fault = getattr(args, 'obstacle_fault', False)
    regime = getattr(args, 'regime', 'obstacle')
    if regime not in ('obstacle', 'clear') or (regime == 'clear' and obstacle_fault):
        raise ValueError('Clear regime requires no obstacle fault')
    output = args.output.resolve()
    for source in (args.training_dataset, args.checkpoint):
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError('Output must be separate from the frozen input artifacts')
    nominal, config = read_local_metadata(args.training_dataset)
    if config.dataset.experiment_mode != 'wide_detour':
        raise ValueError('Use the wide-detour training preset from patch 1')
    rows = read_scene_manifest(args.training_dataset, config)
    used = {r['geometry_id'] for r in rows}
    nominal_hash = calculate_file_sha256(args.training_dataset / 'metadata.json')
    checkpoint_path = args.checkpoint / 'metadata.json'
    checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
    safety = SafetySettings(safe_margin=.30, unsafe_margin=.10, minimum_safe_detour_m=1.25,
                            solver='heun', steps=32, threads=args.threads)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        model = load_flow_checkpoint(args.checkpoint, expected_sha256=args.sha256, device=args.device)
        if (not isinstance(model, SDFTrajectoryFlowModel)
                or not isinstance(model.architecture, ContinuousSDFArchitecture)
                or model.architecture.grid != config.grid
                or (model.architecture.horizon, model.architecture.dt) != (config.dataset.horizon, config.dataset.dt)
                or checkpoint['dataset_id'] != nominal['manifest_sha256']
                or checkpoint['expert_manifest_sha256'] != nominal_hash
                or set(checkpoint['fit_groups']) != {r['geometry_id'] for r in rows if r['split'] == 'train'}
                or set(checkpoint['validation_groups']) != {r['geometry_id'] for r in rows if r['split'] == 'validation'}):
            raise ValueError('Continuous checkpoint required and must be bound to the supplied nominal dataset')
        model.assert_frozen()
        dimension = 9 * model.codec.dimension
        if dimension > 2048 or max(2*args.anchors, args.calibration, args.test)*dimension > 4_000_000:
            raise ValueError('Fixed probe matrix budget exceeded')

        def sampler(scene_id, scene, sdf, seed):
            c = make_local_context(scene_id, scene.goal, scene.speed, sdf, config.grid,
                                   config.dataset.horizon, config.dataset.dt)
            return run_flow_sampling(model, c, 'nominal', seed=seed, steps=safety.steps,
                                     solver=safety.solver).reference

        output.mkdir(parents=True, exist_ok=False)
        publish_record(output / 'status.json', {'status': 'running'})
        try:
            sources = [f'backend/experiments/local_sdf_independent/{name}.py' for name in (
                'pipeline', 'generate_cohort', 'prepare_banks', 'score_context', 'score_cohort', 'repair_cohort')]
            sources += [f'backend/experiments/local_sdf_safety/{name}.py' for name in (
                'sample_safety_pairs', 'validate_generated_path', 'safety_dataset_config')]
            sources += [f'backend/experiments/local_sdf_detection/{name}.py' for name in (
                'prepare_detection', 'calibrate_detection', 'evaluate_detection')]
            sources += [f'backend/experiments/local_sdf_repair/{name}.py' for name in (
                'repair_field', 'evaluate_repair')]
            sources += [f'backend/src/codre/{name}.py' for name in (
                'evaluate_signatures', 'score_anchor_distances', 'calibrate_thresholds',
                'repair_signatures', 'build_steering_schedules')]
            sources += [f'backend/src/trajectory_flow/{name}.py' for name in (
                'local_dataset_config', 'generate_local_scenes', 'local_sdf_model', 'read_local_dataset', 'sample', 'train')]
            sources += ['backend/src/expert/config.py', 'backend/src/expert/storage.py', 'backend/src/common/storage.py']
            sources.append('backend/src/trajectory_flow/continuous_local_sdf.py')
            publish_record(output / 'experiment.json', {
                'schema': 'local-sdf-independent-poc-v3', 'base_commit': '846f836cfc58f22212a28a726d8300f2337644d7',
                'settings': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                'nominal_config': asdict(config), 'safety': asdict(safety), 'model_revision': model.revision,
                'architecture': asdict(model.architecture), 'weights_sha256': args.sha256,
                'nominal_metadata_sha256': nominal_hash, 'nominal_manifest_sha256': nominal['manifest_sha256'],
                'checkpoint_metadata_sha256': calculate_file_sha256(checkpoint_path),
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__)},
                'source_sha256': calculate_source_fingerprints(sources),
                'obstacle_distribution': {
                    'nonblocking_probability': .5 if regime == 'obstacle' and config.dataset.include_nonblocking else 0.,
                    'nonblocking_law': 'dataset roadside endpoint corridor; see nominal_config',
                    'safe_anchor_quota': 'half nonblocking, remainder detour when mixed',
                    'detour_x_fraction': FAULT_X_FRACTION if obstacle_fault else OBSTACLE_X_FRACTION,
                    'detour_y_m': FAULT_Y_M if obstacle_fault else OBSTACLE_Y_M,
                    'y_reference': 'road_center',
                    'detour_radius_m': FAULT_RADIUS_M if obstacle_fault else OBSTACLE_RADIUS_M,
                },
                'conditioning_fault': {'mode': 'obstacle_omission' if obstacle_fault else 'none',
                                       'probability': .5 if obstacle_fault else 0.,
                                       'physical_scene': 'unchanged; retrieval and validation use real geometry'},
                'context_features': (['goal_x_m', 'speed_mps', 'road_width_m', 'goal_y_m', 'road_center_y_m'] +
                                     ([] if regime == 'clear' else ['obstacle_x_m', 'obstacle_y_m', 'radius_m'])),
                'context_scales': CONTEXT_SCALES[:5 if regime == 'clear' else 8].tolist(),
                'score': 'minimum Frobenius / sqrt(J) within each available class context KNN',
                'split_policy': 'independent RNG streams; all attempted geometry IDs reserved; one draw per geometry',
                'repair_policy': ('nearest safe signature; minimum signature-accepted constant mixed strength on grid; '
                                  'raw physical evaluation only'),
            })
            common = dict(seed=args.seed, used_geometries=used, obstacle_fault=obstacle_fault, regime=regime)
            references = run_independent_cohort(config, safety, sampler, output, 'reference',
                                                count=args.anchors, budget=args.reference_budget, **common)
            print('Independent reference quotas filled', flush=True)
            detector = run_prepare_independent_banks(references, config, model, safety, output,
                                                    seed=args.seed, k=args.k, regime=regime)
            del references
            calibration = run_independent_cohort(config, safety, sampler, output, 'calibration',
                                                 count=args.calibration, budget=args.calibration*2, **common)
            scores = run_independent_scoring(calibration, detector)
            thresholds = run_detection_calibration({NAME: [g.record(detector) for g in scores]}, output,
                                                   alpha=args.alpha, unsafe_alpha=args.unsafe_alpha,
                                                   safe_only=regime == 'clear')
            del calibration, scores
            print('Calibration frozen; generating independent test cohort', flush=True)
            test = run_independent_cohort(config, safety, sampler, output, 'generalization_test',
                                          count=args.test, budget=args.test*2, **common)
            scored = run_independent_scoring(test, detector)
            detection = run_detection_evaluation({NAME: [g.record(detector) for g in scored]}, thresholds,
                                                  output, split='generalization_test')[0]
            repair = run_independent_repair(scored, detector, thresholds[NAME], safety, output,
                                            intervals=args.intervals)
            model.assert_frozen()
            artifacts = {str(p.relative_to(output)): calculate_file_sha256(p) for p in sorted(output.rglob('*'))
                         if p.is_file() and p.name != 'status.json'}
            result = {'detection': detection, 'repair': repair, 'artifacts': artifacts,
                      'scope': f'independent {regime} primary draws; not closed-loop or repaired-output coverage'}
            if obstacle_fault:
                result['scope'] = 'synthetic obstacle-conditioning fault mixture; not natural model failure rates; ' + result['scope']
            publish_record(output / 'comparison.json', result)
        except Exception:
            publish_record(output / 'status.json', {'status': 'failed'})
            raise
        publish_record(output / 'status.json', {'status': 'complete'})
        return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training-dataset', 'checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--sha256', required=True, help='Trusted weights.pt SHA-256')
    parser.add_argument('--regime', choices=('obstacle', 'clear'), default='obstacle',
                        help='Separate physical populations; clear uses a safe-only detector')
    parser.add_argument('--obstacle-fault', action='store_true',
                        help='Controlled POC: central obstacles, 50%% independent SDF omission')
    parser.add_argument('--anchors', type=int, default=100, help='Per-class reference quota')
    parser.add_argument('--reference-budget', type=int, default=2500)
    parser.add_argument('--calibration', type=int, default=300)
    parser.add_argument('--test', type=int, default=300)
    parser.add_argument('--k', type=int, default=5, help='Context neighbours per class')
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--unsafe-alpha', type=float, default=.05)
    parser.add_argument('--intervals', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20261210)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    result = run_independent_poc(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
