"""Independent-anchor wide-detour proof of concept (no pairing or LEACE)."""

import argparse
import json
import platform
from dataclasses import asdict, replace
from itertools import product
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
from backend.experiments.local_sdf_independent.counterfactual_reference import (
    FIT_ITERATIONS, FIT_LR, FIT_MIN_CLEARANCE_M, FIT_OFFSET_LIMIT, FIT_REGULARIZATION, FIT_XY_RMS_M,
    STRESS_CURVATURE, STRESS_RADIUS_M, STRESS_TYPES, STRESS_X_FRACTION, STRESS_Y_M,
    STRONG_EFFORT_WEIGHT_S2, STRONG_PAIR_LATERAL_M, STRONG_PAIR_RMS_M,
    contrast_safety, counterfactual_quotas, run_counterfactual_reference,
)
from backend.experiments.local_sdf_independent.generate_cohort import (
    FAULT_RADIUS_M,
    FAULT_X_FRACTION,
    FAULT_Y_M,
    OBSTACLE_RADIUS_M,
    OBSTACLE_X_FRACTION,
    OBSTACLE_Y_M,
    run_independent_cohort,
    safe_scenario_quotas,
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
from backend.experiments.local_sdf_independent.score_context import (
    CONTEXT_MODES,
    CONTEXT_SCALES,
    CURVED_CONTEXT_SCALES,
    VARIABLE_CONTEXT_SCALES,
)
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


def configuration_grid(args: argparse.Namespace) -> tuple:
    """Resolve legacy scalar flags or explicit Cartesian development axes."""
    axes = [(getattr(args, name+'_grid', None), getattr(args, name))
            for name in ('anchors', 'alpha', 'unsafe_alpha')]
    context_grid = getattr(args, 'context_grid', None)
    modes = tuple(context_grid) if context_grid is not None else (getattr(args, 'context', 'handcrafted'),)
    grid_mode = context_grid is not None or any(values is not None for values, _ in axes)
    if not modes or len(set(modes)) != len(modes) or any(mode not in CONTEXT_MODES for mode in modes):
        raise ValueError('Invalid context grid')
    anchors, alphas, unsafe_alphas = [tuple(values) if values is not None else (scalar,)
                                      for values, scalar in axes]
    regime = getattr(args, 'regime', 'mixed')
    ks = getattr(args, 'k_safe', None)
    ku = getattr(args, 'k_unsafe', None)
    ks = args.k if ks is None else ks
    if regime == 'clear':
        if ku is not None or axes[2][0] is not None:
            raise ValueError('Clear regime has no unsafe K or unsafe alpha grid')
    else:
        ku = args.k if ku is None else ku
    if (any(not axis or len(set(axis)) != len(axis) for axis in (anchors, alphas, unsafe_alphas))
            or len(anchors)*len(alphas)*len(unsafe_alphas) > 64
            or any(not 3 <= n <= 1000 or not 1 <= ks <= n or (ku is not None and not 1 <= ku <= n)
                   or not 2*n <= args.reference_budget <= 10000 for n in anchors)
            or any(not 0 < a < 1 for a in (*alphas, *unsafe_alphas))):
        raise ValueError('Invalid POC grid sizes, K, alpha or budget (maximum 64 configurations per context mode)')
    return grid_mode, ks, ku, list(product(anchors, alphas, unsafe_alphas, modes))


def run_independent_poc(args: argparse.Namespace) -> dict:
    """Freeze all calibrations before the common held-out draws; no test-driven selection."""
    grid_mode, ks, ku, configurations = configuration_grid(args)
    max_anchors = max(n for n, _, _, _ in configurations)
    modes = tuple(dict.fromkeys(mode for _, _, _, mode in configurations))
    if (not 1 <= args.calibration <= 2000 or not 1 <= args.test <= 2000
            or not 1 <= args.intervals <= 100 or not 1 <= args.threads <= 32
            or not 0 <= args.seed < 2**32):
        raise ValueError('Invalid POC sizes or budget')
    obstacle_fault = getattr(args, 'obstacle_fault', False)
    regime = getattr(args, 'regime', 'mixed')
    if regime not in ('obstacle', 'clear', 'mixed') or (regime == 'clear' and obstacle_fault):
        raise ValueError('Clear regime requires no obstacle fault')
    pairs = getattr(args, 'counterfactual_pairs', 0)
    strong_contrast = getattr(args, 'strong_pair_contrast', False)
    if strong_contrast and not pairs:
        raise ValueError('Strong pair contrast requires --counterfactual-pairs')
    if type(pairs) is not int or pairs not in (0, max_anchors) or (pairs and (regime == 'clear'
            or getattr(args, 'anchors_grid', None) is not None)):
        raise ValueError('Counterfactual pairs must equal --anchors in a fixed two-class bank')
    output = args.output.resolve()
    for source in (args.training_dataset, args.checkpoint):
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError('Output must be separate from the frozen input artifacts')
    nominal, config = read_local_metadata(args.training_dataset)
    pair_quotas = counterfactual_quotas(pairs, config.dataset.include_nonblocking, regime) if pairs else {}
    if pairs and not config.dataset.include_nonblocking:
        raise ValueError('Bidirectional pairs require a dataset with nonblocking scenes enabled')
    curved = config.dataset.curvature != (0., 0.)
    variable = config.dataset.include_s_bends
    scales = (VARIABLE_CONTEXT_SCALES if variable else
              CURVED_CONTEXT_SCALES if curved else CONTEXT_SCALES)
    context_names = ['goal_x_m', 'speed_mps', 'road_width_m', 'goal_y_m', 'road_center_y_m']
    if curved:
        context_names.append('road_bend_inv_m')
    if variable:
        context_names.append('road_sweep_inv_m')
    if regime != 'clear':
        context_names.extend(['obstacle_x_m', 'obstacle_y_m', 'radius_m'])
    if regime == 'mixed':
        context_names.append('obstacle_present')
        scales = np.r_[scales, 1.]
    feature_schemas = {
        'handcrafted': {'names': context_names, 'scales': scales[:len(context_names)].tolist(),
                        'representation': 'physical_units'},
        'sdf': {'representation': 'frozen_full_scene_embedding',
                'distance': 'euclidean', 'input': 'goal_state_and_physical_sdf',
                'raster_shape': [config.grid.rows, config.grid.cols]},
    }
    feature_files = {mode: ('reference_bank.npz' if mode == modes[0] else f'context_features_{mode}.npz')
                     for mode in modes}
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
        if dimension > 2048 or max(2*max_anchors, args.calibration, args.test)*dimension > 4_000_000:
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
                'local_dataset_config', 'generate_local_scenes', 'local_sdf_model', 'read_local_dataset',
                'sample_local_references', 'sample', 'train')]
            sources += ['backend/src/expert/config.py', 'backend/src/expert/storage.py', 'backend/src/common/storage.py']
            sources.extend(['backend/src/trajectory_flow/continuous_local_sdf.py',
                            'backend/src/trajectory_flow/model.py',
                            'backend/experiments/local_sdf_independent/counterfactual_reference.py'])
            if pairs and (2*pairs+pair_quotas['clear'])*dimension > 4_000_000:
                raise ValueError('Counterfactual bank exceeds fixed probe matrix budget')
            feature_schemas['sdf']['dimensions'] = model.architecture.context_width
            pair_safety = contrast_safety(safety, strong_contrast)
            publish_record(output / 'experiment.json', {
                'schema': 'local-sdf-independent-poc-v12', 'base_commit': '590da51623a30808747a8b577d3ca672dd03a005',
                'settings': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                'grid_mode': grid_mode, 'k_safe': ks, 'k_unsafe': ku,
                'configurations': configurations, 'max_reference_quota': max_anchors,
                'nominal_config': asdict(config), 'safety': asdict(safety), 'model_revision': model.revision,
                'architecture': asdict(model.architecture), 'weights_sha256': args.sha256,
                'nominal_metadata_sha256': nominal_hash, 'nominal_manifest_sha256': nominal['manifest_sha256'],
                'checkpoint_metadata_sha256': calculate_file_sha256(checkpoint_path),
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__)},
                'source_sha256': calculate_source_fingerprints(sources),
                'obstacle_distribution': {
                    'clear_fraction': .25 if regime == 'mixed' else float(regime == 'clear'),
                    'nonblocking_probability_given_obstacle': .5 if regime != 'clear' and config.dataset.include_nonblocking else 0.,
                    'nonblocking_law': 'dataset roadside endpoint corridor; see nominal_config',
                    'safe_anchor_quota': pair_quotas if pairs else safe_scenario_quotas(max_anchors, config.dataset.include_nonblocking, regime),
                    'detour_x_fraction': FAULT_X_FRACTION if obstacle_fault else OBSTACLE_X_FRACTION,
                    'detour_y_m': FAULT_Y_M if obstacle_fault else OBSTACLE_Y_M,
                    'y_reference': 'road_center',
                    'detour_radius_m': FAULT_RADIUS_M if obstacle_fault else OBSTACLE_RADIUS_M,
                },
                'conditioning_fault': {'mode': 'obstacle_omission' if obstacle_fault else 'none',
                                       'probability_given_obstacle': .5 if obstacle_fault else 0.,
                                       'physical_scene': 'unchanged; retrieval and validation use real geometry'},
                'context_modes': modes, 'reference_bank_context_mode': modes[0],
                'context_schemas': {mode: feature_schemas[mode] for mode in modes},
                'context_feature_files': feature_files,
                'retrieval_environment': 'physical_scene_including_omitted_obstacles',
                'configuration_columns': ['anchors', 'alpha', 'unsafe_alpha', 'context_mode'],
                'score': 'minimum Frobenius / sqrt(J) within each available class context KNN',
                'split_policy': ('independent RNG streams; all attempted geometry IDs reserved; one primary per geometry; '
                                 'mixed calibration/test each preassign floor(N/4) clear primaries; pooled coverage empirical'),
                'counterfactual_reference': {'pairs': pairs, 'stress_types': STRESS_TYPES,
                    'fit_iterations': FIT_ITERATIONS, 'learning_rate': FIT_LR,
                    'regularization': FIT_REGULARIZATION, 'offset_limit_per_coordinate': FIT_OFFSET_LIMIT,
                    'maximum_replay_xy_rms_m': FIT_XY_RMS_M,
                    'minimum_replay_clearance_m': max(pair_safety.safe_margin, FIT_MIN_CLEARANCE_M),
                    'strong_pair_contrast': strong_contrast,
                    'contrast_policy': {'minimum_pair_xy_rms_m': STRONG_PAIR_RMS_M,
                        'minimum_pair_max_lateral_m': STRONG_PAIR_LATERAL_M,
                        'acceleration_rms_weight_s2': STRONG_EFFORT_WEIGHT_S2,
                        'ranking': 'maximize projected pair RMS minus weighted acceleration RMS',
                        'gate': 'both procedural target and reconstructed pair; clear controls excluded'}
                        if strong_contrast else None,
                    'dynamic_feasibility_required': True, 'minimum_safe_detour_m': None,
                    'stress_geometry': {'curvature_inv_m': STRESS_CURVATURE, 's_bends': False,
                        'max_turn_angle_deg': 0., 'x_fraction': STRESS_X_FRACTION,
                        'road_relative_y_m': STRESS_Y_M, 'radius_m': STRESS_RADIUS_M},
                    'objective': 'forward target + reverse original seed normalized latent MSE + offset MSE',
                    'retrieval': 'physical full SDF, never fitted embedding',
                    'pair_quotas_including_clear_controls': pair_quotas,
                    'directions': {'detour': 'unsafe_to_safe', 'nonblocking': 'safe_to_unsafe'},
                    'minimum_unsafe_overlap_m': pair_safety.unsafe_margin,
                    'unsafe_bank': 'natural detour collisions + fitted nonblocking collisions if pairs > 0',
                    'scope': 'reference-only; no optimizer or fitted conditioning in calibration/test'},
                'repair_policy': ('nearest safe signature; minimum signature-accepted constant mixed strength on grid; '
                                  'raw physical evaluation only'),
            })
            common = dict(seed=args.seed, used_geometries=used, obstacle_fault=obstacle_fault, regime=regime)

            def build_counterfactual(g, *, bend, cubic):
                return run_counterfactual_reference(g, model, config, safety, bend=bend, cubic=cubic,
                                                    strong_contrast=strong_contrast)

            references = run_independent_cohort(config, safety, sampler, output, 'reference',
                                                count=max_anchors, budget=args.reference_budget,
                                                counterfactual_pairs=pairs, strong_contrast=strong_contrast,
                                                counterfactual_builder=build_counterfactual if pairs else None, **common)
            print('Independent reference quotas filled', flush=True)
            detector = run_prepare_independent_banks(references, config, model, safety, output,
                                                    seed=args.seed, k=ks, k_unsafe=ku, regime=regime,
                                                    context_mode=modes[0])
            detectors = {mode: detector.with_context_mode(mode, references, output) for mode in modes}
            groups = list(dict.fromkeys((n, mode) for n, _, _, mode in configurations))

            def bank_for(n, mode):
                base = detectors[mode]
                return base if n == max_anchors else base.subset(n, references)

            def path_for(n, a, u, mode):
                suffix = f'_ctx-{mode}' if len(modes) > 1 or mode != 'handcrafted' else ''
                return output / f'a{n}_s{a}_u{u}{suffix}' if grid_mode else output

            def scores_for(rows, local):
                # Reuse the same fixed-probe evaluations; only retrieval changes.
                return rows if local is detector else [replace(g, scores=local.score(g.generation, g.signature))
                                                         if g.signature is not None else g for g in rows]

            calibration = run_independent_cohort(config, safety, sampler, output, 'calibration',
                                                 count=args.calibration, budget=args.calibration*2, **common)
            scores = run_independent_scoring(calibration, detector)
            thresholds = {}
            for n, mode in groups:
                local = bank_for(n, mode)
                records = {NAME: [g.record(local) for g in scores_for(scores, local)]}
                for key in (key for key in configurations if (key[0], key[3]) == (n, mode)):
                    _, a, u, _ = key
                    target = path_for(*key)
                    if grid_mode:
                        target.mkdir()
                        publish_record(target / 'bank_selection.json', {
                            'safe_ids': local.safe.ids, 'unsafe_ids': () if local.unsafe is None else local.unsafe.ids,
                            'reference_bank': '../reference_bank.npz', 'k_safe': ks, 'k_unsafe': ku,
                            'context_mode': mode, 'context_feature_bank': '../'+feature_files[mode],
                            'anchors': n, 'alpha': a, 'unsafe_alpha': u})
                    thresholds[key] = run_detection_calibration(records, target, alpha=a, unsafe_alpha=u,
                                                                 safe_only=regime == 'clear')
            del calibration, scores, records
            print('All calibrations frozen; generating independent test cohort', flush=True)
            test = run_independent_cohort(config, safety, sampler, output, 'generalization_test',
                                          count=args.test, budget=args.test*2, **common)
            scored = run_independent_scoring(test, detector)
            runs = []
            for n, mode in groups:
                local = bank_for(n, mode)
                local_scored = scores_for(scored, local)
                records = {NAME: [g.record(local) for g in local_scored]}
                for key in (key for key in configurations if (key[0], key[3]) == (n, mode)):
                    _, a, u, _ = key
                    target = path_for(*key)
                    detection = run_detection_evaluation(records, thresholds[key], target,
                                                          split='generalization_test')[0]
                    repair = run_independent_repair(local_scored, local, thresholds[key][NAME], safety, target,
                                                    intervals=args.intervals)
                    runs.append({'anchors': n, 'alpha': a, 'unsafe_alpha': u, 'context_mode': mode,
                                 'k_safe': ks, 'k_unsafe': ku,
                                 'directory': str(target.relative_to(output)), 'detection': detection, 'repair': repair})
            model.assert_frozen()
            artifacts = {str(p.relative_to(output)): calculate_file_sha256(p) for p in sorted(output.rglob('*'))
                         if p.is_file() and p.name != 'status.json'}
            result = ({'runs': runs, 'development_grid': True} if grid_mode else
                      {'context_mode': modes[0], 'detection': runs[0]['detection'], 'repair': runs[0]['repair']})
            result.update(artifacts=artifacts,
                          scope=f'independent {regime} primary draws; not closed-loop or repaired-output coverage')
            if regime == 'mixed':
                result['scope'] += '; fixed clear quotas: pooled class coverage is empirical'
            if grid_mode:
                result['scope'] += '; common development cohort, select externally and validate on a fresh seed'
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
    parser.add_argument('--regime', choices=('mixed', 'obstacle', 'clear'), default='mixed',
                        help='Mixed: 25%% clear primaries and anchors; clear-only uses a safe-only detector')
    parser.add_argument('--obstacle-fault', action='store_true',
                        help='Controlled POC: central obstacles, 50%% independent SDF omission')
    parser.add_argument('--counterfactual-pairs', type=int, default=0,
                        help='Pair every obstacle anchor; must equal --anchors (mixed adds clear controls)')
    parser.add_argument('--strong-pair-contrast', action='store_true',
                        help='Require stronger physical separation in both directions; reference-only')
    for name, kind, default in (('anchors', int, 100), ('alpha', float, .05), ('unsafe-alpha', float, .05)):
        axis = parser.add_mutually_exclusive_group()
        axis.add_argument('--'+name, type=kind, default=default)
        axis.add_argument('--'+name+'-grid', type=kind, nargs='+',
                          help='Replace scalar with a Cartesian development grid axis')
    context_axis = parser.add_mutually_exclusive_group()
    context_axis.add_argument('--context', choices=CONTEXT_MODES, default='handcrafted')
    context_axis.add_argument('--context-grid', choices=CONTEXT_MODES, nargs='+',
                              help='Compare retrieval representations on the common development cohort')
    parser.add_argument('--reference-budget', type=int, default=2500)
    parser.add_argument('--calibration', type=int, default=300)
    parser.add_argument('--test', type=int, default=300)
    parser.add_argument('--k', type=int, default=5, help='Default context neighbours for either class')
    parser.add_argument('--k-safe', type=int, help='Override safe context neighbours')
    parser.add_argument('--k-unsafe', type=int, help='Override unsafe context neighbours (obstacle only)')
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
