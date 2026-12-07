"""Run minimum-intervention CoDRe repair on a completed local-SDF detector."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from backend.experiments.local_sdf_repair.evaluate_repair import run_repair_evaluation
from backend.experiments.local_sdf_repair.load_detector import run_load_detector
from backend.experiments.local_sdf_safety.read_safety_dataset import read_metadata, run_dataset_audit
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.codre.select_anchors import CONFIGURATIONS
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints, write_csv
from backend.src.expert.storage import publish_record
from backend.src.trajectory_flow.local_sdf_model import SDFTrajectoryFlowModel
from backend.src.trajectory_flow.read_local_dataset import read_local_metadata, read_scene_manifest
from backend.src.trajectory_flow.train import load_flow_checkpoint


def run_local_sdf_repair(args: argparse.Namespace) -> list[dict]:
    """Read-only inputs; frozen detector and repair options precede test evaluation."""
    if (not 1 <= args.threads <= 32 or not 1 <= args.lambda_intervals <= 100
            or not 1 <= args.repair_k <= 32 or not np.isfinite(args.beta) or args.beta <= 0):
        raise ValueError('Invalid repair budget or weighting')
    output = args.output.resolve()
    for source in (args.detection, args.dataset, args.training_dataset, args.checkpoint):
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError('Repair output must be separate from all input artifacts')
    metadata, config = read_metadata(args.dataset)
    safety = SafetySettings(**metadata['settings'])
    if args.repair_k > safety.reference_pairs:
        raise ValueError('Repair K exceeds paired bank size')
    if args.mode == 'mixed' and args.repair_k != 1:
        raise ValueError('Mixed mode uses one nearest safe anchor')
    nominal, nominal_config = read_local_metadata(args.training_dataset)
    forbidden = {r['geometry_id'] for r in read_scene_manifest(args.training_dataset, nominal_config)}
    identity = metadata['model']
    if (nominal_config != config or metadata['missing'] or identity['weights_sha256'] != args.sha256
            or identity['nominal_metadata_sha256'] != calculate_file_sha256(args.training_dataset / 'metadata.json')
            or identity['nominal_manifest_sha256'] != nominal['manifest_sha256']
            or identity['checkpoint_metadata_sha256'] != calculate_file_sha256(args.checkpoint / 'metadata.json')):
        raise ValueError('Model/nominal data do not match frozen safety dataset')
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        model = load_flow_checkpoint(args.checkpoint, expected_sha256=args.sha256, device=args.device)
        if (not isinstance(model, SDFTrajectoryFlowModel) or model.revision != identity['model_revision']
                or json.loads(json.dumps(asdict(model.architecture))) != identity['architecture']):
            raise ValueError('Checkpoint architecture or revision mismatch')
        detector = run_load_detector(args.detection, args.dataset, metadata, config, model)
        counts = run_dataset_audit(args.dataset, forbidden)
        expected = dict(reference=safety.reference_pairs, paired_test=safety.paired_test_pairs,
                        calibration=safety.calibration_scenes, generalization_test=safety.generalization_scenes)
        if counts != expected:
            raise ValueError('Safety quota mismatch')
        configurations = CONFIGURATIONS if args.configuration == 'all' else (args.configuration,)
        # Bound actual candidate evaluations and stored sweep receipts.
        total = (2*safety.paired_test_pairs + safety.generalization_scenes) * len(configurations)
        if total * args.lambda_intervals * (4 if args.profile == 'windows' else 1) > 200_000:
            raise ValueError('Repair candidate budget exceeded')
        output.mkdir(parents=True, exist_ok=False)
        publish_record(output / 'status.json', {'status': 'running'})
        try:
            sources = [f'backend/experiments/local_sdf_repair/{name}.py' for name in (
                'pipeline', 'load_detector', 'repair_field', 'evaluate_repair')]
            sources += [f'backend/src/codre/{name}.py' for name in (
                'build_steering_schedules', 'repair_signatures', 'select_anchors', 'score_anchor_distances', 'evaluate_signatures')]
            sources += ['backend/src/trajectory_flow/sample.py',
                        'backend/experiments/local_sdf_detection/prepare_detection.py',
                        'backend/experiments/local_sdf_safety/read_safety_dataset.py',
                        'backend/experiments/local_sdf_safety/validate_generated_path.py']
            publish_record(output / 'experiment.json', {
                'schema': 'local-sdf-repair-v1', 'base_commit': '81a1557b08b0a3c41d86e6ab1fcbacf7b2711874',
                'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'dataset_id': metadata['dataset_id'], 'model': identity, 'detector': detector.receipt,
                'thresholds': detector.thresholds, 'dataset_audit': counts,
                'implementation': calculate_source_fingerprints(sources),
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__)},
                'selection': 'minimum integrated strength; original selected subsets and deployed detector must accept',
                'scope': 'open-loop diagnostic; no repaired-output conformal coverage or release policy',
            })
            results = []
            for name in configurations:
                for split in ('paired_test', 'generalization_test'):
                    results.append(run_repair_evaluation(
                        detector, args.dataset, output, split, name, safety, mode=args.mode,
                        repair_k=args.repair_k, beta=args.beta, intervals=args.lambda_intervals, profile=args.profile))
            model.assert_frozen()
            write_csv(output / 'comparison.csv', results)
            publish_record(output / 'comparison.json', {'results': results, 'detector': detector.receipt,
                           'effective_policy': 'failed/unchanged cases retain original only for accounting, not release'})
        except Exception:
            publish_record(output / 'status.json', {'status': 'failed'})
            raise
        publish_record(output / 'status.json', {'status': 'complete', 'configurations': list(configurations)})
        return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training-dataset', 'dataset', 'detection', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--sha256', required=True, help='Trusted weights.pt SHA-256')
    parser.add_argument('--configuration', choices=(*CONFIGURATIONS, 'all'), default='all')
    parser.add_argument('--mode', choices=('mixed', 'directional_leace'), default='mixed')
    parser.add_argument('--lambda-intervals', type=int, default=10)
    parser.add_argument('--profile', choices=('constant', 'windows'), default='constant')
    parser.add_argument('--repair-k', type=int, default=1)
    parser.add_argument('--beta', type=float, default=1.)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    print(json.dumps(run_local_sdf_repair(parser.parse_args(argv)), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
