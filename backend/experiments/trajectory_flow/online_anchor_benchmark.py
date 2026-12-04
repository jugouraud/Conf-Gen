"""Benchmark the resident repair engine on development scenes, not final test."""
import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from backend.experiments.trajectory_flow.anchor_data import (
    iter_records,
    physical_fingerprint,
)
from backend.experiments.trajectory_flow.online_anchor_repair import run_online_repair
from backend.experiments.trajectory_flow.online_anchor_startup import (
    run_online_anchor_startup,
)
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
    relocate_path,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import publish_record, read_record


def run_online_anchor_benchmark(args):
    if not 1 <= args.count <= 2000 or not 1 <= args.repeats <= 10:
        raise ValueError('Invalid benchmark workload')
    experiment = read_record(args.comparison / 'experiment.json')
    suite = relocate_path(experiment['config']['suite'])
    for source in (args.comparison, args.checkpoint, suite):
        if args.output.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(args.output.resolve()):
            raise ValueError('Benchmark output must be separate from inputs')
    if args.output.exists():
        raise ValueError('Benchmark output already exists')
    scene_path = suite / 'development' / 'scenes.jsonl'
    scene_hash = read_record(suite / 'summary.json')['artifacts']['development']
    if calculate_file_sha256(scene_path) != scene_hash:
        raise ValueError('Development scenes changed')
    with threadpool_limits(limits=args.threads):
        begin = perf_counter()
        engine = run_online_anchor_startup(args.comparison, args.checkpoint,
            trusted_sha256=args.sha256, configuration=args.configuration, threads=args.threads,
            intervals=args.lambda_intervals, batch_size=args.batch_size, strict=args.strict,
            prepared=not args.no_prepared, mode=args.anchor_field)
        startup_ms = (perf_counter() - begin) * 1000
        workload = []
        seen = set()
        for row in iter_records(scene_path):
            if len(workload) == args.count:
                break
            observation, name = row['observation'], row['guidance']
            physical = physical_fingerprint(observation)
            if (row['physical_fingerprint'] != physical_fingerprint(observation, name)
                    or physical in seen or physical in engine.inputs.reference_physical_ids):
                raise ValueError('Overlapping or changed benchmark scene')
            seen.add(physical)
            seed = int(np.random.SeedSequence(args.seed, spawn_key=(len(workload),)).generate_state(1)[0])
            workload.append((Scene.from_record(observation), name, seed))
        if len(workload) != args.count or calculate_file_sha256(scene_path) != scene_hash:
            raise ValueError('Insufficient or changed development workload')
        passes = []
        for repeat in range(args.repeats):
            rows = [run_online_repair(engine, scene, name, seed=seed, budget_ms=args.budget_ms)
                    for scene, name, seed in workload]
            durations = np.array([row.elapsed_ms for row in rows])
            counts = Counter(row.status for row in rows)
            passes.append({'repeat': repeat, 'status_counts': dict(counts),
                'p50_ms': float(np.percentile(durations, 50)), 'p95_ms': float(np.percentile(durations, 95)),
                'p99_ms': float(np.percentile(durations, 99)), 'max_ms': float(durations.max()),
                'deadline_misses': int((durations >= args.budget_ms).sum()),
                'anchor_cache_hits': sum(row.cache_hit for row in rows),
                'mean_strengths_evaluated': float(np.mean([row.evaluated for row in rows])),
                'mean_scalar_checks': float(np.mean([row.scalar_checks for row in rows])),
                'cases': [{'index': index, 'status': row.status, 'strength': row.strength,
                           'anchor_id': row.anchor_id, 'elapsed_ms': row.elapsed_ms,
                           'evaluated': row.evaluated, 'scalar_checks': row.scalar_checks,
                           'cache_hit': row.cache_hit} for index, row in enumerate(rows)]})
    report = {'schema': 'online-anchor-latency-v1', 'startup_ms': startup_ms, 'passes': passes,
              'settings': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              'scene_sha256': scene_hash, 'comparison_sha256': calculate_file_sha256(args.comparison / 'experiment.json'),
              'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                          'torch': str(torch.__version__), 'numpy': np.__version__},
              'implementation': calculate_source_fingerprints([
                  'backend/experiments/trajectory_flow/online_anchor_repair.py',
                  'backend/experiments/trajectory_flow/online_anchor_startup.py',
                  'backend/experiments/trajectory_flow/online_anchor_benchmark.py',
                  'backend/src/codre/__init__.py',
                  'backend/src/codre/score_resident_anchors.py',
                  'backend/src/codre/select_anchors.py',
                  'backend/src/codre/score_anchor_distances.py',
                  'backend/src/trajectory_flow/prepared_flow.py',
                  'backend/src/trajectory_flow/batched_mixed_steering.py']),
              'scope': 'development scene latency, no safety certificate or closed-loop guarantee'}
    publish_record(args.output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('comparison', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--configuration', choices=('fixed', 'pair_mean', 'leace'), default='pair_mean')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--lambda-intervals', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--budget-ms', type=float, default=200.)
    parser.add_argument('--anchor-field', choices=('literal', 'transported'), default='transported')
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--no-prepared', action='store_true')
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--seed', type=int, default=20270201)
    report = run_online_anchor_benchmark(parser.parse_args())
    print(json.dumps({'startup_ms': report['startup_ms'], 'passes': [
        {key: value for key, value in row.items() if key != 'cases'} for row in report['passes']]}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
