"""H1: load a completed comparison into a resident online repair session."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from backend.experiments.trajectory_flow.anchor_data import iter_records
from backend.experiments.trajectory_flow.anchor_inputs import run_anchor_inputs
from backend.experiments.trajectory_flow.mixed_anchor_selection import (
    load_safe_providers,
)
from backend.experiments.trajectory_flow.online_anchor_repair import OnlineRepairEngine
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
    relocate_path,
)
from backend.src.expert.storage import read_record


def _saved_states(cache, nominal, reference, bank):
    """Read verified sidecar endpoints at startup, not during live repair."""
    summary_path = cache / 'summary.json'
    if calculate_file_sha256(summary_path) != reference['replay_summary_sha256']:
        raise ValueError('Replay cache receipt changed')
    summary = read_record(summary_path)
    endpoints = {}
    index = 0
    for number, checksum in enumerate(summary['batch_sha256']):
        path = cache / f'batch-{number:05d}.json'
        if calculate_file_sha256(path) != checksum:
            raise ValueError('Replay batch changed')
        batch = read_record(path)
        for ids, states in zip(batch['member_ids'], batch['latent_states'], strict=True):
            if index >= bank.paired_count or ids != [bank.safe_ids[index], bank.unsafe_ids[index]]:
                raise ValueError('Replay anchor ID order changed')
            value = np.asarray(states[0], dtype=np.float32)
            if value.shape != bank.shape or not np.isfinite(value).all():
                raise ValueError('Invalid replay anchor state')
            endpoints[ids[0]] = (value[0].copy(), value[-1].copy())
            index += 1
        if calculate_file_sha256(path) != checksum:
            raise ValueError('Replay batch changed during read')
    if index != bank.paired_count:
        raise ValueError('Incomplete replay endpoints')
    if nominal is not None:
        summary_path = nominal / 'summary.json'
        if calculate_file_sha256(summary_path) != reference['nominal_safe_summary_sha256']:
            raise ValueError('Nominal receipt changed')
        for number in range(read_record(summary_path)['batch_count']):
            batch = nominal / 'batches' / f'batch-{number:05d}'
            path = batch / 'samples.jsonl'
            receipt = read_record(batch / 'summary.json')
            if (receipt['plan_sha256'] != reference['nominal_safe_plan_sha256']
                    or calculate_file_sha256(path) != receipt['samples_sha256']):
                raise ValueError('Nominal batch changed')
            for row in iter_records(path):
                key = row['sample_id']
                if index >= len(bank.safe_ids) or key != bank.safe_ids[index]:
                    raise ValueError('Nominal anchor ID order changed')
                value = np.asarray(row['signature_latent_states'], dtype=np.float32)
                if value.shape != bank.shape or not np.isfinite(value).all():
                    raise ValueError('Invalid nominal anchor state')
                endpoints[key] = (value[0].copy(), value[-1].copy())
                index += 1
            if calculate_file_sha256(path) != receipt['samples_sha256']:
                raise ValueError('Nominal batch changed during read')
    if tuple(endpoints) != bank.safe_ids:
        raise ValueError('Incomplete safe anchor endpoints')
    return endpoints


def run_online_anchor_startup(comparison: Path, checkpoint: Path, *, trusted_sha256: str,
                              configuration: str, threads: int = 4, **engine_options):
    """Cold startup only. No fitting on live scenes and no final-test reads.

    Caller owns the process-wide torch and BLAS thread budgets; use
    threadpoolctl.threadpool_limits around the resident session, not per scene.
    """
    if configuration not in {'fixed', 'pair_mean', 'leace'} or not 1 <= threads <= 32:
        raise ValueError('Invalid startup configuration')
    if read_record(comparison / 'status.json')['status'] != 'complete':
        raise ValueError('Incomplete comparison')
    experiment = read_record(comparison / 'experiment.json')
    settings = experiment['config']
    reference = read_record(comparison / 'reference.json')
    if (experiment['schema'] != 'trajectory-anchor-comparison-v1'
            or reference['feature'] != 'trajectory_signature' or settings['device'] != 'cpu'
            or settings['threads'] != threads or settings['sha256'] != trusted_sha256
            or relocate_path(settings['checkpoint']) != checkpoint.resolve()
            or calculate_source_fingerprints(list(experiment['implementation'])) != experiment['implementation']):
        raise ValueError('Frozen comparison provenance differs')
    def path(key):
        return None if settings.get(key) is None else relocate_path(settings[key])
    thresholds = read_record(comparison / configuration / 'calibration.json')
    if thresholds != read_record(comparison / 'calibration.json')[configuration]:
        raise ValueError('Frozen thresholds differ')
    torch.set_num_threads(threads)
    with TemporaryDirectory(prefix='confgen-online-startup-') as scratch:
        inputs = run_anchor_inputs(path('pairs'), path('suite'), checkpoint, path('config'),
            path('pair_config'), Path(scratch), trusted_sha256=trusted_sha256,
            feature=settings['feature'], k=settings['k'], method=settings['method'],
            rcond=settings['rcond'], device='cpu', replay_cache=path('replay_cache'),
            signature_count=settings['signature_count'], nominal_safe=path('nominal_safe'))
        if read_record(Path(scratch) / 'reference.json') != reference:
            raise ValueError('Reconstructed frozen bank differs')
    providers = load_safe_providers(path('pairs'), path('nominal_safe'), reference, inputs.bank)
    states = _saved_states(path('replay_cache'), path('nominal_safe'), reference, inputs.bank)
    return OnlineRepairEngine(inputs, providers, thresholds, configuration, anchor_states=states, **engine_options)
