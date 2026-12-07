"""H1: restore the completed detector without fitting probes, LEACE or cutoffs."""

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from backend.experiments.local_sdf_detection.prepare_detection import DetectionInputs
from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort, restore_condition
from backend.src.codre.select_anchors import CONFIGURATIONS, AnchorBank, Leace
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints


@dataclass(frozen=True)
class FrozenDetector:
    inputs: DetectionInputs
    thresholds: dict
    safe_contexts: tuple
    unsafe_contexts: tuple
    receipt: dict


def read_record(path: Path, limit: int = 1024 * 1024) -> dict:
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'Record too large: {path.name}')
    record = json.loads(data)
    if not isinstance(record, dict):
        raise ValueError(f'Expected object: {path.name}')
    return record


def run_load_detector(directory: Path, dataset: Path, metadata: dict, config, model) -> FrozenDetector:
    """Verify detector identity and restore original reference conditions in bank order."""
    status = read_record(directory / 'status.json')
    experiment = read_record(directory / 'experiment.json')
    comparison = read_record(directory / 'comparison.json')
    if (status.get('status') != 'complete' or experiment.get('schema') != 'local-sdf-detection-v1'
            or experiment['dataset_id'] != metadata['dataset_id']
            or experiment['safety_metadata_sha256'] != calculate_file_sha256(dataset / 'metadata.json')
            or experiment['model'] != metadata['model'] or model.revision != metadata['model']['model_revision']):
        raise ValueError('Detector is incomplete or belongs to a different model/data revision')
    fingerprints = experiment['implementation']
    expected_sources = {f'backend/experiments/local_sdf_detection/{name}.py' for name in (
        'pipeline', 'prepare_detection', 'score_cohort', 'calibrate_detection', 'evaluate_detection')}
    expected_sources |= {f'backend/src/codre/{name}.py' for name in (
        'evaluate_signatures', 'select_anchors', 'score_anchor_distances', 'calibrate_thresholds')}
    expected_sources |= {'backend/experiments/local_sdf_safety/read_safety_dataset.py',
                         'backend/experiments/local_sdf_safety/validate_generated_path.py',
                         'backend/src/trajectory_flow/read_local_dataset.py'}
    if set(fingerprints) != expected_sources or calculate_source_fingerprints(sorted(expected_sources)) != fingerprints:
        raise ValueError('Detector implementation changed; rerun detection')
    bank_path, calibration_path = directory / 'reference_bank.npz', directory / 'calibration.json'
    for path, key in ((bank_path, 'reference_bank_sha256'), (calibration_path, 'calibration_sha256')):
        if calculate_file_sha256(path) != comparison[key]:
            raise ValueError(f'Frozen detector checksum mismatch: {path.name}')
    thresholds = read_record(calibration_path)
    if set(thresholds) != set(CONFIGURATIONS) or any(
        not np.isfinite(r[key]) or r[key] <= 0 for r in thresholds.values() for key in ('r_safe', 'r_unsafe')
    ):
        raise ValueError('Invalid frozen thresholds')
    names = {'states', 'times', 'probe_seeds', 'probe_scene_ids', 'pair_ids', 'safe_ids', 'unsafe_ids',
             'safe_signatures', 'unsafe_signatures', 'leace_mean', 'leace_delta', 'leace_dual', 'leace_rank'}
    with ZipFile(bank_path) as archive:
        entries = archive.infolist()
        if ({e.filename for e in entries} != {n + '.npy' for n in names} or len(entries) != len(names)
                or any(e.compress_type != ZIP_STORED or e.file_size > 40_000_000 for e in entries)
                or sum(e.file_size for e in entries) > 90_000_000):
            raise ValueError('Invalid or oversized detector archive')
    with np.load(bank_path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in names}
    states, times = arrays['states'], arrays['times']
    settings = experiment['settings']
    j = settings['probe_paths'] * settings['probes_per_path']
    d = model.codec.dimension
    n = metadata['statistics']['reference']['completed']
    k, method, rcond = settings['k'], settings['method'], settings['rcond']
    if (not 1 <= k <= n or method not in {'euclidean', 'anchor_static'} or not 0 < rcond < 1
            or not 1 <= j * d <= 2048 or n * j * d > 4_000_000
            or states.shape != (j, d) or times.shape != (j,)
            or not np.isfinite(states).all() or not np.isfinite(times).all()
            or np.any((times < 0) | (times >= 1))):
        raise ValueError('Invalid frozen probe dimensions or detector settings')
    safe, unsafe = (np.asarray(arrays[label + '_signatures'], dtype=np.float64) for label in ('safe', 'unsafe'))
    if any(a.shape != (n, j, d) or not np.isfinite(a).all() or np.any(a[..., :4] != 0) for a in (safe, unsafe)):
        raise ValueError('Invalid frozen signature matrices')
    safe, unsafe = safe.reshape(n, -1), unsafe.reshape(n, -1)
    mean, delta, dual = (np.asarray(arrays['leace_' + name], dtype=np.float64) for name in ('mean', 'delta', 'dual'))
    rank = int(arrays['leace_rank'].item())
    if (any(a.shape != (j*d,) or not np.isfinite(a).all() for a in (mean, delta, dual))
            or not 0 <= rank <= j*d
            or not np.allclose(mean, (safe.mean(0) + unsafe.mean(0))/2, atol=1e-12, rtol=1e-10)
            or not np.allclose(delta, (unsafe-safe).mean(0), atol=1e-12, rtol=1e-10)
            or (np.any(delta) and not np.isclose(delta @ dual, 1., atol=1e-9))
            or (not np.any(delta) and np.any(dual))):
        raise ValueError('Invalid persisted LEACE parameters')
    eraser = Leace(mean, delta, dual, rank, rcond)
    ids = [tuple(arrays[name].tolist()) for name in ('safe_ids', 'unsafe_ids', 'pair_ids')]
    if any(len(x) != n or len(set(x)) != n or any(not isinstance(i, str) for i in x) for x in ids):
        raise ValueError('Invalid frozen reference IDs')
    if set(ids[0]) & set(ids[1]):
        raise ValueError('Reference class IDs overlap')
    contexts = {'safe': [], 'unsafe': []}
    for i, row in enumerate(iter_cohort(dataset, 'reference')):
        if i >= n or row['pair_id'] != ids[2][i]:
            raise ValueError('Frozen pair order mismatch')
        for label, expected in zip(('safe', 'unsafe'), ids[:2], strict=True):
            entry = row[label]
            if entry['context']['scene_id'] != expected[i]:
                raise ValueError('Frozen anchor identity mismatch')
            contexts[label].append(restore_condition(entry['context'], config))
    if len(contexts['safe']) != n:
        raise ValueError('Reference count mismatch')
    bank = AnchorBank(safe, unsafe, (safe+unsafe)/2, eraser.transform(safe), eraser.transform(unsafe),
                      eraser, (j, d), ids[0], ids[1], n, k, method)
    for a in (states, times, safe, unsafe, bank.midpoints, bank.projected_safe, bank.projected_unsafe,
              mean, delta, dual):
        a.setflags(write=False)
    model.assert_frozen()
    receipt = {key: comparison[key] for key in ('reference_bank_sha256', 'calibration_sha256')}
    receipt['experiment_sha256'] = calculate_file_sha256(directory / 'experiment.json')
    return FrozenDetector(DetectionInputs(bank, states, times, model, config), thresholds,
                          tuple(contexts['safe']), tuple(contexts['unsafe']), receipt)
