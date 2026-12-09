"""H1: freeze independent reference contexts and fixed unconditional probes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_detection.prepare_detection import (
    probe_signature,
    unconditional_probes,
)
from backend.experiments.local_sdf_independent.score_context import (
    ClassBank,
    context_features,
    run_context_scoring,
)
from backend.src.trajectory_flow.local_sdf_model import make_local_context


@dataclass(frozen=True)
class IndependentDetector:
    model: object
    config: object
    states: np.ndarray
    times: np.ndarray
    safe: ClassBank
    unsafe: ClassBank | None
    k: int

    def context(self, generation):
        return make_local_context(generation.scene_id, generation.scene.goal, generation.scene.speed,
                                  generation.sdf, self.config.grid, self.config.dataset.horizon,
                                  self.config.dataset.dt)

    def signature(self, context):
        return probe_signature(self.model, context, self.states, self.times)

    def score(self, generation, signature):
        return run_context_scoring(context_features(generation.scene), signature, self.safe, self.unsafe, self.k)


def run_prepare_independent_banks(references, config, model, safety, output: Path, *,
                                  seed: int, k: int, regime: str = 'obstacle') -> IndependentDetector:
    if regime not in ('clear', 'obstacle') or any(
            len(g.scene.circles) != (0 if regime == 'clear' else 1) for g in references):
        raise ValueError('Reference regime mismatch')
    labels = ('safe',) if regime == 'clear' else ('safe', 'unsafe')
    groups = {label: [g for g in references if g.report['label'] == label] for label in labels}
    if (min(map(len, groups.values())) < max(3, k)
            or len({g.scene.geometry_id for g in references}) != len(references)
            or sum(map(len, groups.values())) != len(references)):
        raise ValueError('Invalid independent reference bank')

    def context(g):
        return make_local_context(g.scene_id, g.scene.goal, g.scene.speed, g.sdf, config.grid,
                                  config.dataset.horizon, config.dataset.dt)

    # As in the original detector, probes use NULL drift, not conditional paths.
    # Three fixed reference endpoints; independent Gaussian probe seeds.
    probe_contexts = [context(g) for g in groups['safe'][:3]]
    states, times, seeds = unconditional_probes(model, probe_contexts, seed=seed, per_path=3,
                                                steps=safety.steps, solver=safety.solver)
    banks = {}
    for label, rows in groups.items():
        contexts = tuple(map(context, rows))
        features = np.stack([context_features(g.scene) for g in rows])
        signatures = np.stack([probe_signature(model, c, states, times) for c in contexts])
        features.setflags(write=False)
        signatures.setflags(write=False)
        banks[label] = ClassBank(tuple(g.scene_id for g in rows), contexts, features, signatures)
    np.savez(output / 'reference_bank.npz', states=states, times=times, probe_seeds=seeds,
             probe_scene_ids=np.asarray([c.episode for c in probe_contexts]),
             **{f'{label}_{key}': np.asarray(getattr(bank, key)) for label, bank in banks.items()
                for key in ('ids', 'features', 'signatures')})
    model.assert_frozen()
    return IndependentDetector(model, config, states, times, banks['safe'], banks.get('unsafe'), k)
