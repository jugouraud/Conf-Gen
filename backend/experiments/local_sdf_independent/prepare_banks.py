"""H1: freeze independent reference contexts and fixed unconditional probes."""

from dataclasses import dataclass, replace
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
    k_unsafe: int | None = None

    def context(self, generation):
        return make_local_context(generation.scene_id, generation.scene.goal, generation.scene.speed,
                                  generation.sdf, self.config.grid, self.config.dataset.horizon,
                                  self.config.dataset.dt)

    def signature(self, context):
        return probe_signature(self.model, context, self.states, self.times)

    def score(self, generation, signature):
        curved = self.config.dataset.curvature != (0., 0.)
        features = context_features(generation.scene, curved=curved)
        return run_context_scoring(features, signature, self.safe, self.unsafe,
                                   self.k, k_unsafe=self.k_unsafe)

    def subset(self, count: int, references) -> 'IndependentDetector':
        """Nested first-eligible quotas, with the maximum bank's frozen probes."""
        mixed = self.unsafe is not None and self.config.dataset.include_nonblocking
        scenarios = {g.scene_id: g.scene.scenario for g in references}

        def take(bank, safe_class):
            if bank is None:
                return None
            indices = list(range(count))
            if safe_class and mixed:
                indices = sorted([i for i, key in enumerate(bank.ids) if scenarios[key] == 'detour'][:count-count//2]
                                 + [i for i, key in enumerate(bank.ids) if scenarios[key] == 'nonblocking'][:count//2])
            if len(indices) != count or count > len(bank.ids):
                raise ValueError('Invalid nested reference quota')
            features, signatures = bank.features[indices], bank.signatures[indices]
            features.setflags(write=False)
            signatures.setflags(write=False)
            return ClassBank(tuple(bank.ids[i] for i in indices), tuple(bank.contexts[i] for i in indices),
                             features, signatures)

        return replace(self, safe=take(self.safe, True), unsafe=take(self.unsafe, False))


def run_prepare_independent_banks(references, config, model, safety, output: Path, *,
                                  seed: int, k: int, regime: str = 'obstacle',
                                  k_unsafe: int | None = None) -> IndependentDetector:
    if regime not in ('clear', 'obstacle') or any(
            len(g.scene.circles) != (0 if regime == 'clear' else 1) for g in references):
        raise ValueError('Reference regime mismatch')
    labels = ('safe',) if regime == 'clear' else ('safe', 'unsafe')
    groups = {label: [g for g in references if g.report['label'] == label] for label in labels}
    if (not 1 <= k <= len(groups['safe']) or len(groups['safe']) < 3
            or (regime == 'obstacle' and not 1 <= (k if k_unsafe is None else k_unsafe) <= len(groups['unsafe']))
            or (regime == 'obstacle' and len(groups['unsafe']) < 3)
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
        curved = config.dataset.curvature != (0., 0.)
        features = np.stack([context_features(g.scene, curved=curved) for g in rows])
        signatures = np.stack([probe_signature(model, c, states, times) for c in contexts])
        features.setflags(write=False)
        signatures.setflags(write=False)
        banks[label] = ClassBank(tuple(g.scene_id for g in rows), contexts, features, signatures)
    np.savez(output / 'reference_bank.npz', states=states, times=times, probe_seeds=seeds,
             probe_scene_ids=np.asarray([c.episode for c in probe_contexts]),
             **{f'{label}_{key}': np.asarray(getattr(bank, key)) for label, bank in banks.items()
                for key in ('ids', 'features', 'signatures')})
    model.assert_frozen()
    return IndependentDetector(model, config, states, times, banks['safe'], banks.get('unsafe'), k, k_unsafe)
