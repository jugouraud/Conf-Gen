"""H1: freeze independent reference contexts and fixed unconditional probes."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from backend.experiments.local_sdf_detection.prepare_detection import (
    probe_signature,
    unconditional_probes,
)
from backend.experiments.local_sdf_independent.generate_cohort import safe_scenario_quotas
from backend.experiments.local_sdf_independent.score_context import (
    ClassBank,
    context_features,
    run_context_scoring,
)
from backend.src.trajectory_flow.generate_local_scenes import rasterize_sdf
from backend.src.trajectory_flow.local_sdf_model import make_local_context


def retrieval_features(scene, config, mode: str, model, *, include_clear: bool = False) -> np.ndarray:
    if mode == 'sdf':
        # Preserve physical information access: reconstruct the full SDF even
        # when the generation/signature context has an omitted obstacle.
        physical = make_local_context(scene.geometry_id, scene.goal, scene.speed,
                                      rasterize_sdf(scene, config.grid), config.grid,
                                      config.dataset.horizon, config.dataset.dt)
        with torch.inference_mode():
            value = model.scene_embedding([physical])[0].cpu().numpy().astype(float)
        if value.shape != (model.architecture.context_width,) or not np.isfinite(value).all():
            raise ValueError('Invalid learned scene embedding')
        return value
    if mode != 'handcrafted':
        raise ValueError('Unknown context mode')
    return context_features(scene, curved=config.dataset.curvature != (0., 0.),
                            variable=config.dataset.include_s_bends, include_clear=include_clear)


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
    context_mode: str = 'handcrafted'
    include_clear: bool = False

    def context(self, generation):
        return generation_context(generation, self.config)

    def signature(self, context):
        return probe_signature(self.model, context, self.states, self.times)

    def features(self, generation) -> np.ndarray:
        return retrieval_features(generation.scene, self.config, self.context_mode, self.model,
                                  include_clear=self.include_clear)

    def score(self, generation, signature):
        return run_context_scoring(self.features(generation), signature, self.safe, self.unsafe,
                                   self.k, k_unsafe=self.k_unsafe, context_mode=self.context_mode,
                                   include_clear=self.include_clear)

    def with_context_mode(self, mode: str, references, output: Path) -> 'IndependentDetector':
        """Replace retrieval features only; never regenerate probes or signatures."""
        if mode == self.context_mode:
            return self
        scenes = {g.scene_id: g.scene for g in references}

        def convert(bank):
            if bank is None:
                return None
            features = np.stack([retrieval_features(scenes[key], self.config, mode, self.model,
                                                   include_clear=self.include_clear) for key in bank.ids])
            features.setflags(write=False)
            return replace(bank, features=features)

        detector = replace(self, safe=convert(self.safe), unsafe=convert(self.unsafe), context_mode=mode)
        banks = {'safe': detector.safe, 'unsafe': detector.unsafe}
        np.savez(output / f'context_features_{mode}.npz',
                 **{f'{label}_{key}': np.asarray(getattr(bank, key)) for label, bank in banks.items()
                    if bank is not None for key in ('ids', 'features')})
        return detector

    def subset(self, count: int, references) -> 'IndependentDetector':
        """Nested first-eligible quotas, with the maximum bank's frozen probes."""
        mixed = self.unsafe is not None and (self.config.dataset.include_nonblocking or self.include_clear)
        quotas = safe_scenario_quotas(count, self.config.dataset.include_nonblocking,
                                     'mixed' if self.include_clear else 'obstacle')
        scenarios = {g.scene_id: g.scene.scenario for g in references}

        def take(bank, safe_class):
            if bank is None:
                return None
            indices = list(range(count))
            if safe_class and mixed:
                indices = []
                for scenario, quota in quotas.items():
                    candidates = [i for i, key in enumerate(bank.ids) if scenarios[key] == scenario]
                    indices.extend(candidates[:quota])
                indices.sort()
            if len(indices) != count or count > len(bank.ids):
                raise ValueError('Invalid nested reference quota')
            features, signatures = bank.features[indices], bank.signatures[indices]
            features.setflags(write=False)
            signatures.setflags(write=False)
            return ClassBank(tuple(bank.ids[i] for i in indices), tuple(bank.contexts[i] for i in indices),
                             features, signatures)

        return replace(self, safe=take(self.safe, True), unsafe=take(self.unsafe, False))


def generation_context(g, config):
    context = make_local_context(g.scene_id, g.scene.goal, g.scene.speed, g.sdf, config.grid,
                                 config.dataset.horizon, config.dataset.dt)
    return replace(context, embedding_delta=g.embedding_delta) if g.embedding_delta else context


def reference_geometries_valid(references) -> bool:
    """Only explicit same-scene unsafe/safe counterfactual pairs may repeat a geometry."""
    by_id = {g.scene_id: g for g in references}
    if len(by_id) != len(references):
        return False
    primary_geometries = set()
    parents = set()
    for g in references:
        if g.counterfactual_of is None:
            if g.embedding_delta or g.scene.geometry_id in primary_geometries:
                return False
            primary_geometries.add(g.scene.geometry_id)
            continue
        parent = by_id.get(g.counterfactual_of)
        if (parent is None or parent.counterfactual_of is not None or parent.embedding_delta
                or parent.scene_id in parents or parent.scene is not g.scene or parent.seed != g.seed
                or not np.array_equal(parent.sdf, g.sdf) or not g.embedding_delta
                or {g.report['label'], parent.report['label']} != {'safe', 'unsafe'}):
            return False
        parents.add(parent.scene_id)
    return True


def run_prepare_independent_banks(references, config, model, safety, output: Path, *,
                                  seed: int, k: int, regime: str = 'obstacle',
                                  k_unsafe: int | None = None, context_mode: str = 'handcrafted') -> IndependentDetector:
    allowed = {'clear': (0,), 'obstacle': (1,), 'mixed': (0, 1)}
    if regime not in allowed or any(len(g.scene.circles) not in allowed[regime] for g in references):
        raise ValueError('Reference regime mismatch')
    labels = ('safe',) if regime == 'clear' else ('safe', 'unsafe')
    groups = {label: [g for g in references if g.report['label'] == label] for label in labels}
    if (not 1 <= k <= len(groups['safe']) or len(groups['safe']) < 3
            or (regime != 'clear' and not 1 <= (k if k_unsafe is None else k_unsafe) <= len(groups['unsafe']))
            or (regime != 'clear' and (len(groups['unsafe']) < 3
                                      or any(not len(g.scene.circles) for g in groups['unsafe'])))
            or not reference_geometries_valid(references)
            or sum(map(len, groups.values())) != len(references)):
        raise ValueError('Invalid independent reference bank')

    def context(g):
        return generation_context(g, config)

    # As in the original detector, probes use NULL drift, not conditional paths.
    # Three fixed reference endpoints; independent Gaussian probe seeds.
    probe_contexts = [context(g) for g in groups['safe'][:3]]
    states, times, seeds = unconditional_probes(model, probe_contexts, seed=seed, per_path=3,
                                                steps=safety.steps, solver=safety.solver)
    banks = {}
    for label, rows in groups.items():
        contexts = tuple(map(context, rows))
        features = np.stack([retrieval_features(g.scene, config, context_mode, model,
                                               include_clear=regime == 'mixed') for g in rows])
        signatures = np.stack([probe_signature(model, c, states, times) for c in contexts])
        features.setflags(write=False)
        signatures.setflags(write=False)
        banks[label] = ClassBank(tuple(g.scene_id for g in rows), contexts, features, signatures)
    np.savez(output / 'reference_bank.npz', states=states, times=times, probe_seeds=seeds,
             context_mode=np.asarray(context_mode),
             probe_scene_ids=np.asarray([c.episode for c in probe_contexts]),
             **{f'{label}_{key}': np.asarray(getattr(bank, key)) for label, bank in banks.items()
                for key in ('ids', 'features', 'signatures')})
    model.assert_frozen()
    return IndependentDetector(model, config, states, times, banks['safe'], banks.get('unsafe'),
                               k, k_unsafe, context_mode, regime == 'mixed')
