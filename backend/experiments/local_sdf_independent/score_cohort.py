"""H1: one fixed-probe response per independent primary; retain unresolved rows."""

from dataclasses import dataclass

import numpy as np

from backend.experiments.local_sdf_independent.score_context import LocalScores
from backend.experiments.local_sdf_safety.sample_safety_pairs import Generation


@dataclass(frozen=True)
class ScoredGeneration:
    generation: Generation
    signature: np.ndarray | None
    scores: LocalScores | None

    def record(self, detector) -> dict:
        g, score = self.generation, self.scores
        return dict(scene_id=g.scene_id, geometry_id=g.scene.geometry_id, scenario=g.scene.scenario,
                    seed=g.seed, label=g.report['label'], dynamic_feasible=g.report['dynamic_feasible'],
                    failure_types=g.report['failure_types'], d_safe=None if score is None else score.safe,
                    d_unsafe=None if score is None else score.unsafe,
                    safe_anchor_ids=None if score is None else [detector.safe.ids[i] for i in score.safe_indices],
                    unsafe_anchor_ids=(None if score is None else [] if detector.unsafe is None
                                       else [detector.unsafe.ids[i] for i in score.unsafe_indices]))


def run_independent_scoring(generations, detector) -> list[ScoredGeneration]:
    results = []
    for g in generations:
        if g.sdf is None:
            results.append(ScoredGeneration(g, None, None))
            continue
        signature = detector.signature(detector.context(g))
        results.append(ScoredGeneration(g, signature, detector.score(g, signature)))
    return results
