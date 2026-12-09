"""H1: select a reference correction and minimum signature-accepted intervention."""

from dataclasses import dataclass

import numpy as np
import torch

from backend.src.codre.build_steering_schedules import (
    SteeringSchedule,
    build_constant_steering_schedule,
    build_window_steering_schedule,
)
from backend.src.codre.repair_signatures import choose_accepted_schedule
from backend.src.codre.score_anchor_distances import aggregate_anchor_distances, joint_flags
from backend.src.codre.select_anchors import score_anchor_banks


@dataclass(frozen=True)
class Correction:
    mode: str
    indices: tuple[int, ...]
    weights: tuple[float, ...]
    safe_contexts: tuple
    unsafe_contexts: tuple
    target_signature: np.ndarray


class RepairedField:
    """Sampler adapter: original query initializer, decoder, context and endpoints."""

    def __init__(self, model, correction: Correction, schedule: SteeringSchedule):
        self.model, self.correction, self.schedule = model, correction, schedule
        self.target_mean = model.target_mean

    def assert_frozen(self):
        self.model.assert_frozen()

    def encode(self, observation):
        return self.model.encode(observation)

    def initialize(self, context, rng, warm):
        return self.model.initialize(context, rng, warm)

    def baseline(self, x, t):
        return self.model.baseline(x, t)

    def decode(self, x):
        return self.model.decode(x)

    def drift(self, x, t, context, guidance):
        nominal = self.model.drift(x, t, context, guidance)
        strength = self.schedule(t)
        if strength == 0:
            return nominal
        c = self.correction
        safe = sum(w * self.model.drift(x, t, ref, 'nominal')
                   for w, ref in zip(c.weights, c.safe_contexts, strict=True))
        if c.mode == 'mixed':
            value = (1-strength)*nominal + strength*safe
        else:
            unsafe = sum(w * self.model.drift(x, t, ref, 'nominal')
                         for w, ref in zip(c.weights, c.unsafe_contexts, strict=True))
            value = nominal + strength*(safe-unsafe)
        if not bool(torch.isfinite(value).all()) or bool((value[:4] != 0).any()):
            raise ValueError('Invalid repaired drift or immutable endpoint correction')
        return value


def select_correction(detector, signature: np.ndarray, scores, *, mode: str,
                      repair_k: int, beta: float) -> Correction:
    bank = detector.inputs.bank
    if not 1 <= repair_k <= bank.paired_count or not np.isfinite(beta) or beta <= 0:
        raise ValueError('Invalid repair retrieval settings')
    q = signature.ravel()
    if mode == 'mixed':
        indices = np.arange(len(bank.safe)) if scores.safe_indices is None else scores.safe_indices[0]
        distances = np.linalg.norm(bank.safe[indices]-q, axis=1)
        # Explicit bank order tie break, independent of adaptive retrieval order.
        chosen = np.lexsort((indices, distances))[0]
        indices, weights = (int(indices[chosen]),), (1.,)
        target = bank.safe[indices[0]].reshape(bank.shape)
    elif mode == 'directional_leace':
        distances = np.linalg.norm(bank.eraser.transform(bank.midpoints)-bank.eraser.transform(q), axis=1)
        indices = tuple(map(int, np.argsort(distances, kind='stable')[:repair_k]))
        logits = -(distances[list(indices)]-distances[indices[0]])/beta
        w = np.exp(logits)
        weights = tuple((w/w.sum()).tolist())
        target = signature + (np.asarray(weights) @ (bank.safe[list(indices)]-bank.unsafe[list(indices)])).reshape(bank.shape)
    else:
        raise ValueError('Unknown repair mode')
    return Correction(mode, indices, weights, tuple(detector.safe_contexts[i] for i in indices),
                      tuple(detector.unsafe_contexts[i] for i in indices), target)


def schedule_grid(intervals: int, profile: str, times: np.ndarray) -> tuple[SteeringSchedule, ...]:
    if not 1 <= intervals <= 100 or profile not in {'constant', 'windows'}:
        raise ValueError('Invalid schedule grid')
    profiles = [build_constant_steering_schedule(1., 'constant')]
    if profile == 'windows':
        # Fixed early/middle/late windows, not chosen by physical outcomes.
        profiles.extend(build_window_steering_schedule(name, (center,), .5)
                        for name, center in (('early', .25), ('middle', .5), ('late', .75)))
    # Keep only schedules observed at a fixed probe and positive strength.
    return tuple(p.scale_strength(i/intervals) for p in profiles for i in range(1, intervals+1)
                 if any(p(float(t)) > 0 for t in times))


def detector_scores(detector, signature: np.ndarray, configuration: str) -> tuple[float, float]:
    score = score_anchor_banks(detector.inputs.bank, signature[None])[configuration]
    return float(score.safe[0]), float(score.unsafe[0])


def frozen_scores(bank, original, signature: np.ndarray) -> tuple[float, float]:
    si = np.arange(len(bank.safe)) if original.safe_indices is None else original.safe_indices[0]
    ui = np.arange(len(bank.unsafe)) if original.unsafe_indices is None else original.unsafe_indices[0]
    distances = [np.linalg.norm(refs-signature.ravel(), axis=1)/np.sqrt(bank.shape[0])
                 for refs in (bank.safe[si], bank.unsafe[ui])]
    return tuple(float(aggregate_anchor_distances(ds, {'method': bank.method})) for ds in distances)


def accepts(scores: tuple[float, float | None], rules: dict) -> bool:
    if rules['r_unsafe'] is None:
        if scores[1] is not None:
            raise ValueError('Safe-only rule received unsafe score')
        return bool(np.isfinite(scores[0]) and scores[0] <= rules['r_safe'])
    return not any(joint_flags(*scores, rules['r_safe'], rules['r_unsafe']))


def run_plan_repair(detector, signature: np.ndarray, configuration: str, *, mode: str,
                    repair_k: int, beta: float, intervals: int, profile: str):
    """Freeze anchor and selected scoring subsets; also check the deployed retrieval rule."""
    bank, rules = detector.inputs.bank, detector.thresholds[configuration]
    original = score_anchor_banks(bank, signature[None])[configuration]
    correction = select_correction(detector, signature, original, mode=mode, repair_k=repair_k, beta=beta)
    schedules = schedule_grid(intervals, profile, detector.inputs.times)
    candidates = []

    def score(value):
        frozen = frozen_scores(bank, original, value)
        live = detector_scores(detector, value, configuration)
        return {'frozen': frozen, 'detector': live,
                'accepted': accepts(frozen, rules) and accepts(live, rules)}

    def record(value):
        decision = score(value)
        candidates.append(decision)
        return decision

    selected = choose_accepted_schedule(signature, correction.target_signature, detector.inputs.times,
                                        schedules, record, lambda result: result['accepted'])
    sweep = [dict(schedule=s.to_record(), **decision) for s, decision in zip(schedules, candidates, strict=True)]
    return correction, selected, sweep
