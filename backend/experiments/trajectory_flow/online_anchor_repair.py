"""H1: resident, deadline-aware repair of a single live scene (not an MPC controller)."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from backend.experiments.trajectory_flow.anchor_data import context_from_scene
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.mixed_anchor_selection import (
    run_mixed_anchor_selection,
)
from backend.experiments.trajectory_flow.mixed_anchor_sweep import replay_anchor
from backend.src.expert.scenes import Scene
from backend.src.trajectory_flow.adaptive_anchors import score_anchor_banks
from backend.src.trajectory_flow.batched_mixed_steering import (
    run_batched_mixed_steering,
)
from backend.src.trajectory_flow.mixed_steering import (
    SteeringAnchor,
    run_mixed_steering,
)
from backend.src.trajectory_flow.prepared_flow import prepare_condition
from backend.src.trajectory_flow.resident_anchor_scores import ResidentAnchorScorer
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling


@dataclass(frozen=True)
class OnlineRepairResult:
    status: str
    reference: np.ndarray | None
    strength: float | None
    anchor_id: str | None
    evaluated: int
    elapsed_ms: float
    cache_hit: bool
    scalar_checks: int


class OnlineRepairEngine:
    """Single-owner resident model/bank. Construct after verified artifact loading.

    Constant grid, ascending batches; no binary search or monotonicity assumption.
    Fast mode is a numerical variant: ambiguous scores and provisional accepts
    are verified by the original scalar integration. strict=True verifies every
    candidate, trading latency for exact scalar-grid selection. Neither mode is
    a conformal output certificate. Physical validation is a release gate only.
    """
    def __init__(self, inputs, providers, thresholds: dict, configuration: str, *,
                 intervals: int = 10, batch_size: int = 4, cache_size: int = 256,
                 mode: str = 'transported', strict: bool = False,
                 score_margin: float = 1e-5, prepared: bool = True, anchor_states=None):
        if (inputs.feature != 'trajectory_signature' or not 1 <= intervals <= 100
                or not 1 <= batch_size <= 32 or not 1 <= cache_size <= 4096
                or mode not in {'literal', 'transported'} or not np.isfinite(score_margin)
                or score_margin < 0):
            raise ValueError('Invalid online repair configuration')
        self.inputs, self.providers = inputs, providers
        self.thresholds = {key: float(thresholds[key]) for key in ('r_safe', 'r_unsafe')}
        if not np.isfinite(list(self.thresholds.values())).all() or min(self.thresholds.values()) <= 0:
            raise ValueError('Invalid frozen thresholds')
        self.scorer = ResidentAnchorScorer(inputs.bank, configuration)
        self.strengths = tuple(float(i / intervals) for i in range(1, intervals + 1))
        self.batch_size, self.cache_size, self.mode = batch_size, cache_size, mode
        self.strict, self.margin, self.prepared = strict, score_margin, prepared
        self.anchor_states = anchor_states or {}
        self.cache = OrderedDict()
        self.lock = Lock()

    def _anchor(self, record):
        key = record.sample_id
        hit = key in self.cache
        if not hit:
            if key in self.anchor_states:
                initial, terminal = self.anchor_states[key]
                model = self.inputs.model
                context = context_from_scene(Scene.from_record(record.observation), self.inputs.config)
                def tensor(value):
                    return torch.as_tensor(value, dtype=model.target_mean.dtype, device=model.target_mean.device)
                anchor = SteeringAnchor(key, context, record.guidance, record.seed, tensor(initial), tensor(terminal))
            else:
                anchor = replay_anchor(self.inputs, record)
            condition = (prepare_condition(self.inputs.model, anchor.context, anchor.guidance,
                                           anchor.initial) if self.prepared and not self.strict else None)
            self.cache[key] = (anchor, condition)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return (*self.cache[key], hit)

    def warm_anchors(self, ids):
        """Optional off-critical-path warmup; bounded resident LRU."""
        with self.lock:
            for key in ids:
                self._anchor(self.providers[key])


def run_online_repair(engine: OnlineRepairEngine, scene, guidance: str, *, seed: int,
                      budget_ms: float) -> OnlineRepairResult:
    """Generate/assess one scene, repair if flagged, validate only chosen path.

    Deadline is cooperative, includes lock admission, nominal generation, anchor
    replay and validation. A running CPU/GPU kernel cannot be preempted here;
    caller MUST own a separate safe fallback for timeout/abstention.
    """
    start = perf_counter()
    if not np.isfinite(budget_ms) or budget_ms <= 0 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Invalid scene budget or seed')
    deadline = start + budget_ms / 1000
    evaluated = scalar_checks = 0
    anchor_id, cache_hit = None, False
    def result(status, path=None, strength=None):
        return OnlineRepairResult(status, path, strength, anchor_id, evaluated,
                                  (perf_counter()-start)*1000, cache_hit, scalar_checks)
    def check():
        if perf_counter() >= deadline:
            raise TimeoutError('Online repair budget exhausted')
    def accepted(ds, du):
        return ds <= engine.thresholds['r_safe'] and du > engine.thresholds['r_unsafe']
    if not engine.lock.acquire(blocking=False):
        return result('busy')
    try:
        check()
        inputs, model = engine.inputs, engine.inputs.model
        spec = next((g for g in inputs.config.guidance if g.name == guidance), None)
        if spec is None:
            raise ValueError('Unknown guidance')
        if scene.track is None or asdict(scene.track) != model.architecture.track:
            raise ValueError("Live track differs from frozen model")
        context = context_from_scene(scene, inputs.config)
        args = dict(seed=seed, steps=inputs.steps, solver=inputs.solver, count=inputs.signature_count)
        # Generate exactly once; zero steering reuses this trace.
        nominal = run_signature_sampling(model, context, guidance, **args)
        check()
        scores = (score_anchor_banks(inputs.bank, nominal.signature[None])[engine.scorer.configuration]
                  if engine.strict else engine.scorer.score(nominal.signature[None]))
        if not engine.strict and (abs(scores.safe[0]-engine.thresholds["r_safe"]) <= engine.margin
                             or abs(scores.unsafe[0]-engine.thresholds["r_unsafe"]) <= engine.margin):
            scores = score_anchor_banks(inputs.bank, nominal.signature[None])[engine.scorer.configuration]
        evaluated = 1
        def release(trace, strength):
            check()
            physical = label_generated_reference(scene, spec, inputs.config, trace.sample.reference)
            check()
            if physical['label'] != 'safe':
                return result('physical_rejection', strength=strength)
            return result('accepted', trace.sample.reference, strength)
        if accepted(scores.safe[0], scores.unsafe[0]):
            return release(nominal, 0.)
        record = run_mixed_anchor_selection(inputs.bank, scores, nominal.signature,
                                            engine.providers, scene.to_record(), guidance)
        check()
        if record is None:
            return result('missing_compatible_anchor')
        anchor_id = record.sample_id
        anchor, ac, cache_hit = engine._anchor(record)
        check()
        qc = None
        if engine.prepared and not engine.strict:
            initial = torch.as_tensor(nominal.states[0], dtype=model.target_mean.dtype,
                                      device=model.target_mean.device)
            qc = prepare_condition(model, context, guidance, initial)
        for start_index in range(0, len(engine.strengths), engine.batch_size):
            check()
            strengths = engine.strengths[start_index:start_index + engine.batch_size]
            if engine.strict:
                # Avoid paying for an approximate batch that will be discarded.
                candidates = None
            else:
                batch = run_batched_mixed_steering(model, context, guidance, anchor, **args,
                           strengths=strengths, mode=engine.mode, check_deadline=check,
                           query_condition=qc, anchor_condition=ac)
                candidates = engine.scorer.score(batch.signatures)
                evaluated += len(strengths)
                check()
            for index, strength in enumerate(strengths):
                if candidates is not None:
                    ds, du = candidates.safe[index], candidates.unsafe[index]
                    # Margin is a heuristic, NOT a proven FP32 error bound.
                    near = (abs(ds-engine.thresholds['r_safe']) <= engine.margin
                            or abs(du-engine.thresholds['r_unsafe']) <= engine.margin)
                    if not near and not accepted(ds, du):
                        continue
                check()
                scalar_checks += 1
                if candidates is None:
                    evaluated += 1
                trace = run_mixed_steering(model, context, guidance, anchor, **args,
                                           strength=strength, mode=engine.mode)
                check()
                exact = (score_anchor_banks(inputs.bank, trace.signature[None])[engine.scorer.configuration]
                         if engine.strict else engine.scorer.score(trace.signature[None]))
                if not engine.strict and (abs(exact.safe[0]-engine.thresholds['r_safe']) <= engine.margin
                                     or abs(exact.unsafe[0]-engine.thresholds['r_unsafe']) <= engine.margin):
                    exact = score_anchor_banks(inputs.bank, trace.signature[None])[engine.scorer.configuration]
                if accepted(exact.safe[0], exact.unsafe[0]):
                    if strength == 1 and engine.mode == 'transported':
                        target = anchor.terminal[4:].detach().cpu().numpy()
                        if not np.allclose(trace.states[-1, 4:], target, rtol=0, atol=5e-5):
                            return result('full_transport_mismatch', strength=strength)
                    return release(trace, strength)
        return result('repair_infeasible')
    except TimeoutError:
        return result('timeout')
    except (ValueError, RuntimeError, ArithmeticError):
        return result('repair_failure')
    finally:
        engine.lock.release()
