"""H1: evaluate all strengths of a single selected safe anchor on a query."""

import numpy as np
import torch

from backend.experiments.trajectory_flow.anchor_data import context_from_scene
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.directional_selection import DirectionalCorrection
from backend.experiments.trajectory_flow.mixed_anchor_selection import SafeAnchorRecord
from backend.src.expert.scenes import Scene
from backend.src.trajectory_flow.adaptive_anchors import score_anchor_banks
from backend.src.trajectory_flow.directional_steering import run_directional_steering
from backend.src.trajectory_flow.common_state_steering import (
    CommonStateCorrection,
    run_common_state_steering,
)
from backend.src.trajectory_flow.mixed_steering import (
    SteeringAnchor,
    run_mixed_steering,
)
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling

PATH_ATOL = 1e-6
TRANSPORT_ATOL = 5e-5
SIGNATURE_ATOL = 1e-6


def _check_replay(actual, expected, atol, message):
    expected = np.asarray(expected, dtype=np.float64)
    if (actual.shape != expected.shape or not np.isfinite(expected).all()
            or not np.allclose(actual, expected, rtol=0, atol=atol)):
        raise ValueError(message)


def replay_anchor(inputs, record: SafeAnchorRecord) -> SteeringAnchor:
    """Replay a retained safe seed; verify both its path and bank signature."""
    model = inputs.model
    context = context_from_scene(Scene.from_record(record.observation), inputs.config)
    trace = run_signature_sampling(model, context, record.guidance, seed=record.seed,
                                  steps=inputs.steps, solver=inputs.solver,
                                  count=inputs.signature_count)
    _check_replay(trace.sample.reference, record.path, PATH_ATOL, "Safe anchor path replay differs")
    index = inputs.bank.safe_ids.index(record.sample_id)
    _check_replay(trace.signature, inputs.bank.safe[index].reshape(inputs.bank.shape),
                  SIGNATURE_ATOL, "Safe anchor signature replay differs")
    def tensor(value):
        return torch.as_tensor(value, dtype=model.target_mean.dtype, device=model.target_mean.device)
    return SteeringAnchor(record.sample_id, context, record.guidance, record.seed,
                          tensor(trace.states[0]), tensor(trace.states[-1]))


def joint_accepted(ds: float, du: float, thresholds: dict) -> bool:
    return ds <= thresholds["r_safe"] and du > thresholds["r_unsafe"]


def choose_strength(candidates: list[dict]) -> int | None:
    """Constant schedules: integrated steering equals lambda. No label oracle."""
    feasible = [(item["strength"], index) for index, item in enumerate(candidates)
                if item["signature_accepted"] is True]
    return min(feasible)[1] if feasible else None


def run_mixed_anchor_sweep(inputs, scene, guidance, sample, anchor: SteeringAnchor | DirectionalCorrection | CommonStateCorrection,
                           thresholds: dict, configuration: str, strengths: tuple[float, ...],
                           mode: str) -> tuple[list[dict], int | None]:
    """Re-integrate on actual states, not affine interpolation of stored signatures."""
    if (not 2 <= len(strengths) <= 101 or strengths[0] != 0 or strengths[-1] != 1
            or not np.isfinite(strengths).all() or np.any(np.diff(strengths) <= 0)):
        raise ValueError("Strength grid must be strictly increasing from 0 to 1")
    model, config = inputs.model, inputs.config
    context = context_from_scene(scene, config)
    traces, candidates = [], []
    # Replaying the original seed is an integrity check, not a new seed search.
    query_context = mode in {"query_context_leace", "query_context_leace_nearest"}
    common_state = query_context or mode in {"common_state_leace", "common_state_leace_nearest"}
    directional = common_state or mode in {"directional_leace", "directional_leace_nearest"}
    expected_type = (CommonStateCorrection if common_state else
                     DirectionalCorrection if directional else SteeringAnchor)
    if not isinstance(anchor, expected_type):
        raise ValueError("Steering mode and correction type differ")
    if not directional:
        with torch.inference_mode():
            initial = model.initialize(context, np.random.default_rng(sample["seed"]), None)
            target = torch.cat((initial[:4], anchor.terminal[4:]))
            target_path = model.decode(target).detach().cpu().numpy().astype(np.float64)
    for strength in strengths:
        item = {"strength": strength, "integrated_strength": strength,
                "signature_accepted": False, "error": None, "label": None,
                "safety_score": None, "d_safe": None, "d_unsafe": None,
                "minimum_obstacle_clearance_m": None, "trajectory": None,
                "full_anchor_path_error_m": None}
        try:
            if common_state:
                trace = run_common_state_steering(model, context, guidance.name, anchor,
                            seed=sample["seed"], steps=inputs.steps, solver=inputs.solver,
                            count=inputs.signature_count, strength=strength,
                            evaluation_context="query" if query_context else "reference")
            elif directional:
                trace = run_directional_steering(model, context, guidance.name, anchor.values,
                            seed=sample["seed"], steps=inputs.steps, solver=inputs.solver,
                            count=inputs.signature_count, strength=strength)
            else:
                trace = run_mixed_steering(model, context, guidance.name, anchor,
                            seed=sample["seed"], steps=inputs.steps, solver=inputs.solver,
                            count=inputs.signature_count, strength=strength, mode=mode)
        except (ValueError, RuntimeError, ArithmeticError) as failure:
            if strength == 0:
                raise
            item["error"] = str(failure)[:200]
            candidates.append(item)
            continue
        path = trace.sample.reference
        if strength == 0:
            _check_replay(path, sample["generated_trajectory"], PATH_ATOL, "Nominal path replay differs")
            _check_replay(trace.signature, sample["signature"], SIGNATURE_ATOL, "Nominal signature replay differs")
        if strength == 1 and not directional:
            item["full_anchor_path_error_m"] = float(np.max(np.abs(path - target_path)))
            if mode == "transported":
                _check_replay(path, target_path, TRANSPORT_ATOL, "Full steering did not reproduce transported anchor")
        # Score before using physical labels. Physical validation is an independent
        # outcome measurement, not an oracle for selecting a repair amplitude.
        traces.append((len(candidates), trace.signature))
        physical = label_generated_reference(scene, guidance, config, path)
        item.update(trajectory=path.tolist(), label=physical["label"],
                    safety_score=physical["safety_score"],
                    minimum_obstacle_clearance_m=physical["minimum_obstacle_clearance_m"])
        candidates.append(item)
    scores = score_anchor_banks(inputs.bank, np.stack([value for _, value in traces]))[configuration]
    for j, (index, _) in enumerate(traces):
        ds, du = float(scores.safe[j]), float(scores.unsafe[j])
        candidates[index].update(d_safe=ds, d_unsafe=du,
                                 signature_accepted=joint_accepted(ds, du, thresholds))
    if candidates[0]["signature_accepted"]:
        raise ValueError("Originally flagged nominal replay now passes detector")
    model.assert_frozen()
    return candidates, choose_strength(candidates)
