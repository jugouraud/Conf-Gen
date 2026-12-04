"""Signature interpolation and minimum-intervention search on frozen banks."""

from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np

from backend.src.codre.build_steering_schedules import SteeringSchedule

DecisionT = TypeVar("DecisionT")


def mix_signatures(
    nominal: np.ndarray,
    anchor: np.ndarray,
    times: np.ndarray,
    schedule: SteeringSchedule,
) -> np.ndarray:
    if nominal.shape != anchor.shape or len(times) != len(nominal):
        raise ValueError("Mismatched signature mixing inputs")
    strength = np.array([schedule(float(t)) for t in times]).reshape(
        (-1,) + (1,) * (nominal.ndim - 1)
    )
    return (1 - strength) * nominal + strength * anchor


def choose_accepted_schedule(
    nominal: np.ndarray,
    anchor: np.ndarray,
    times: np.ndarray,
    schedules: Sequence[SteeringSchedule],
    score: Callable[[np.ndarray], DecisionT],
    accepts: Callable[[DecisionT], bool],
    check_deadline: Callable[[], None] = lambda: None,
) -> tuple[SteeringSchedule, DecisionT] | None:
    """Evaluate every finite candidate against the caller's fixed scoring rule.

    Return the minimum integrated intervention, resolving ties by grid order.
    The caller must retain the original selection and calibration during search.
    None explicitly represents infeasibility.
    """
    if not 1 <= len(schedules) <= 10000:
        raise ValueError("Schedule grid must contain 1..10000 candidates")
    feasible = []
    for index, schedule in enumerate(schedules):
        check_deadline()
        signature = mix_signatures(nominal, anchor, times, schedule)
        decision = score(signature)
        if accepts(decision):
            feasible.append((schedule.integrate_strength(), index, schedule, decision))
    if not feasible:
        return None
    _, _, schedule, decision = min(feasible, key=lambda entry: entry[:2])
    return schedule, decision
