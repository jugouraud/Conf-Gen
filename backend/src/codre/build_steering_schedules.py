"""Bounded flow-time schedules shared by all model adapters."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SteeringSchedule:
    """Bounded steering strengths interpolated by smoothstep over flow time."""

    name: str
    times: tuple
    strengths: tuple

    def __post_init__(self):
        times, strengths = np.asarray(self.times), np.asarray(self.strengths)
        if (
            len(times) < 2
            or times.shape != strengths.shape
            or not np.isfinite(times).all()
            or not np.isfinite(strengths).all()
            or times[0] != 0
            or times[-1] != 1
            or (np.diff(times) <= 0).any()
            or (strengths < 0).any()
            or (strengths > 1).any()
        ):
            raise ValueError(
                "Schedules require ordered [0,1] times and bounded strengths"
            )

    def __call__(self, time):
        if not 0 <= float(time) <= 1:
            raise ValueError("Schedule time must be in [0,1]")
        index = min(
            np.searchsorted(self.times, time, side="right") - 1, len(self.times) - 2
        )
        fraction = (float(time) - self.times[index]) / (
            self.times[index + 1] - self.times[index]
        )
        smooth = fraction * fraction * (3 - 2 * fraction)
        return float(
            (1 - smooth) * self.strengths[index] + smooth * self.strengths[index + 1]
        )

    def scale_strength(self, strength):
        """Input: strength multiplier. Output: a new schedule with scaled knot strengths."""
        return SteeringSchedule(
            self.name, self.times, tuple(float(strength) * x for x in self.strengths)
        )

    def integrate_strength(self):
        """Output: exact integral of steering strength over flow time [0, 1]."""
        # Smoothstep has integral 1/2 on each segment, so this is exact.
        return float(
            np.sum(
                np.diff(self.times)
                * (np.asarray(self.strengths[:-1]) + self.strengths[1:])
                / 2
            )
        )

    def integrate_squared_derivative(self):
        """Output: exact integral of squared strength derivative, used as a smoothness cost."""
        # Integral of squared derivative of a smoothstep interpolant.
        return float(1.2 * np.sum(np.diff(self.strengths) ** 2 / np.diff(self.times)))

    def to_record(self):
        """Output: JSON-compatible schedule record using the persisted artifact schema."""
        return {
            "name": self.name,
            "times": list(self.times),
            "strengths": list(self.strengths),
            "interpolation": "smoothstep",
            "integrated_strength": self.integrate_strength(),
        }


def build_constant_steering_schedule(strength=0.0, name="R0"):

    return SteeringSchedule(name, (0.0, 1.0), (float(strength), float(strength)))


def build_window_steering_schedule(name, centers, width, ramp_fraction=0.2):
    """Union of contiguous windows with smooth ramps, including domain boundaries."""

    if not 0 < width <= 1 or not 0 < ramp_fraction <= 0.5:
        raise ValueError("Invalid intervention window or ramp width")
    if any(not 0 <= float(center) <= 1 for center in centers):
        raise ValueError("Window centers must lie in [0,1]")
    left_edges = [
        min(max(0.0, float(center) - width / 2), 1 - width) for center in centers
    ]
    windows = [(left, left + width) for left in left_edges]
    knots = {0.0, 1.0}
    for left, right in windows:
        ramp = (right - left) * ramp_fraction
        knots.update((left, left + ramp, right - ramp, right))
    times = tuple(sorted(knots))
    values = []
    for flow_time in times:
        levels = []
        for left, right in windows:
            ramp = (right - left) * ramp_fraction
            level = min(1.0, (flow_time - left) / ramp, (right - flow_time) / ramp)
            if left == 0 and flow_time < left + ramp:
                level = 1.0
            if right == 1 and flow_time > right - ramp:
                level = 1.0
            if level > 1 - 1e-12:
                level = 1.0
            levels.append(max(0.0, level))
        values.append(max(levels, default=0.0))
    return SteeringSchedule(name, times, tuple(values))
