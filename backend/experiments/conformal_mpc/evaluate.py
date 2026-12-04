"""Compatibility alias; new code should import backend.experiments.conformal_mpc.evaluate_simulation."""

import sys

from backend.experiments.conformal_mpc import evaluate_simulation

sys.modules[__name__] = evaluate_simulation
