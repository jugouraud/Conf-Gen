"""Compatibility alias; new code should import backend.experiments.conformal_mpc.prepare_simulation."""

import sys

from backend.experiments.conformal_mpc import prepare_simulation

sys.modules[__name__] = prepare_simulation
