"""Compatibility alias; new code should import backend.experiments.conformal_mpc.report_simulation."""

import sys

from backend.experiments.conformal_mpc import report_simulation

sys.modules[__name__] = report_simulation
