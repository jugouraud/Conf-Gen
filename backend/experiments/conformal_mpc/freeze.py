"""Compatibility alias; new code should import backend.experiments.conformal_mpc.freeze_policy."""

import sys

from backend.experiments.conformal_mpc import freeze_policy

sys.modules[__name__] = freeze_policy
