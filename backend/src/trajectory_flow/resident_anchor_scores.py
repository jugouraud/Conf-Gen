"""Compatibility alias; new code should import backend.src.codre.score_resident_anchors."""

import sys

from backend.src.codre import score_resident_anchors

sys.modules[__name__] = score_resident_anchors
