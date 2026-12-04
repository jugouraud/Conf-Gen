"""Compatibility alias; new code should import backend.src.codre.select_anchors."""

import sys

from backend.src.codre import select_anchors

sys.modules[__name__] = select_anchors
