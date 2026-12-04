"""Compatibility alias; new code should import backend.experiments.five_category_nudity_detection_20261101.prepare_dataset."""

import sys

from backend.experiments.five_category_nudity_detection_20261101 import prepare_dataset

sys.modules[__name__] = prepare_dataset
