"""H1: score each original condition once with all frozen configurations."""

from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_detection.prepare_detection import DetectionInputs
from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort
from backend.src.codre.select_anchors import CONFIGURATIONS, score_anchor_banks, selected_ids


def run_cohort_scoring(root: Path, split: str, expected: int,
                       inputs: DetectionInputs) -> dict[str, list[dict]]:
    """Return distances and audit rows; replicate seeds never enter scores/metrics.

    Labels are the frozen clearance labels. Dynamic failures are not censored.
    Unresolved outcomes remain visible; missing conditions have null distances.
    """
    if split not in {"calibration", "paired_test", "generalization_test"}:
        raise ValueError("Expected a non-reference cohort")
    rows, signatures, indices = [], [], []
    seen = set()
    for row in iter_cohort(root, split):
        family = row["geometry_id"]
        if family in seen or len(seen) >= expected:
            raise ValueError("Cohort geometry reused or count exceeds metadata")
        seen.add(family)
        entries = ([(row[label]["context"], row[label]["generation"]) for label in ("safe", "unsafe")]
                   if split == "paired_test" else [(row["context"], row["primary"])])
        for context, generation in entries:
            label = generation["label"]
            if (label not in {"safe", "unsafe", "indeterminate", "unavailable"}
                    or context["geometry_id"] != family or context["scene_id"] != generation["scene_id"]
                    or type(generation["dynamic_feasible"]) is not bool):
                raise ValueError("Invalid cohort generation")
            rows.append({"split": split, "base_id": row["base_id"], "geometry_id": family,
                         "scene_id": context["scene_id"], "scenario": row["scenario"],
                         "seed": generation["seed"], "label": label,
                         "dynamic_feasible": generation["dynamic_feasible"],
                         "failure_types": generation["failure_types"],
                         "d_safe": None, "d_unsafe": None,
                         "safe_anchor_ids": None, "unsafe_anchor_ids": None})
            if context["sdf"] is None:
                if label != "unavailable":
                    raise ValueError("Resolved or indeterminate outcome without its original condition")
                continue
            indices.append(len(rows) - 1)
            signatures.append(inputs.signature(context))
    if len(seen) != expected:
        raise ValueError("Cohort count differs from metadata")
    result = {name: [dict(row) for row in rows] for name in CONFIGURATIONS}
    if signatures:
        scores = score_anchor_banks(inputs.bank, np.stack(signatures))
        for name, score in scores.items():
            for i, index in enumerate(indices):
                result[name][index].update(d_safe=float(score.safe[i]), d_unsafe=float(score.unsafe[i]),
                                           **selected_ids(inputs.bank, score, i))
    inputs.model.assert_frozen()
    return result
