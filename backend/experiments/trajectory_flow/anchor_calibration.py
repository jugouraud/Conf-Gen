"""H1: calibrate each frozen joint detector on independent physical labels."""

import math
from pathlib import Path

import numpy as np

from backend.src.codre.calibrate_thresholds import calculate_conformal_cutoff
from backend.src.codre.select_anchors import (
    AnchorBank,
    ClassScores,
    score_anchor_banks,
    selected_ids,
)
from backend.src.detection.calibration import cap_unsafe_cutoff
from backend.src.expert.storage import publish_jsonl, publish_record


def fit_joint_thresholds(scores: ClassScores, labels: np.ndarray, *, alpha: float,
                         unsafe_alpha: float, cap_alpha: float | None) -> dict:
    if not 0 < alpha < 1 or not 0 < unsafe_alpha < 1 or (
            cap_alpha is not None and not 0 < cap_alpha < 1):
        raise ValueError("Invalid calibration alpha")
    safe_count, unsafe_count = int((~labels).sum()), int(labels.sum())
    if not safe_count or not unsafe_count:
        raise ValueError("Independent calibration needs both physical classes")
    rs = calculate_conformal_cutoff(scores.safe[~labels], alpha)
    ru = calculate_conformal_cutoff(scores.unsafe[labels], unsafe_alpha)
    if not math.isfinite(rs) or not math.isfinite(ru):
        raise ValueError("Too few independent calibration scenes for finite class cutoffs; enlarge suite")
    capped, rank = (ru, None) if cap_alpha is None else cap_unsafe_cutoff(ru, scores.unsafe[~labels], cap_alpha)
    if min(rs, capped) <= 0:
        raise ValueError("Zero cutoff: normalized joint ranking is undefined for this feature/aggregation")
    return {"r_safe": rs, "r_unsafe_uncapped": ru, "r_unsafe": capped, "cap_rank": rank,
            "alpha": alpha, "unsafe_alpha": unsafe_alpha, "cap_alpha": cap_alpha,
            "safe_n": safe_count, "unsafe_n": unsafe_count,
            "safe_acceptance_calibration": float(np.mean(scores.safe[~labels] <= rs)),
            "unsafe_acceptance_uncapped_calibration": float(np.mean(scores.unsafe[labels] <= ru)),
            "unsafe_acceptance_capped_calibration": float(np.mean(scores.unsafe[labels] <= capped))}


def run_anchor_calibration(bank: AnchorBank, cohort, output: Path, *, alpha: float,
                           unsafe_alpha: float, cap_alpha: float | None) -> dict:
    labels = np.asarray([row["label"] == "unsafe" for row in cohort.rows], dtype=bool)
    reports = {}
    for name, scores in score_anchor_banks(bank, cohort.signatures).items():
        thresholds = fit_joint_thresholds(scores, labels, alpha=alpha, unsafe_alpha=unsafe_alpha,
                                          cap_alpha=cap_alpha)
        records = [dict(scenario_id=row["scenario_id"], label=row["label"],
                        d_safe=float(scores.safe[i]), d_unsafe=float(scores.unsafe[i]),
                        **selected_ids(bank, scores, i)) for i, row in enumerate(cohort.rows)]
        publish_jsonl(output / name / "calibration_scores.jsonl", records)
        publish_record(output / name / "calibration.json", thresholds)
        reports[name] = thresholds
    publish_record(output / "calibration.json", reports)
    return reports
