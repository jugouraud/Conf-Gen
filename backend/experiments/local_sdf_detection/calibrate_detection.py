"""H1: freeze independent class-wise conformal thresholds."""

import math
from pathlib import Path

import numpy as np

from backend.src.codre.calibrate_thresholds import calculate_conformal_cutoff
from backend.src.expert.storage import publish_jsonl, publish_record


def run_detection_calibration(scores: dict[str, list[dict]], output: Path, *,
                              alpha: float, unsafe_alpha: float,
                              safe_only: bool = False) -> dict:
    """Keep legacy finite, positive cutoff policy; never silently adjust alpha."""
    reports = {}
    for name, rows in scores.items():
        publish_jsonl(output / name / "calibration_scores.jsonl", rows)
        safe = np.asarray([r["d_safe"] for r in rows if r["label"] == "safe"], dtype=float)
        unsafe_rows = [r for r in rows if r["label"] == "unsafe"]
        unsafe = np.asarray([r["d_unsafe"] for r in unsafe_rows], dtype=float)
        if not len(safe) or (not safe_only and not len(unsafe)):
            raise ValueError(f"Calibration needs both resolved classes: safe={len(safe)}, unsafe={len(unsafe)}")
        if safe_only and any(r["d_unsafe"] is not None for r in rows):
            raise ValueError("Safe-only calibration cannot use unsafe scores")
        rs = calculate_conformal_cutoff(safe, alpha)
        ru = None if safe_only else calculate_conformal_cutoff(unsafe, unsafe_alpha)
        if not (math.isfinite(rs) and rs > 0 and (safe_only or (math.isfinite(ru) and ru > 0))):
            raise ValueError(f"{name}: finite positive class cutoffs required for normalized ranking; "
                             f"safe_n={len(safe)}, unsafe_n={len(unsafe)}, r_safe={rs}, r_unsafe={ru}. "
                             "Increase independent calibration size if the rank is unavailable; "
                             "do not silently relax alpha or replace a zero cutoff.")
        report = {"r_safe": rs, "r_unsafe": ru, "alpha": alpha, "unsafe_alpha": unsafe_alpha,
                  "safe_n": len(safe), "unsafe_n": len(unsafe),
                  "unresolved_n": len(rows) - len(safe) - len(unsafe),
                  "dynamic_failure_n": sum(not r["dynamic_feasible"] for r in rows),
                  "safe_region_coverage_calibration": float(np.mean(safe <= rs)),
                  "unsafe_region_coverage_calibration": (None if safe_only else float(np.mean(unsafe <= ru)))}
        reports[name] = report
    publish_record(output / "calibration.json", reports)
    return reports
