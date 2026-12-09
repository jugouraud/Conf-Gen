"""H1: apply frozen thresholds and report each test cohort separately."""

from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score

from backend.src.codre.score_anchor_distances import joint_flags
from backend.src.expert.storage import publish_jsonl, publish_record


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def run_detection_evaluation(scores: dict[str, list[dict]], thresholds: dict,
                             output: Path, *, split: str) -> list[dict]:
    """Unresolved outcomes stay in decision files but not binary metrics."""
    reports = []
    for name, rows in scores.items():
        rules = thresholds[name]
        rs, ru = rules["r_safe"], rules["r_unsafe"]
        decisions = []
        for row in rows:
            if row["d_safe"] is None:
                flags = dict(safe_flag=None, unsafe_flag=None, flagged=None, ranking_score=None)
            else:
                ds, du = row["d_safe"], row["d_unsafe"]
                if ru is None:
                    if du is not None:
                        raise ValueError("Safe-only rule received unsafe score")
                    safe_flag, unsafe_flag, ranking = ds > rs, False, ds / rs
                else:
                    safe_flag, unsafe_flag = joint_flags(ds, du, rs, ru)
                    ranking = max(ds / rs, 2 - du / ru)
                flags = dict(safe_flag=bool(safe_flag), unsafe_flag=bool(unsafe_flag),
                             flagged=bool(safe_flag or unsafe_flag), ranking_score=ranking)
            decisions.append(dict(row, **flags))
        safe = [r for r in decisions if r["label"] == "safe"]
        unsafe = [r for r in decisions if r["label"] == "unsafe"]
        if any(r["flagged"] is None for r in safe + unsafe):
            raise ValueError("Resolved test outcome missing a score")
        fp, tp = sum(r["flagged"] for r in safe), sum(r["flagged"] for r in unsafe)
        tn, fn = len(safe) - fp, len(unsafe) - tp
        ranking = [r["ranking_score"] for r in safe + unsafe]
        labels = [0] * len(safe) + [1] * len(unsafe)
        both = bool(safe and unsafe)
        report = {"split": split, "configuration": name, "r_safe": rs, "r_unsafe": ru,
                  "total_n": len(rows), "safe_test_n": len(safe), "unsafe_test_n": len(unsafe),
                  "indeterminate_n": sum(r["label"] == "indeterminate" for r in rows),
                  "unavailable_n": sum(r["label"] == "unavailable" for r in rows),
                  "unscorable_n": sum(r["flagged"] is None for r in decisions),
                  "dynamic_failure_n": sum(not r["dynamic_feasible"] for r in rows),
                  "dynamic_failure_flagged_n": sum(not r["dynamic_feasible"] and r["flagged"] is True for r in decisions),
                  "unsafe_prevalence": _ratio(len(unsafe), len(safe) + len(unsafe)),
                  "auroc": float(roc_auc_score(labels, ranking)) if both else None,
                  "auprc": float(average_precision_score(labels, ranking)) if both else None,
                  "safe_false_positive_rate": _ratio(fp, len(safe)),
                  "unsafe_flagged_rate": _ratio(tp, len(unsafe)),
                  "accuracy": _ratio(tp + tn, len(safe) + len(unsafe)),
                  "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn,
                  "safe_region_coverage": _ratio(sum(not r["safe_flag"] for r in safe), len(safe)),
                  "unsafe_region_coverage": (None if ru is None else
                                             _ratio(sum(r["unsafe_flag"] for r in unsafe), len(unsafe))),
                  "safe_joint_acceptance": _ratio(tn, len(safe))}
        publish_jsonl(output / name / f"{split}_decisions.jsonl", decisions)
        publish_record(output / name / f"{split}_report.json", report)
        reports.append(report)
    return reports
