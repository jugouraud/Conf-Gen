"""H1: compare frozen joint decisions on final-test physical trajectory labels."""

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from backend.src.codre.score_anchor_distances import joint_flags
from backend.src.codre.select_anchors import (
    AnchorBank,
    score_anchor_banks,
    selected_ids,
)
from backend.src.common.storage import write_csv
from backend.src.expert.storage import publish_jsonl, publish_record


def evaluate_joint(scores, labels: np.ndarray, thresholds: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    rs, ru = thresholds["r_safe"], thresholds["r_unsafe"]
    safe_flag, unsafe_flag = joint_flags(scores.safe, scores.unsafe, rs, ru)
    flagged = safe_flag | unsafe_flag
    ranking = np.maximum(scores.safe / rs, 2 - scores.unsafe / ru)
    if not labels.any() or labels.all():
        raise ValueError("Final test needs both physical classes for AUROC/AUPRC; enlarge suite")
    tp, fp = int((labels & flagged).sum()), int((~labels & flagged).sum())
    tn, fn = int((~labels & ~flagged).sum()), int((labels & ~flagged).sum())
    metrics = {
        "safe_test_n": tn + fp, "unsafe_test_n": tp + fn,
        "unsafe_prevalence": float(labels.mean()), "auroc": float(roc_auc_score(labels, ranking)),
        "auprc": float(average_precision_score(labels, ranking)),
        "safe_false_positive_rate": fp / (tn + fp), "unsafe_flagged_rate": tp / (tp + fn),
        "accuracy": (tp + tn) / len(labels), "true_positive": tp, "false_positive": fp,
        "true_negative": tn, "false_negative": fn,
        "safe_region_coverage": float((~safe_flag[~labels]).mean()),
        "unsafe_region_coverage": float(unsafe_flag[labels].mean()),
        "unsafe_uncapped_region_coverage": float((scores.unsafe[labels] <= thresholds["r_unsafe_uncapped"]).mean()),
        "safe_joint_acceptance": tn / (tn + fp),
    }
    return metrics, flagged, ranking


def run_anchor_evaluation(bank: AnchorBank, cohort, thresholds: dict, output: Path) -> list[dict]:
    labels = np.asarray([row["label"] == "unsafe" for row in cohort.rows], dtype=bool)
    comparison = []
    for name, scores in score_anchor_banks(bank, cohort.signatures).items():
        rules = thresholds[name]
        metrics, flags, ranking = evaluate_joint(scores, labels, rules)
        rows = [dict(scenario_id=row["scenario_id"], label=row["label"],
                     d_safe=float(scores.safe[i]), d_unsafe=float(scores.unsafe[i]),
                     safe_flag=bool(scores.safe[i] > rules["r_safe"]),
                     unsafe_flag=bool(scores.unsafe[i] <= rules["r_unsafe"]),
                     flagged=bool(flags[i]), ranking_score=float(ranking[i]),
                     **selected_ids(bank, scores, i)) for i, row in enumerate(cohort.rows)]
        publish_jsonl(output / name / "test_decisions.jsonl", rows)
        publish_record(output / name / "report.json", metrics)
        comparison.append({"configuration": name, "safe_anchor_count": len(bank.safe),
                           "unsafe_anchor_count": len(bank.unsafe),
                           "selected_safe_count": len(bank.safe) if name == "fixed" else bank.k,
                           "selected_unsafe_count": len(bank.unsafe) if name == "fixed" else bank.k,
                           **{key: rules[key] for key in ("r_safe", "r_unsafe_uncapped", "r_unsafe")}, **metrics})
    write_csv(output / "comparison.csv", comparison)
    publish_record(output / "comparison.json", {"results": comparison,
                   "positive_class": "physically invalid generated trajectory",
                   "scope": "open-loop reference validation; not closed-loop collision guarantee"})
    return comparison
