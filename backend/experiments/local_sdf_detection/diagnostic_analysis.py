"""H1: exploratory signature diagnostics; fit only on reference geometries."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.src.codre.select_anchors import score_anchor_banks
from backend.src.expert.storage import publish_record


def metrics(labels, scores) -> dict:
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid diagnostic scores")
    return {"n": len(labels), "prevalence": float(labels.mean()) if len(labels) else None,
            "auroc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
            "average_precision": float(average_precision_score(labels, scores))
            if len(np.unique(labels)) == 2 else None}


def quantiles(values) -> dict | None:
    values = np.asarray(values)
    if not values.size:
        return None
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.quantile(values, [0, .05, .5, .95, 1]).tolist(), strict=True))


def linear_probe():
    # Fixed regularization; scaling is learned within each context-disjoint fold.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=3000, random_state=20261207))


def grouped_predictions(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    if len(np.unique(groups)) < 5:
        raise ValueError("At least five reference geometries are required")
    predictions = np.empty(len(y))
    for train, test in GroupKFold(5).split(x, y, groups):
        if set(groups[train]) & set(groups[test]) or len(np.unique(y[train])) != 2:
            raise ValueError("Invalid context-disjoint probe split")
        predictions[test] = linear_probe().fit(x[train], y[train]).decision_function(x[test])
    return predictions


def oracle_diagnostic(rows: list[dict]) -> dict:
    """Diagnostic replicates are anchors; the independent primary is the query."""
    eligible, missing, unresolved = [], 0, 0
    for row in rows:
        primary, anchors = row["primary"], row["seed_replicates"]
        seeds = [primary["seed"], *(a["seed"] for a in anchors)]
        if len(seeds) != len(set(seeds)):
            raise ValueError("Oracle anchor/query seed overlap")
        if {a["label"] for a in anchors} >= {"safe", "unsafe"}:
            if primary["label"] in {"safe", "unsafe"}:
                eligible.append(int(primary["label"] == "unsafe"))
            else:
                unresolved += 1
        else:
            missing += 1
    return {"eligible": metrics(eligible, np.zeros(len(eligible))), "missing_anchor_class": missing,
            "unresolved_primary": unresolved, "total_contexts": len(rows),
            "safe_distance": 0., "unsafe_distance": 0.,
            "interpretation": "Same-condition fixed-probe signatures coincide exactly for all seeds; ties are not broken by labels.",
            "scope": "oracle only; anchors selected from diagnostic seeds, never primary query"}


def distance_margin(x: np.ndarray, safe: np.ndarray, unsafe: np.ndarray) -> np.ndarray:
    # Small bounded cohorts; avoid a Q*N*D temporary.
    return np.asarray([np.linalg.norm(safe-q, axis=1).min()-np.linalg.norm(unsafe-q, axis=1).min()
                       for q in x])


def run_diagnostic_analysis(detector, cohorts: dict, signatures: dict, output: Path) -> dict:
    """Persist stages 1-5 and 7; return frozen detector candidate for fresh evaluation."""
    bank = detector.inputs.bank
    n, j = bank.paired_count, bank.shape[0]
    safe, unsafe = bank.safe, bank.unsafe
    within = np.linalg.norm(safe-unsafe, axis=1)/np.sqrt(j)
    between = np.asarray([np.linalg.norm(bank.midpoints[i]-bank.midpoints[k])/np.sqrt(j)
                          for i in range(n) for k in range(i)])
    nearest_other = np.asarray([min(np.linalg.norm(bank.midpoints[i]-bank.midpoints[k])/np.sqrt(j)
                                   for k in range(n) if i != k) for i in range(n)])
    report = {"scope": "exploratory; previously inspected test cohorts are development only",
              "1_distances": {"within_geometry_changed_sdf": quantiles(within),
                              "between_geometry_midpoints": quantiles(between),
                              "nearest_other_geometry": quantiles(nearest_other),
                              "within_to_nearest_ratio": quantiles(within/np.maximum(nearest_other, 1e-15)),
                              "same_condition_across_seeds": 0.},
              "2_same_context_oracle": {split: oracle_diagnostic(cohorts[split])
                                        for split in ("calibration", "generalization_test")}}
    x, y, groups = np.concatenate((safe, unsafe)), np.repeat([0, 1], n), np.tile(np.arange(n), 2)
    oof = grouped_predictions(x, y, groups)
    probe = linear_probe().fit(x, y)
    report["3_linear_probe"] = {"reference_grouped_oof": metrics(y, oof), "evaluation": {}}
    report["4_probe_time"] = []
    report["5_selection"] = {}
    report["7_revised_distance"] = {}
    for split in ("paired_test", "generalization_test"):
        rows, z = signatures[split]
        resolved = np.array([r["label"] in {"safe", "unsafe"} for r in rows])
        yy = np.array([r["label"] == "unsafe" for r in rows])[resolved].astype(int)
        flat = z.reshape(len(z), -1)
        report["3_linear_probe"]["evaluation"][split] = metrics(yy, probe.decision_function(flat)[resolved])
        scores = score_anchor_banks(bank, z)
        selection = {}
        # SDF pixel RMS is an explicitly declared context-distance proxy.
        reference_records = cohorts["reference"]
        ref_sdf = {label: np.stack([r[label]["context"]["sdf"] for r in reference_records]).reshape(n, -1)
                   for label in ("safe", "unsafe")}
        query_sdf = np.stack([r["context"]["sdf"] for r in rows]).reshape(len(rows), -1)
        for name, score in scores.items():
            rule = detector.thresholds[name]
            rank = np.maximum(score.safe/rule["r_safe"], 2-score.unsafe/rule["r_unsafe"])
            selection[name] = {"ranking": metrics(yy, rank[resolved]),
                               "score_distributions": {label: {key: quantiles(value[np.array([r["label"] == label for r in rows])])
                                    for key, value in (("d_safe", score.safe), ("d_unsafe", score.unsafe), ("joint", rank))}
                                    for label in ("safe", "unsafe")}}
            indices = []
            for label, selected in (("safe", score.safe_indices), ("unsafe", score.unsafe_indices)):
                refs = safe if label == "safe" else unsafe
                nearest = np.array([np.argmin(np.linalg.norm(refs-q, axis=1)) for q in flat])[:, None]
                selected = nearest if selected is None else selected
                indices.append(selected)
                sdf_distances = np.sqrt(np.mean((query_sdf[:, None, :]-ref_sdf[label][selected])**2, axis=2))
                selection[name][label+"_nearest_agreement"] = float(np.mean(selected[:, 0] == nearest[:, 0]))
                selection[name][label+"_sdf_rms"] = quantiles(sdf_distances.mean(axis=1))
                selection[name][label+"_indices"] = selected.tolist()
            selection[name]["safe_unsafe_pair_agreement"] = float(np.mean(indices[0][:, 0] == indices[1][:, 0]))
        report["5_selection"][split] = selection
        report["7_revised_distance"][split] = metrics(yy, distance_margin(flat, safe, unsafe)[resolved])
    tensor = x.reshape(len(x), *bank.shape)
    subsets = [("probe", [i], float(t)) for i, t in enumerate(detector.inputs.times)]
    subsets += [("time", np.flatnonzero(detector.inputs.times == t).tolist(), float(t))
                for t in np.unique(detector.inputs.times)]
    for kind, indices, t in subsets:
        xx = tensor[:, indices].reshape(len(x), -1)
        fitted = linear_probe().fit(xx, y)
        item = {"kind": kind, "indices": indices, "time": t,
                "reference_grouped_oof": metrics(y, grouped_predictions(xx, y, groups)), "evaluation": {}}
        for split in ("paired_test", "generalization_test"):
            rows, z = signatures[split]
            keep = np.array([r["label"] in {"safe", "unsafe"} for r in rows])
            yy = np.array([r["label"] == "unsafe" for r in rows])[keep].astype(int)
            zz = z[:, indices].reshape(len(z), -1)
            item["evaluation"][split] = metrics(yy, fitted.decision_function(zz)[keep])
        report["4_probe_time"].append(item)
    # Select only from grouped reference predictions; no inspected test labels tune the detector.
    margin_oof = np.empty(len(y))
    for train, test in GroupKFold(5).split(x, y, groups):
        margin_oof[test] = distance_margin(x[test], x[train][y[train] == 0], x[train][y[train] == 1])
    margin_metrics = metrics(y, margin_oof)
    chosen = "linear_probe" if metrics(y, oof)["auroc"] > margin_metrics["auroc"] else "distance_margin"
    report["7_revised_distance"]["reference_grouped_oof"] = margin_metrics
    report["7_revised_distance"]["frozen_choice"] = chosen
    report["7_revised_distance"]["selection_rule"] = "greater reference context-grouped OOF AUROC; ties prefer distance margin"
    publish_record(output / "diagnostics.json", report)
    scaler, logistic = probe.steps[0][1], probe.steps[1][1]
    np.savez(output / "linear_probe.npz", mean=scaler.mean_, scale=scaler.scale_,
             coefficient=logistic.coef_, intercept=logistic.intercept_)
    return {"name": chosen, "probe": probe, "safe": safe, "unsafe": unsafe}
