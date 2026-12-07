"""H1: validate frozen inputs and extract signatures without fitting on query data."""

import json
from pathlib import Path

import numpy as np
import torch

from backend.experiments.local_sdf_repair.load_detector import run_load_detector
from backend.experiments.local_sdf_safety.read_safety_dataset import (
    iter_cohort,
    read_metadata,
    run_dataset_audit,
)
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.storage import publish_record
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_scene_manifest,
)
from backend.src.trajectory_flow.train import load_flow_checkpoint


def run_diagnostic_inputs(args):
    """All original model/data/detector artifacts are read-only; output must be fresh."""
    for source in (args.dataset, args.detection, args.training_dataset, args.checkpoint):
        source, output = source.resolve(), args.output.resolve()
        if source == output or source in output.parents or output in source.parents:
            raise ValueError("Diagnostic output must be separate from inputs")
    if args.output.exists() or not 1 <= args.threads <= 32:
        raise ValueError("Require fresh output and bounded threads")
    metadata, config = read_metadata(args.dataset)
    nominal, nominal_config = read_local_metadata(args.training_dataset)
    identity = metadata["model"]
    if (config != nominal_config or identity["weights_sha256"] != args.sha256
            or identity["nominal_metadata_sha256"] != calculate_file_sha256(args.training_dataset / "metadata.json")
            or identity["nominal_manifest_sha256"] != nominal["manifest_sha256"]
            or identity["checkpoint_metadata_sha256"] != calculate_file_sha256(args.checkpoint / "metadata.json")):
        raise ValueError("Frozen input identity mismatch")
    torch.set_num_threads(args.threads)
    model = load_flow_checkpoint(args.checkpoint, expected_sha256=args.sha256, device="cpu")
    detector = run_load_detector(args.detection, args.dataset, metadata, config, model)
    forbidden = {r["geometry_id"] for r in read_scene_manifest(args.training_dataset, config)}
    counts = run_dataset_audit(args.dataset, forbidden)
    cohorts = {split: list(iter_cohort(args.dataset, split)) for split in counts}
    if sum(counts.values()) > 2000:
        raise ValueError("Diagnostic cohort budget is 2000 geometries")
    args.output.mkdir(parents=True, exist_ok=False)
    publish_record(args.output / "status.json", {"status": "running", "stage": "signature extraction"})
    publish_record(args.output / "experiment.json", {
        "schema": "local-sdf-priority-diagnostics-v1", "dataset_id": metadata["dataset_id"],
        "detector": detector.receipt, "model": identity,
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "audit": counts, "torch": str(torch.__version__), "numpy": np.__version__,
        "development": "all existing cohorts are exploratory; reference only for probe fitting",
        "oracle": "diagnostic replicate seeds as anchors; primary seed as query; no self-match",
        "steering": "all scorable primaries at fixed strengths 0,.25,.5,.75,1; no signature gate",
        "policy_selection": "max feasible-safe minus collision count on exploratory generalization; ties lowest strength",
        "fresh_policy": "freeze detector and strength before generating new calibration/test geometries",
    })
    signatures = {}
    for split in ("paired_test", "generalization_test"):
        rows, values = [], []
        for row in cohorts[split]:
            entries = ([row[label] for label in ("safe", "unsafe")] if split == "paired_test"
                       else [{"context": row["context"], "generation": row["primary"]}])
            for entry in entries:
                if entry["context"]["sdf"] is None:
                    continue
                rows.append(dict(context=entry["context"], **entry["generation"]))
                values.append(detector.inputs.signature(entry["context"]))
        signatures[split] = rows, np.stack(values)
        np.savez(args.output / (split+"_signatures.npz"), signatures=signatures[split][1],
                 scene_ids=np.asarray([r["scene_id"] for r in rows]),
                 labels=np.asarray([r["label"] for r in rows]))
        print(f"Extracted {len(rows)} {split} signatures", flush=True)
    forbidden.update(json.loads((args.dataset / "geometry_ids.json").read_text()))
    return detector, cohorts, signatures, SafetySettings(**metadata["settings"]), forbidden
