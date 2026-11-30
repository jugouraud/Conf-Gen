"""H1: load safe reference field providers and select the nearest compatible one."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.experiments.trajectory_flow.anchor_data import iter_records
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.storage import read_record
from backend.src.trajectory_flow.adaptive_anchors import AnchorBank, ClassScores


@dataclass(frozen=True)
class SafeAnchorRecord:
    sample_id: str
    observation: dict
    guidance: str
    seed: int
    path: np.ndarray


def _record(observation, guidance, member):
    path = np.asarray(member["generated_trajectory"], dtype=np.float64)
    seed = member["seed"]
    if (member["label"] != "safe" or member["validation"]["valid"] is not True
            or type(seed) is not int or not 0 <= seed < 2**32
            or path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all()):
        raise ValueError("Invalid safe anchor provider")
    return SafeAnchorRecord(member["sample_id"], observation, guidance, seed, path)


def load_safe_providers(pairs: Path, nominal_safe: Path | None,
                        reference: dict, bank: AnchorBank) -> dict[str, SafeAnchorRecord]:
    """Read only safe members of already validated development artifacts."""
    source = pairs / "pairs.jsonl"
    if calculate_file_sha256(source) != reference["pairs_sha256"]:
        raise ValueError("Reference pair file changed")
    providers = {}
    for row in iter_records(source):
        item = _record(row["observation"], row["guidance"]["name"], row["valid"])
        if item.sample_id in providers:
            raise ValueError("Duplicate safe anchor")
        providers[item.sample_id] = item
    if calculate_file_sha256(source) != reference["pairs_sha256"]:
        raise ValueError("Reference pair file changed while loading")
    if nominal_safe is not None:
        if (calculate_file_sha256(nominal_safe / "summary.json") != reference["nominal_safe_summary_sha256"]
                or calculate_file_sha256(nominal_safe / "plan.json") != reference["nominal_safe_plan_sha256"]):
            raise ValueError("Nominal safe reference receipts changed")
        summary = read_record(nominal_safe / "summary.json")
        # The input stage has already checked all batch receipts and hashes.
        # Match only exact safe IDs in the frozen bank; reject extras/duplicates.
        for index in range(summary["batch_count"]):
            batch = nominal_safe / "batches" / f"batch-{index:05d}"
            samples = batch / "samples.jsonl"
            receipt = read_record(batch / "summary.json")
            if (receipt["plan_sha256"] != reference["nominal_safe_plan_sha256"]
                    or calculate_file_sha256(samples) != receipt["samples_sha256"]):
                raise ValueError("Nominal safe batch changed")
            for row in iter_records(samples):
                item = _record(row["observation"], row["guidance"], row)
                if item.sample_id in providers:
                    raise ValueError("Duplicate nominal safe anchor")
                providers[item.sample_id] = item
            if calculate_file_sha256(samples) != receipt["samples_sha256"]:
                raise ValueError("Nominal safe batch changed while reading")
    if tuple(providers) != bank.safe_ids:
        raise ValueError("Safe field providers do not match frozen bank order")
    return providers


def run_mixed_anchor_selection(bank: AnchorBank, scores: ClassScores, signature: np.ndarray,
                               providers: dict[str, SafeAnchorRecord], observation: dict,
                               guidance: str) -> SafeAnchorRecord | None:
    """Equation (12): nearest in original RMS space, within retrieved safe bank.

    Require the same track, guidance, and number of obstacles. No query label,
    clearance, or final-test outcome participates in ranking or tie-breaking.
    """
    indices = (range(len(bank.safe)) if scores.safe_indices is None
               else sorted(int(i) for i in scores.safe_indices[0]))
    compatible = []
    for index in indices:
        item = providers[bank.safe_ids[index]]
        if (item.guidance == guidance and item.observation.get("track") == observation.get("track")
                and len(item.observation["obstacles"]) == len(observation["obstacles"])):
            compatible.append(index)
    if not compatible:
        return None
    distances = np.linalg.norm(bank.safe[compatible] - signature.ravel(), axis=1)
    return providers[bank.safe_ids[compatible[int(np.argmin(distances))]]]
