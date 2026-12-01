"""H1: qualify same-seed guidance contrasts using development scenes only."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from backend.experiments.trajectory_flow.anchor_data import context_from_scene, iter_records
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Context
from backend.src.expert.scenes import Scene
from backend.src.trajectory_flow.sample import run_flow_sampling


@dataclass(frozen=True)
class GuidanceContrast:
    context: Context
    guidance: str
    seed: int


def run_common_state_bank(inputs, pairs: Path, reference: dict) -> dict[str, GuidanceContrast]:
    """Keep guided-safe/nominal-unsafe contrasts under one physical validator.

    The original safe member supplies the seed and guidance. Its saved path
    was already replay-verified by the frozen input stage. The original failed
    member is NOT a counterfactual; its ID is retained only for retrieval.
    """
    source = pairs / "pairs.jsonl"
    if calculate_file_sha256(source) != reference["pairs_sha256"]:
        raise ValueError("Reference pair file changed")
    config, model, bank = inputs.config, inputs.model, inputs.bank
    guidance = {g.name: g for g in config.guidance}
    if "nominal" not in guidance or "nominal" not in model.guidance:
        raise ValueError("Common-state contrasts require frozen nominal guidance")
    nominal = guidance["nominal"]
    if nominal.side != 0:
        raise ValueError("Nominal validator must not require a passing side")
    contrasts = {}
    ids = zip(bank.safe_ids[:bank.paired_count], bank.unsafe_ids, strict=True)
    rows = zip(iter_records(source), ids, strict=True)
    for row, (safe_id, unsafe_id) in tqdm(rows, total=bank.paired_count,
                                        desc="Qualifying same-seed contrasts", unit="pair"):
        member = row["valid"]
        name, seed = row["guidance"]["name"], member["seed"]
        if (member["sample_id"] != safe_id or row["failed"]["sample_id"] != unsafe_id
                or member["label"] != "safe" or member["validation"]["valid"] is not True
                or type(seed) is not int or not 0 <= seed < 2**32
                or name not in guidance or name not in model.guidance):
            raise ValueError("Development contrast does not match frozen pair")
        if name == "nominal":
            continue
        scene = Scene.from_record(row["observation"])
        safe_path = np.asarray(member["generated_trajectory"], dtype=np.float64)
        if label_generated_reference(scene, nominal, config, safe_path)["label"] != "safe":
            continue
        context = context_from_scene(scene, config)
        alternative = run_flow_sampling(model, context, "nominal", seed=seed,
                                        steps=inputs.steps, solver=inputs.solver).reference
        if label_generated_reference(scene, nominal, config, alternative)["label"] == "unsafe":
            contrasts[safe_id] = GuidanceContrast(context, name, seed)
    if calculate_file_sha256(source) != reference["pairs_sha256"]:
        raise ValueError("Reference pair file changed while qualifying contrasts")
    model.assert_frozen()
    return contrasts
