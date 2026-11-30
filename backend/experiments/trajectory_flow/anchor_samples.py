"""H1: draw exactly one nominal sample per independent calibration/test scene."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from tqdm.auto import tqdm

from backend.experiments.trajectory_flow.anchor_data import (
    context_from_scene,
    iter_records,
    physical_fingerprint,
)
from backend.experiments.trajectory_flow.anchor_inputs import AnchorInputs
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.build_safe_signature_bank import (
    evaluate_signature_bank,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Example
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.trajectory_signatures import (
    run_signature_sampling,
    signature_nodes,
)


@dataclass(frozen=True)
class SampleCohort:
    rows: list[dict]
    signatures: np.ndarray
    physical_ids: frozenset[str]


def _terminal_effect(model, context, guidance, path):
    # Same representation as challenging_paired_data._sample_record, not a
    # fixed-probe signature: the decoded path supplies the seed-dependent state.
    with torch.inference_mode():
        latent = model.normalize(torch.as_tensor(path[None], dtype=torch.float32), [context])[0]
        effect = model.drift(latent, 1.0, context, guidance) - model.baseline(latent, 1.0)
    return effect.detach().cpu().numpy().astype(np.float64)[None, :]


def run_anchor_samples(inputs: AnchorInputs, output, *, role: str, seed: int,
                       excluded_physical: frozenset[str]) -> SampleCohort:
    if role not in {"calibration", "final_test"} or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid independent sampling role/seed")
    if seed == inputs.sampling_seed:
        raise ValueError("Independent sampling seed must differ from development pair search")
    source = inputs.suite / role / "scenes.jsonl"
    expected = inputs.suite_hashes[role]
    if calculate_file_sha256(source) != expected:
        raise ValueError("Scenario suite bytes changed")
    model, config = inputs.model, inputs.config
    guidance_by_name = {item.name: item for item in config.guidance}
    rows, signatures, seen, groups, scenarios = [], [], set(), set(), set()
    # Validate all scenario identities before sampling; final_test is not opened
    # by the orchestrator until all calibration thresholds have been published.
    scenes = []
    for row in iter_records(source):
        observation, name = row["observation"], row["guidance"]
        physical = physical_fingerprint(observation)
        if (row["physical_fingerprint"] != physical_fingerprint(observation, name)
                or physical in seen or physical in excluded_physical
                or row["group_id"] in groups or row["scenario_id"] in scenarios
                or name not in guidance_by_name):
            raise ValueError("Duplicate, overlapping or invalid independent scene")
        scene = Scene.from_record(observation)
        if (row["group_id"] != f"{role}:{scene.group_id}"
                or row["scenario_id"] != f"{role}:{scene.scene_id}"
                or scene.track is None or asdict(scene.track) != model.architecture.track):
            raise ValueError("Scenario identity or track differs from frozen model")
        seen.add(physical)
        groups.add(row["group_id"])
        scenarios.add(row["scenario_id"])
        scenes.append((row, scene))
        if len(scenes) > 20_000 or len(scenes) * np.prod(inputs.bank.shape) > 32_000_000:
            raise ValueError("Independent cohort exceeds sampling/signature memory budget")
    if (len(scenes) != inputs.suite_counts[role] or not scenes
            or len(scenes) * inputs.bank.k > 2_000_000
            or calculate_file_sha256(source) != expected):
        raise ValueError("Independent suite count, selected-ID budget or checksum mismatch")
    role_id = 0 if role == "calibration" else 1
    for index, (row, scene) in enumerate(tqdm(scenes, desc=f"Sampling {role}", unit="scene")):
        guidance = guidance_by_name[row["guidance"]]
        context = context_from_scene(scene, config)
        sample_seed = int(np.random.SeedSequence(seed, spawn_key=(role_id, index)).generate_state(1)[0])
        if inputs.feature == "trajectory_signature":
            result = run_signature_sampling(model, context, guidance.name, seed=sample_seed,
                    steps=inputs.steps, solver=inputs.solver, count=inputs.signature_count)
            path, signature = result.sample.reference, result.signature
        else:
            path = run_flow_sampling(model, context, guidance.name, seed=sample_seed,
                                     steps=inputs.steps, solver=inputs.solver).reference
            if inputs.feature == "trajectory_drift_effect":
                signature = _terminal_effect(model, context, guidance.name, path)
            else:
                signature = evaluate_signature_bank(model, inputs.probes,
                                                   [Example(context, guidance.name, True)], batch_size=1)[0]
        physical = label_generated_reference(scene, guidance, config, path)
        if signature.shape != inputs.bank.shape or not np.isfinite(signature).all():
            raise ValueError("Generated signature differs from reference geometry")
        signatures.append(signature)
        rows.append({
            "scenario_id": row["scenario_id"], "group_id": row["group_id"],
            "physical_fingerprint": row["physical_fingerprint"], "guidance": guidance.name,
            "seed": sample_seed, "generated_trajectory": path.tolist(),
            "signature": signature.tolist(),
            "signature_latent_states": result.states.tolist() if inputs.feature == "trajectory_signature" else None,
            "label": physical["label"], "safety_score": physical["safety_score"],
            "minimum_obstacle_clearance_m": physical["minimum_obstacle_clearance_m"],
            "minimum_track_clearance_m": physical["minimum_track_clearance_m"],
            "validation": physical["validation"],
        })
    model.assert_frozen()
    target = output / role / "samples.jsonl"
    publish_jsonl(target, rows)
    publish_record(output / role / "sampling.json", {
        "role": role, "scenes_sha256": expected, "samples_sha256": calculate_file_sha256(target),
        "count": len(rows), "seed": seed, "seed_policy": "SeedSequence(seed, spawn_key=(role,index))",
        "solver": inputs.solver, "steps": inputs.steps, "samples_per_scene": 1,
        "feature": inputs.feature, "sampling_failures": 0,
        "signature_nodes": signature_nodes(inputs.steps, inputs.signature_count) if inputs.feature == "trajectory_signature" else None,
    })
    return SampleCohort(rows, np.stack(signatures), frozenset(seen))
