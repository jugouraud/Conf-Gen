"""H1: same-seed geometry-selected drift mixing and independent validation."""

import numpy as np

from backend.experiments.trajectory_flow.anchor_data import context_from_scene
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.geometric_detection import accepted
from backend.experiments.trajectory_flow.geometric_scenes import scene_support
from backend.src.expert.scenes import Scene
from backend.src.trajectory_flow.geometric_steering import run_geometric_steering
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling


def run_geometric_repair(config, model, bank, item, original, indices, cutoff, *, sampling, intervals):
    """Choose nearest geometric safe member; no final-test label selects the anchor.

    Physical feasibility is an explicit allowed context-aware release condition.
    Repaired signature acceptance is diagnostic, not a conformal guarantee.
    """
    scene = Scene.from_record(item.observation)
    context = context_from_scene(scene, config)
    guidance = next(g for g in config.guidance if g.name == item.guidance)
    anchor = bank.rows[int(indices[0])]
    anchor_scene = Scene.from_record(anchor["observation"])
    anchor_context = context_from_scene(anchor_scene, config)
    anchor_support = scene_support(anchor_scene, config, model)
    member = anchor["members"]["safe"]
    replay = run_signature_sampling(model, anchor_context, anchor["guidance"],
                                    seed=member["seed"], **sampling)
    if (not np.allclose(replay.states[0], member["initial"], rtol=0, atol=1e-6)
            or not np.allclose(replay.states[-1], member["terminal"], rtol=0, atol=1e-6)
            or not np.allclose(replay.sample.reference, member["trajectory"], rtol=0, atol=1e-6)
            or label_generated_reference(anchor_scene, guidance, config, replay.sample.reference)["label"] != "safe"):
        raise ValueError("Safe anchor replay differs")
    rotation = anchor_support.frame @ item.support.frame.T
    scale = model.target_scale.detach().cpu().numpy()
    sweep, chosen = [], None
    for strength in np.linspace(0, 1, intervals + 1):
        trace = run_geometric_steering(model, context, item.guidance, anchor_context,
                anchor["guidance"], replay.states[0], rotation, seed=original["seed"],
                strength=float(strength), **sampling)
        if strength == 0 and not np.allclose(trace.sample.reference, original["trajectory"], rtol=0, atol=1e-6):
            raise ValueError("Original replay differs")
        physical = label_generated_reference(scene, guidance, config, trace.sample.reference)
        ds, du, _ = bank.score(item.support, item.guidance, item.support.signature(trace.signature, scale))
        candidate = {"strength": float(strength), "trajectory": trace.sample.reference.tolist(),
                     "d_safe": ds, "d_unsafe": du, "signature_accepted": accepted(ds, du, cutoff), **physical}
        sweep.append(candidate)
        if chosen is None and physical["label"] == "safe":
            chosen = candidate
    return {"anchor_fingerprint": anchor["fingerprint"], "sweep": sweep, "selected": chosen,
            "status": "physically_validated" if chosen is not None else "repair_infeasible"}
