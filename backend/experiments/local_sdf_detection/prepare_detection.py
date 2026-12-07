"""H1: freeze unconditional probes and paired reference signatures."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort, restore_condition
from backend.src.codre.evaluate_signatures import evaluate_probe_response
from backend.src.codre.select_anchors import AnchorBank, build_anchor_bank


@dataclass(frozen=True)
class DetectionInputs:
    bank: AnchorBank
    states: np.ndarray
    times: np.ndarray
    model: object
    config: object

    def signature(self, record: dict) -> np.ndarray:
        return probe_signature(self.model, restore_condition(record, self.config), self.states, self.times)


def probe_signature(model, context, states: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Use exactly the same full latent state/time for both field calls."""
    device = model.target_mean.device

    def tensor(x):
        return torch.as_tensor(x, dtype=model.target_mean.dtype, device=device)

    with torch.inference_mode():
        return evaluate_probe_response(
            states, times,
            lambda x, t: model.drift(tensor(x), t, context, "nominal").cpu().numpy(),
            lambda x, t: model.baseline(tensor(x), t).cpu().numpy(),
        )


def unconditional_probes(model, contexts, *, seed: int, per_path: int, steps: int,
                         solver: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference endpoints only; roll out independent noise using NULL drift.

    Probe times are solver-grid times in [0,1), in path-major order. There is
    no conditional generation or query-dependent probe selection.
    """
    if not 1 <= per_path <= steps or solver not in {"euler", "heun"} or not contexts:
        raise ValueError("Invalid unconditional probe grid")
    indices = set(np.arange(per_path) * steps // per_path)
    last_index = max(indices)
    rng = np.random.default_rng(seed)
    seeds = rng.choice(2**32, size=len(contexts), replace=False)
    states, times = [], []
    model.assert_frozen()
    with torch.inference_mode():
        for context, path_seed in zip(contexts, seeds, strict=True):
            x = model.initialize(context, np.random.default_rng(int(path_seed)), None)
            for i in range(steps):
                t = i / steps
                if i in indices:
                    states.append(x.detach().cpu().numpy().copy())
                    times.append(t)
                if i == last_index:
                    break
                first = model.baseline(x, t)
                if solver == "heun":
                    second = model.baseline(x + first / steps, (i + 1) / steps)
                    x = x + (first + second) / (2 * steps)
                else:
                    x = x + first / steps
                if not bool(torch.isfinite(x).all()):
                    raise ValueError("Nonfinite unconditional probe rollout")
    states, times = np.stack(states), np.asarray(times, dtype=np.float64)
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite unconditional probes")
    states.setflags(write=False)
    times.setflags(write=False)
    return states, times, seeds


def run_prepare_detection(root: Path, metadata: dict, config, model, output: Path, *,
                          seed: int, probe_paths: int, probes_per_path: int, k: int,
                          method: str, rcond: float) -> DetectionInputs:
    """Fit only the complete matched reference split; serialize exact inputs."""
    count = metadata["statistics"]["reference"]["completed"]
    settings = metadata["settings"]
    if (not 1 <= probe_paths <= count or not 1 <= k <= count
            or not 1 <= probes_per_path <= settings["steps"]
            or probe_paths * probes_per_path * model.codec.dimension > 2048):
        raise ValueError("Reference count, K or probe budget invalid (J*D must be <=2048)")
    pairs = []
    for row in iter_cohort(root, "reference"):
        if len(pairs) >= count:
            raise ValueError("Too many reference rows")
        safe, unsafe = row["safe"], row["unsafe"]
        for entry, label in ((safe, "safe"), (unsafe, "unsafe")):
            generation = entry["generation"]
            if (generation["label"] != label or not generation["dynamic_feasible"]
                    or generation["scene_id"] != entry["context"]["scene_id"]
                    or entry["context"]["geometry_id"] != row["geometry_id"]):
                raise ValueError("Invalid reference pair")
        if (safe["generation"]["seed"] != unsafe["generation"]["seed"]
                or safe["context"]["sdf"] == unsafe["context"]["sdf"]):
            raise ValueError("Reference pair must be matched and have distinct conditions")
        pairs.append(row)
    if len(pairs) != count or len({row["geometry_id"] for row in pairs}) != count:
        raise ValueError("Reference quota or geometry uniqueness mismatch")
    contexts = [restore_condition(row["safe"]["context"], config) for row in pairs[:probe_paths]]
    states, times, seeds = unconditional_probes(
        model, contexts, seed=seed, per_path=probes_per_path,
        steps=settings["steps"], solver=settings["solver"],
    )
    signatures, ids = {}, {}
    for label in ("safe", "unsafe"):
        signatures[label] = np.stack([
            probe_signature(model, restore_condition(row[label]["context"], config), states, times)
            for row in pairs
        ])
        ids[label] = tuple(row[label]["context"]["scene_id"] for row in pairs)
    bank = build_anchor_bank(signatures["safe"], signatures["unsafe"], ids["safe"], ids["unsafe"],
                             k=k, method=method, rcond=rcond)
    np.savez(output / "reference_bank.npz", states=states, times=times, probe_seeds=seeds,
             probe_scene_ids=np.asarray([c.episode for c in contexts]),
             pair_ids=np.asarray([row["pair_id"] for row in pairs]),
             safe_ids=np.asarray(ids["safe"]), unsafe_ids=np.asarray(ids["unsafe"]),
             safe_signatures=signatures["safe"], unsafe_signatures=signatures["unsafe"],
             leace_mean=bank.eraser.mean, leace_delta=bank.eraser.delta, leace_dual=bank.eraser.dual,
             leace_rank=bank.eraser.covariance_rank)
    model.assert_frozen()
    return DetectionInputs(bank, states, times, model, config)
