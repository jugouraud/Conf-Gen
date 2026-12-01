"""H1: independent one-seed calibration under the frozen geometric retrieval rule."""

from collections import defaultdict

import numpy as np
from tqdm.auto import tqdm

from backend.experiments.trajectory_flow.geometric_bank import sample_record
from backend.experiments.trajectory_flow.geometric_scenes import run_geometric_scenes
from backend.src.detection.calibration import calculate_conformal_cutoff, cap_unsafe_cutoff
from backend.src.expert.scenes import Scene
from backend.src.expert.validate import validate_initial_scene


def run_geometric_calibration(config, settings, model, bank, seen: set, *, count, seed,
                              sampling, alpha=0.1, unsafe_alpha=0.1, cap_alpha=0.1):
    scores = defaultdict(list)
    for index, item in enumerate(tqdm(run_geometric_scenes(config, settings, model,
            count=count, seed=seed), total=count, desc="Geometry calibration")):
        if item.fingerprint in seen:
            raise ValueError("Calibration scene overlaps another partition")
        seen.add(item.fingerprint)
        if validate_initial_scene(Scene.from_record(item.observation), config):
            continue
        draw = int(np.random.SeedSequence(seed, spawn_key=(101, index)).generate_state(1)[0])
        row = sample_record(model, config, item, draw, **sampling)
        ds, du, _ = bank.score(item.support, item.guidance, row["signature"])
        scores[item.support.kind].append((row["label"], ds, du))
    cutoffs = {}
    for kind in ("absent", "nonblocking", "blocking"):
        rows = scores[kind]
        safe = [ds for label, ds, _ in rows if label == "safe"]
        unsafe = [du for label, _, du in rows if label == "unsafe"]
        rs = calculate_conformal_cutoff(safe, alpha)
        ru, uncapped = None, None
        if kind == "blocking":
            uncapped = calculate_conformal_cutoff(unsafe, unsafe_alpha)
            ru, _ = cap_unsafe_cutoff(uncapped, [du for label, _, du in rows if label == "safe"], cap_alpha)
        if not np.isfinite(rs) or (ru is not None and not np.isfinite([ru, uncapped]).all()):
            raise ValueError(f"Insufficient finite calibration scores in {kind}")
        cutoffs[kind] = {"r_safe": rs, "r_unsafe": ru, "r_unsafe_uncapped": uncapped,
                         "safe_n": len(safe), "unsafe_n": len(unsafe), "alpha": alpha,
                         "unsafe_alpha": unsafe_alpha, "cap_alpha": cap_alpha}
    return cutoffs
