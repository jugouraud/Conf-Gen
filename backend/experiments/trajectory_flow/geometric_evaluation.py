"""H1: evaluate frozen thresholds and physically validated repair on independent scenes."""

import json
from collections import Counter, defaultdict

import numpy as np
from tqdm.auto import tqdm

from backend.experiments.trajectory_flow.geometric_bank import sample_record
from backend.experiments.trajectory_flow.geometric_detection import accepted
from backend.experiments.trajectory_flow.geometric_repair import run_geometric_repair
from backend.experiments.trajectory_flow.geometric_scenes import run_geometric_scenes
from backend.src.expert.scenes import Scene
from backend.src.expert.validate import validate_initial_scene


def run_geometric_evaluation(config, settings, model, bank, seen, output, *, cutoffs,
                             count, seed, sampling, intervals):
    counts = defaultdict(Counter)
    distances = defaultdict(list)
    with output.open("w", encoding="utf-8") as stream:
        for index, item in enumerate(tqdm(run_geometric_scenes(config, settings, model,
                count=count, seed=seed), total=count, desc="Geometry final test")):
            if item.fingerprint in seen:
                raise ValueError("Test scene overlaps another partition")
            seen.add(item.fingerprint)
            kind = item.support.kind
            stats = counts[kind]
            stats["sampled"] += 1
            scene = Scene.from_record(item.observation)
            if validate_initial_scene(scene, config):
                stats["invalid_scene"] += 1
                continue
            draw = int(np.random.SeedSequence(seed, spawn_key=(102, index)).generate_state(1)[0])
            original = sample_record(model, config, item, draw, **sampling)
            ds, du, indices = bank.score(item.support, item.guidance, original["signature"])
            nearest = bank.distance_to(item.support, item.guidance, int(indices[0]))
            distances[kind].append(nearest)
            flagged = not accepted(ds, du, cutoffs[kind])
            before = original["label"]
            stats[f"before_{before}"] += 1
            stats[f"flagged_{before}"] += int(flagged)
            repair = None
            selected = None
            if flagged:
                repair = run_geometric_repair(config, model, bank, item, original, indices,
                        cutoffs[kind], sampling=sampling, intervals=intervals)
                selected = repair["selected"]
                stats["repair_infeasible"] += int(selected is None)
                stats["unsafe_repaired_safe"] += int(before == "unsafe" and selected is not None)
                stats["repair_signature_accepted"] += int(selected is not None and selected["signature_accepted"])
            # Never release an invalid reference, even if the detector accepts it.
            release = selected if flagged else original if before == "safe" else None
            stats["validated_release"] += int(release is not None)
            stats["rejected"] += int(release is None)
            stream.write(json.dumps({"observation": item.observation, "guidance": item.guidance,
                "fingerprint": item.fingerprint, "kind": kind, "cell": item.cell,
                "original": original, "nearest_geometry_distance": nearest, "d_safe": ds, "d_unsafe": du, "flagged": flagged,
                "retrieved": [bank.rows[int(i)]["fingerprint"] for i in indices],
                "repair": repair, "released_trajectory": None if release is None else release["trajectory"],
                "diagnostic_only": True}, allow_nan=False, separators=(",", ":")) + "\n")
    return {kind: {**dict(stats), "geometry_coverage": (
                {"median": float(np.median(distances[kind])),
                 "p95": float(np.quantile(distances[kind], .95)),
                 "max": float(np.max(distances[kind]))} if distances[kind] else None)}
            for kind, stats in counts.items()}
