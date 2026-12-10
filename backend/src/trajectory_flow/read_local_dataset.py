"""Verify the local dataset contract and adapt it to the existing flow trainer."""

import json
from pathlib import Path

import numpy as np

from backend.src.common.storage import calculate_file_sha256
from backend.src.trajectory_flow.data import FlowExample, PreparedTraining
from backend.src.trajectory_flow.format_local_dataset import SCHEMA
from backend.src.trajectory_flow.generate_local_scenes import wide_road_shape
from backend.src.trajectory_flow.local_dataset_config import SPLITS, LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import (
    NOMINAL_GUIDANCE,
    make_local_context,
)
from backend.src.trajectory_flow.sample_local_references import nominal_lateral


def read_local_metadata(root: Path) -> tuple[dict, LocalDatasetConfig]:
    path = root / "metadata.json"
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Dataset metadata exceeds 1 MiB")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("schema") != SCHEMA:
        raise ValueError("Unknown nominal dataset schema")
    config = LocalDatasetConfig.from_record(metadata["config"])
    manifest = root / "scenes.jsonl"
    expected = 2 * len(config.dataset.scenarios) * sum(config.dataset.groups(s) for s in SPLITS)
    if metadata["scene_count"] != expected or manifest.stat().st_size > expected * 1024:
        raise ValueError("Unexpected scene manifest size/count")
    if calculate_file_sha256(manifest) != metadata["manifest_sha256"]:
        raise ValueError("Dataset scene manifest checksum mismatch")
    return metadata, config


def read_scene_manifest(root: Path, config: LocalDatasetConfig) -> list[dict]:
    """Check every split, including reserved test identities, without training on them."""
    rows, ids, family_splits, families = [], set(), {}, {}
    with (root / "scenes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if len(line) > 1024:
                raise ValueError("Scene manifest row exceeds 1 KiB")
            row = json.loads(line)
            split, scenario = row["split"], row["scenario"]
            family, scene_id = row["geometry_id"], row["scene_id"]
            if split not in SPLITS or scenario not in config.dataset.scenarios or len(family) != 64:
                raise ValueError("Invalid scene identity")
            prefix = f"{split}-{scenario}-"
            suffix = scene_id.removeprefix(prefix)
            if (not scene_id.startswith(prefix) or len(suffix) != 8 or not suffix[:6].isdigit()
                    or suffix[6:] not in ("-0", "-1") or scene_id in ids
                    or int(suffix[:6]) >= config.dataset.groups(split)
                    or row["references"] != config.dataset.references_per_scene):
                raise ValueError("Invalid or duplicate scene manifest row")
            group = scene_id[:-2]
            if family_splits.setdefault(family, group) != group:
                raise ValueError("Geometry family reused across groups/splits")
            if families.setdefault(group, family) != family:
                raise ValueError("Mirrored siblings disagree on geometry identity")
            ids.add(scene_id)
            rows.append(row)
    if len(rows) != 2 * len(config.dataset.scenarios) * sum(config.dataset.groups(s) for s in SPLITS):
        raise ValueError("Incomplete scene manifest")
    return rows


def read_local_scene(root: Path, row: dict, config: LocalDatasetConfig) -> dict[str, np.ndarray]:
    """Load only verified locally generated, uncompressed numeric scene arrays."""
    import zipfile

    path = root / "scenes" / f"{row['scene_id']}.npz"
    if not path.resolve().is_relative_to((root / "scenes").resolve()) or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Scene path/size outside dataset contract")
    if calculate_file_sha256(path) != row["file_sha256"]:
        raise ValueError("Scene array checksum mismatch")
    shapes = {"sdf": (config.grid.rows, config.grid.cols), "goal": (2,), "speed": (),
              "origin": (2,), "heading": (), "polygon": (130, 2),
              "states": (row["references"], config.dataset.horizon + 1, 5),
              "coefficients": (row["references"], 2, 8), "deviation_side": (row["references"],),
              "clearance": (row["references"],)}
    # Reject compressed/excessive members before NumPy parses array headers.
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        expected = {name + ".npy" for name in (*shapes, "circles")}
        if ({item.filename for item in entries} != expected or len(entries) != len(expected)
                or any(item.compress_type != zipfile.ZIP_STORED or item.file_size > 1024 * 1024 for item in entries)):
            raise ValueError("Invalid numeric scene archive")
    with np.load(path, allow_pickle=False) as arrays:
        result = {key: arrays[key] for key in (*shapes, "circles")}
    if (any(result[key].shape != shape for key, shape in shapes.items())
            or result["circles"].ndim != 2 or result["circles"].shape[1] != 3
            or len(result["circles"]) > config.dataset.extra_obstacles + 2
            or any(not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all() for a in result.values())):
        raise ValueError("Invalid scene array shape or values")
    states = result["states"]
    initial = [0., 0., 0., float(result["speed"]), 0.]
    if (not np.allclose(states[:, 0], initial, atol=1e-7, rtol=0)
            or not np.allclose(states[:, -1, :2], result["goal"], atol=1e-7, rtol=0)
            or np.min(result["clearance"]) < config.dataset.clearance
            or np.max(np.abs(result["sdf"])) > config.grid.clip + 1e-6
            or not np.isin(result["deviation_side"], [-1, 0, 1]).all()):
        raise ValueError("Scene does not satisfy nominal target contract")
    if config.dataset.experiment_mode == "wide_detour":
        # The deviation basis equals one at u=0.5, including on curved roads.
        bend = cubic = 0.
        if config.dataset.curvature != (0., 0.):
            _, _, curvature, sweep = wide_road_shape(result["polygon"])
            bend = .5*curvature*result["goal"][0]**2
            cubic = sweep*result["goal"][0]**2/3
        baseline = nominal_lateral(result["goal"][1], bend, .5, cubic=cubic)
        amplitude = result["coefficients"][:, 1] @ (0.5 ** np.arange(8)) - baseline
        low, high = config.dataset.lateral_deviation
        if row["scenario"] in ("clear", "nonblocking"):
            valid = (len(result["circles"]) == int(row["scenario"] == "nonblocking")
                     and np.allclose(amplitude, 0., atol=1e-9, rtol=0))
        else:
            valid = (len(result["circles"]) == 1 and np.all(np.abs(amplitude) >= low - 1e-9)
                     and np.all(np.abs(amplitude) <= high + 1e-9))
        if not valid or not np.array_equal(np.sign(np.where(np.abs(amplitude) < 1e-9, 0., amplitude)),
                                            result["deviation_side"]):
            raise ValueError("Scene violates wide-detour reference policy")
    return result


def run_local_training_preparation(root: Path) -> PreparedTraining:
    """Materialize only train and validation targets; never fit on the reserved test split."""
    metadata, config = read_local_metadata(root)
    rows = read_scene_manifest(root, config)
    examples = {split: [] for split in ("train", "validation")}
    groups = {split: set() for split in examples}
    for row in rows:
        split = row["split"]
        if split == "test":
            continue
        scene = read_local_scene(root, row, config)
        context = make_local_context(row["scene_id"], scene["goal"], float(scene["speed"]),
                                     scene["sdf"], config.grid, config.dataset.horizon, config.dataset.dt)
        groups[split].add(row["geometry_id"])
        for state in scene["states"]:
            target = np.ascontiguousarray(state[:, :2])
            target.setflags(write=False)
            examples[split].append(FlowExample(context, "nominal", target, row["geometry_id"], None))
    metadata_sha = calculate_file_sha256(root / "metadata.json")
    return PreparedTraining(tuple(examples["train"]), tuple(examples["validation"]), NOMINAL_GUIDANCE,
                            metadata["manifest_sha256"], metadata_sha, tuple(sorted(groups["train"])),
                            tuple(sorted(groups["validation"])), config.dataset.horizon, config.dataset.dt,
                            config.vehicle.footprint_radius)
