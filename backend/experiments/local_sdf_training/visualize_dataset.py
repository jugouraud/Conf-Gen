"""Plot one accepted scene per scenario with the vehicle-frame SDF and references."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from backend.src.trajectory_flow.local_dataset_config import SPLITS
from backend.src.trajectory_flow.local_sdf_model import make_local_context
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_local_scene,
    read_scene_manifest,
)
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256", help="Trusted weights.pt digest; required with --checkpoint")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.sha256 is None):
        parser.error("--checkpoint and --sha256 must be supplied together")
    _, config = read_local_metadata(args.dataset)
    rows = read_scene_manifest(args.dataset, config)
    model = (load_flow_checkpoint(args.checkpoint, expected_sha256=args.sha256, device="cpu")
             if args.checkpoint is not None else None)
    grid = config.grid
    nrows = len(config.dataset.scenarios) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 4 * nrows), constrained_layout=True)
    for ax, scenario in zip(axes.flat, config.dataset.scenarios, strict=True):
        row = next(r for r in rows if r["split"] == args.split and r["scenario"] == scenario)
        scene = read_local_scene(args.dataset, row, config)
        image = ax.contourf(grid.points()[..., 0], grid.points()[..., 1], scene["sdf"],
                           levels=np.linspace(-grid.clip, grid.clip, 25), cmap="RdBu", extend="both")
        polygon = np.vstack((scene["polygon"], scene["polygon"][0]))
        ax.plot(*polygon.T, color="black", linewidth=1.2, label="track boundary")
        for x, y, r in scene["circles"]:
            ax.add_patch(Circle((x, y), r, fill=False, color="black", linewidth=1.3))
        for i, states in enumerate(scene["states"]):
            ax.plot(*states[:, :2].T, linewidth=1.6, linestyle="--", label=f"reference {i+1}")
        if model is not None:
            context = make_local_context(row["scene_id"], scene["goal"], float(scene["speed"]),
                                         scene["sdf"], config.grid, config.dataset.horizon, config.dataset.dt)
            inferred = run_flow_sampling(model, context, "nominal", seed=args.seed,
                                         steps=args.steps, solver=args.solver).reference
            ax.plot(*inferred.T, color="magenta", linewidth=2.2, label="inference")
        ax.scatter(0, 0, marker=">", color="black", zorder=5)
        ax.scatter(*scene["goal"], marker="*", color="gold", edgecolor="black", zorder=5)
        ax.set(xlim=(grid.x_min, grid.x_max), ylim=(grid.y_min, grid.y_max), aspect="equal",
               xlabel="forward [m]", ylabel="left [m]",
               title=f"{scenario}: clearance >= {scene['clearance'].min():.2f} m")
        ax.legend(fontsize="small")
    fig.colorbar(image, ax=axes, label="raster SDF [m]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
