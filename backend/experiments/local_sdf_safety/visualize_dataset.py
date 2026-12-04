"""Plot paired physical scenes and original model paths, including cross-scene replay."""

import argparse
from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort, read_metadata


def _draw(ax, context, paths, radius):
    polygon = np.asarray(context["polygon"])
    ax.plot(*np.vstack((polygon, polygon[0])).T, color="black", linewidth=1)
    for x, y, r in context["circles"]:
        ax.add_patch(Circle((x, y), r, color="gray", alpha=.5))
        ax.add_patch(Circle((x, y), r+radius, fill=False, linestyle=":", color="gray"))
    ax.scatter(*context["goal"], marker="*", color="black", s=70)
    ax.scatter(0, 0, marker="o", color="black", s=20)
    for path, label, style in paths:
        ax.plot(*np.asarray(path).T, style, label=label)
    ax.set_aspect("equal")
    ax.set_xlabel("Ego x (m)")
    ax.set_ylabel("Ego y (m)")
    ax.legend(loc="best", fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("reference", "paired_test"), default="reference")
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.count <= 20:
        raise ValueError("Plot 1..20 pairs")
    _, config = read_metadata(args.dataset, allow_incomplete=True)
    rows = list(islice(iter_cohort(args.dataset, args.split), args.count))
    if not rows:
        raise ValueError("No accepted pairs to plot")
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 3.2*len(rows)), squeeze=False)
    for row, (left, right) in zip(rows, axes, strict=True):
        s, u = row["safe"], row["unsafe"]
        ys, yu = s["generation"]["trajectory"], u["generation"]["trajectory"]
        _draw(left, s["context"], [(ys, "Safe original", "g-")], config.vehicle.footprint_radius)
        _draw(right, u["context"], [(yu, "Unsafe original", "r-"), (ys, "Safe path replay (diagnostic)", "g--")],
              config.vehicle.footprint_radius)
        left.set_title(f"{row['pair_id']} | distance {row['compatibility']['scene_distance_m']:.3f} m")
        right.set_title(f"Cross clearance >= {row['compatibility']['cross_clearance_lower_m']:.3f} m")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
