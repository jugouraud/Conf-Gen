"""Headless, deterministic examples from saved final references and their anchors."""

from pathlib import Path

import numpy as np


def run_plot_final_references(primary: dict, repairs: dict, final_rows: list,
                              anchors: dict, output: Path, *, strength: float,
                              smoothness: float, footprint_radius: float) -> None:
    """Save up to six successful repairs, retaining each anchor's own ego frame."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Polygon

    successes = [r for r in final_rows if r['flagged'] is True
                 and r['original_label'] == 'unsafe' and r['status'] == 'validated']
    examples = successes[:6]
    figure = Figure(figsize=(15, 11), facecolor='white')
    FigureCanvasAgg(figure)
    try:
        figure.suptitle('Original, repaired, final and selected anchor trajectories',
                        fontsize=19, fontweight='bold', y=.98)
        figure.text(.5, .943, f'Steering lambda = {strength:g} | smoothing beta = {smoothness:g} | '
                    f'first {len(examples)} of {len(successes)} successful repairs in dataset order',
                    ha='center', fontsize=12, color='#475569')
        if not examples:
            figure.text(.5, .5, 'No successful unsafe-to-safe repairs to display.',
                        ha='center', va='center', fontsize=20)
        else:
            axes = figure.subplots((len(examples) + 1) // 2, 2, squeeze=False)
            for ax, row in zip(axes.flat, examples):
                scene = primary[row['scene_id']]
                repair = repairs[row['scene_id']]
                ids = repair['anchor_ids']
                if len(ids) != 1 or ids[0] not in anchors:
                    raise ValueError('Successful repair must identify one saved safe anchor')
                anchor = anchors[ids[0]]
                if not anchor['selected'] or anchor['label'] != 'safe' or not anchor['dynamic_feasible']:
                    raise ValueError('Selected repair anchor is not a retained safe reference')
                original = np.asarray(scene['trajectory'])
                repaired = np.asarray(repair['repaired_trajectory'])
                final = np.asarray(row['reference'])
                target = np.asarray(anchor['trajectory'])
                polygon = np.asarray(scene['polygon'])
                ax.add_patch(Polygon(polygon, facecolor='#f2f4f6', edgecolor='#89949e'))
                for x, y, radius in scene['circles']:
                    ax.add_patch(Circle((x, y), radius + footprint_radius, fill=False,
                                        edgecolor='#b76b11', linestyle=':', linewidth=1.5))
                    ax.add_patch(Circle((x, y), radius, facecolor='#d99c42', edgecolor='#946019'))
                ax.plot(*original.T, '--', color='#cf4149', linewidth=2.2, zorder=4)
                ax.plot(*repaired.T, ':', color='#7958a6', linewidth=1.4, marker='o',
                        markersize=3, markevery=2, markerfacecolor='white', zorder=6)
                ax.plot(*final.T, color='#087e91', linewidth=2.5, zorder=5)
                ax.plot(*target.T, '-.', color='#348b35', linewidth=2.1, zorder=4)
                ax.scatter(*target[-1], marker='D', facecolors='white', edgecolors='#348b35', zorder=7)
                ax.scatter(*original[0], color='#253b50', s=32, zorder=7)
                ax.scatter(*scene['goal'], marker='*', color='#253b50', s=110, zorder=7)
                rms = float(np.sqrt(np.mean(np.sum((final - repaired)**2, axis=1))))
                dynamics = 'pass' if repair['repaired']['dynamic_feasible'] else 'fail'
                scene_name = row['scene_id'].split('-')[1]
                anchor_name = ids[0].split('-')[1]
                ax.set_title(f'Scene {scene_name} | anchor {anchor_name} | '
                             f"clearance >= {row['validation']['clearance_lower_m']:.2f} m\n"
                             f'Dynamics: {dynamics} to pass | smoothing RMS: {rms*1000:.1f} mm',
                             loc='left', fontsize=11, pad=10)
                ax.set(xlim=(-.5, max(original[:, 0].max(), final[:, 0].max(), target[:, 0].max()) + .5),
                       ylim=(min(polygon[:, 1].min(), target[:, 1].min()) - .3,
                             max(polygon[:, 1].max(), target[:, 1].max()) + .3),
                       xlabel='Longitudinal position (m)', ylabel='Lateral position (m)')
                ax.set_aspect('equal', adjustable='box')
                ax.grid(alpha=.16)
            for ax in list(axes.flat)[len(examples):]:
                ax.set_visible(False)
            handles = [
                Line2D([], [], color='#cf4149', linestyle='--', label='Original (collision)'),
                Line2D([], [], color='#7958a6', linestyle=':', marker='o', label='Raw repair'),
                Line2D([], [], color='#087e91', label='Final smoothed reference'),
                Circle((0, 0), 1, facecolor='#d99c42', label='Physical obstacle'),
                Line2D([], [], color='#b76b11', linestyle=':', label=f'Obstacle + {footprint_radius:g} m vehicle radius'),
                Line2D([], [], color='#253b50', marker='*', linestyle='', label='Goal (start: dark dot)'),
                Line2D([], [], color='#348b35', linestyle='-.', marker='D',
                       markerfacecolor='white', label='Selected anchor (own ego frame)'),
            ]
            figure.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .03),
                          ncol=4, frameon=False)
        figure.text(.5, .012, 'Anchor paths retain their own ego frame and goal; shown obstacles and road '
                    'belong to the test scene. No anchor rescaling or scene matching.', ha='center', fontsize=10)
        figure.subplots_adjust(top=.88, bottom=.13, hspace=.57, wspace=.2)
        figure.savefig(output, dpi=180, facecolor='white')
    finally:
        figure.clear()
