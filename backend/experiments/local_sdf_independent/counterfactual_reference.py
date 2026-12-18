"""Reference-only stress scenes and bidirectional conditioning inversion.

The physical scene and seed never change after the initial generation. A fitted
embedding offset, not a procedural XY path, is the reusable anchor field.
"""

from dataclasses import replace

import numpy as np
import torch

from backend.experiments.local_sdf_safety.sample_safety_pairs import Generation
from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
from backend.src.trajectory_flow.generate_local_scenes import forbidden_distance, road_displacement
from backend.src.trajectory_flow.local_sdf_model import make_local_context
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.sample_local_references import build_reference_spline

# Bounded offline optimization; record these semantics in experiment metadata.
FIT_ITERATIONS = 240
FIT_LR = .05
FIT_REGULARIZATION = .001
FIT_OFFSET_LIMIT = 2.
FIT_XY_RMS_M = .15
FIT_MIN_CLEARANCE_M = .30
STRONG_SAFE_CLEARANCE_M = .50
STRONG_UNSAFE_OVERLAP_M = .20
STRONG_PAIR_RMS_M = .80
STRONG_PAIR_LATERAL_M = 1.50
STRONG_EFFORT_WEIGHT_S2 = .10
STRESS_TYPES = ('late_central',)
STRESS_CURVATURE = (.015, .03)
STRESS_X_FRACTION = (.55, .70)
STRESS_Y_M = (-.25, .25)
STRESS_RADIUS_M = (.55, .85)


def stress_scene_settings(settings):
    """Simplify only the offline stress population, not training or held-out draws."""
    curvature = STRESS_CURVATURE if settings.curvature != (0., 0.) else (0., 0.)
    return replace(settings, curvature=curvature, include_s_bends=False, max_turn_angle_deg=0.)


def contrast_safety(safety, strong_contrast: bool):
    """Stricter obstacle-reference margins only; never modify held-out settings."""
    if not strong_contrast:
        return safety
    return replace(safety, safe_margin=max(safety.safe_margin, STRONG_SAFE_CLEARANCE_M),
                   unsafe_margin=max(safety.unsafe_margin, STRONG_UNSAFE_OVERLAP_M))


def pair_contrast(primary, counterpart, *, primary_label: str) -> dict | None:
    """Same physical-node XY in metres; lateral direction is always safe minus unsafe."""
    a, b = np.asarray(primary), np.asarray(counterpart)
    if (primary_label not in ('safe', 'unsafe') or a.shape != b.shape
            or a.ndim != 2 or a.shape[1] != 2 or len(a) < 3
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        return None
    delta = a-b if primary_label == 'safe' else b-a
    lateral = float(delta[np.argmax(np.abs(delta[:, 1])), 1])
    rms = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    if not np.isfinite([rms, lateral]).all():
        return None
    return dict(pair_xy_rms_m=rms, pair_max_lateral_m=abs(lateral),
                dominant_lateral_correction_side=int(np.sign(lateral)))


def strong_pair_eligible(metrics: dict | None) -> bool:
    return bool(metrics is not None and metrics['pair_xy_rms_m'] >= STRONG_PAIR_RMS_M
                and metrics['pair_max_lateral_m'] >= STRONG_PAIR_LATERAL_M)


def counterfactual_replay_eligible(report: dict, rms: float | None, safety, *,
                                   target_label: str = 'safe', diagnostics=None, scene=None) -> bool:
    """Class-specific replay gate: finite RMS, dynamics, and witnessed margin."""
    if (rms is None or not np.isfinite(rms) or not 0 <= rms <= FIT_XY_RMS_M
            or report.get('label') != target_label or not report.get('dynamic_feasible')):
        return False
    if target_label == 'safe':
        clearance = report.get('clearance_lower_m')
        return bool(clearance is not None and np.isfinite(clearance)
                    and clearance >= max(safety.safe_margin, FIT_MIN_CLEARANCE_M))
    if target_label != 'unsafe' or diagnostics is None or scene is None or not len(scene.circles):
        return False
    upper = report.get('clearance_upper_m')
    if upper is None or not np.isfinite(upper) or upper > -safety.unsafe_margin:
        return False
    # Require a witnessed obstacle collision, not a road-boundary violation alone.
    center, radius = scene.circles[0, :2], scene.circles[0, 2]
    overlap = (np.linalg.norm(diagnostics.dense-center, axis=1).min()
               - radius - diagnostics.radius + diagnostics.guard)
    return bool(np.isfinite(overlap) and overlap <= -safety.unsafe_margin)


def counterfactual_quotas(count: int, include_nonblocking: bool, regime: str) -> dict[str, int]:
    """Count is the number of obstacle pairs; clear controls are additional."""
    if regime not in ('mixed', 'obstacle') or count < 1:
        raise ValueError('Counterfactual pairs require a two-class obstacle population')
    nonblocking = count//2 if include_nonblocking else 0
    return {'detour': count-nonblocking, 'nonblocking': nonblocking,
            'clear': (2*count)//3 if regime == 'mixed' else 0}


def stress_scene(scene, config, safety, rng, road_y, curvature, sweep):
    """Single visible late-central circle; place before inference."""
    kind = STRESS_TYPES[0]
    if abs(curvature) > STRESS_CURVATURE[1]+1e-9 or abs(sweep) > 1e-9:
        return None, kind
    length = scene.goal[0]
    radius = rng.uniform(*STRESS_RADIUS_M)
    ox = length*rng.uniform(*STRESS_X_FRACTION)
    oy = road_y + road_displacement(ox, length, curvature, sweep) + rng.uniform(*STRESS_Y_M)
    center = np.array([ox, oy])
    # A circle covering a fixed endpoint cannot have a safe same-scene solution.
    required = (radius + config.vehicle.footprint_radius + config.vehicle.integration_margin
                + max(safety.safe_margin, FIT_MIN_CLEARANCE_M))
    if min(np.linalg.norm(center), np.linalg.norm(center-scene.goal)) < required:
        return None, kind
    return replace(scene, circles=np.array([[ox, oy, radius]])), kind


def _expert_target(g, context, model, config, safety, bend, cubic, target_label, *, strong_contrast=False):
    """Finite two-sided spline search; optionally prefer strong physical contrast.

    Rank endpoint-anchored procedural candidates and retain the first whose
    *codec-projected* cubic passes physical safety and feasibility tests.
    No global optimality claim; a missing expert is an explicit rejection.
    """
    u = np.linspace(0., 1., config.dataset.horizon+1)
    duration = config.dataset.horizon*config.dataset.dt
    candidates = []
    # Asymmetric bumps peak early/late while keeping zero initial and terminal
    # position, velocity and acceleration corrections. Needed for endpoint obstacles.
    for left, right in ((3, 9), (3, 6), (3, 3), (6, 3), (9, 3)):
        peak = left/(left+right)
        bump = u**left*(1-u)**right / (peak**left*(1-peak)**right)
        amplitudes = (-2.5, -2.1, -1.7, -1.35, 1.35, 1.7, 2.1, 2.5)
        if target_label == 'unsafe':
            amplitudes += (-3., -1., -.5, 0., .5, 1., 3.)
        for amplitude in amplitudes:
            for speed_shape in (-.25, 0., .25):
                x, y = build_reference_spline(g.scene, duration, 0., speed_shape, 0.,
                                               bend=bend, cubic=cubic)
                path = np.column_stack((x(u), y(u)+amplitude*bump))
                if not strong_contrast:
                    candidates.append((float(np.mean((path-g.path)**2)), path, None))
                    continue
                # Rank the actual representable path, not its pre-projection spline.
                latent = model.normalize(model.target_mean.new_tensor(path)[None], [context])[0]
                projected = model.decode(latent).detach().cpu().numpy().astype(np.float64)
                contrast = pair_contrast(g.path, projected, primary_label=g.report['label'])
                if not strong_pair_eligible(contrast):
                    continue
                acceleration = np.diff(projected, n=2, axis=0)/config.dataset.dt**2
                effort = float(np.sqrt(np.mean(np.sum(acceleration**2, axis=1))))
                # Both terms are metres; physical validator remains authoritative.
                score = contrast['pair_xy_rms_m']-STRONG_EFFORT_WEIGHT_S2*effort
                candidates.append((-score, projected, latent))
    for _, path, latent in sorted(candidates, key=lambda item: item[0]):
        if latent is None:
            latent = model.normalize(model.target_mean.new_tensor(path)[None], [context])[0]
            projected = model.decode(latent).detach().cpu().numpy().astype(np.float64)
        else:
            projected = path
        # Necessary node clearance before the more expensive continuous bound.
        clearance = forbidden_distance(projected, g.scene).min()
        if (target_label == 'safe' and clearance-config.vehicle.footprint_radius-config.vehicle.integration_margin
                < max(safety.safe_margin, FIT_MIN_CLEARANCE_M)):
            continue
        diagnostics, report = run_generated_path_validation(projected, g.scene, config, safety)
        if counterfactual_replay_eligible(report, 0., safety, target_label=target_label,
                                          diagnostics=diagnostics, scene=g.scene):
            return latent.detach(), projected, report
    return None


def integrate_embedding(model, x, scene, guide, *, steps: int, solver: str, reverse: bool = False):
    """Differentiable Euler/Heun on normalized latent (D,); signed time step.

    Uses the same drift network and clocks as production, not model.decode
    (the decoder is NumPy-backed and detaches gradients).
    """
    if solver not in ('euler', 'heun') or not 1 <= steps <= 10000:
        raise ValueError('Invalid conditioning inversion solver')
    h = (-1. if reverse else 1.)/steps

    def velocity(value, t):
        return model.drift_from_embeddings(value[None], value.new_full((1, 1), t),
                                           scene, guide)[0]

    for i in range(steps):
        t = (steps-i)/steps if reverse else i/steps
        first = velocity(x, t)
        if solver == 'heun':
            second = velocity(x+h*first, min(1., max(0., t+h)))
            x = x + .5*h*(first+second)
        else:
            x = x+h*first
    return x


def fit_conditioning(model, context, target, seed: int, safety):
    """Optimize static delta h with fixed Gaussian seed, forward + reverse losses.

    Both residuals are MSE in normalized spline coordinates; immutable header
    is excluded. Reverse integration approximates, not exactly inverts, Heun.
    Returns the best finite offset and its two RMS residuals, or None.
    """
    model.assert_frozen()
    with torch.no_grad():
        initial = model.initialize(context, np.random.default_rng(seed), None)
        base = model.scene_embedding([context])
        guide = model.nominal_guidance_embedding(1)
    delta = torch.zeros_like(base, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=FIT_LR)
    best = None
    for iteration in range(FIT_ITERATIONS+1):
        scene = base+delta
        # Reverse denoising the expert target should recover the ORIGINAL seed.
        inverse = integrate_embedding(model, target, scene, guide, steps=safety.steps,
                                      solver=safety.solver, reverse=True)
        forward = integrate_embedding(model, initial, scene, guide, steps=safety.steps,
                                      solver=safety.solver)
        f_loss = (forward[4:]-target[4:]).square().mean()
        r_loss = (inverse[4:]-initial[4:]).square().mean()
        loss = f_loss+r_loss+FIT_REGULARIZATION*delta.square().mean()
        if not bool(torch.isfinite(loss)):
            break
        value = float(loss.detach())
        if best is None or value < best[0]:
            best = (value, tuple(delta.detach()[0].cpu().tolist()),
                    float(f_loss.detach().sqrt()), float(r_loss.detach().sqrt()))
        if iteration == FIT_ITERATIONS:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if delta.grad is None or not bool(torch.isfinite(delta.grad).all()):
            break
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-FIT_OFFSET_LIMIT, FIT_OFFSET_LIMIT)
    model.assert_frozen()
    return best


def run_counterfactual_reference(g: Generation, model, config, safety, *, bend: float, cubic: float,
                                 strong_contrast: bool = False):
    """Natural primary -> opposite-class expert -> fitted field -> validated replay.

    The caller enforces anchor quotas and the counterfactual replay gate.
    The expert and fit receipt are retained even when forward replay is rejected.
    """
    context = make_local_context(g.scene_id, g.scene.goal, g.scene.speed, g.sdf, config.grid,
                                 config.dataset.horizon, config.dataset.dt)
    primary_label = g.report['label']
    if primary_label not in ('safe', 'unsafe') or not len(g.scene.circles):
        raise ValueError('Counterfactual fitting requires a resolved obstacle primary')
    target_label = 'unsafe' if primary_label == 'safe' else 'safe'
    safety = contrast_safety(safety, strong_contrast)
    if strong_contrast and not counterfactual_replay_eligible(
            g.report, 0., safety, target_label=primary_label, diagnostics=g.diagnostics, scene=g.scene):
        return None, {'status': 'primary_not_strong_'+primary_label}
    expert = _expert_target(g, context, model, config, safety, bend, cubic, target_label,
                            strong_contrast=strong_contrast)
    if expert is None:
        return None, {'status': 'no_'+target_label+'_procedural_target'}
    target, projected, report = expert
    record = {'target_label': target_label, 'expert_trajectory': projected.tolist(), 'expert_report': report}
    record['expert_pair_contrast'] = pair_contrast(g.path, projected, primary_label=primary_label)
    best = fit_conditioning(model, context, target, g.seed, safety)
    if best is None or not any(best[1]):
        return None, dict(record, status='conditioning_fit_failed')
    loss, delta, forward_rms, reverse_rms = best
    record.update(loss=loss, embedding_delta=delta, forward_latent_rms=forward_rms,
                  reverse_latent_rms=reverse_rms)
    derived_id = g.scene_id+'-counterfactual'
    corrected = replace(context, episode=derived_id, embedding_delta=delta)
    try:
        path = run_flow_sampling(model, corrected, 'nominal', seed=g.seed,
                                 steps=safety.steps, solver=safety.solver).reference
    except ValueError as exc:
        if str(exc) not in ('Nonfinite learned trajectory sample', 'Invalid spline latent shape or values',
                            'Flow inputs must be finite and time in [0,1]'):
            raise
        return None, dict(record, status='nonfinite_replay')
    diagnostics, physical = run_generated_path_validation(path, g.scene, config, safety)
    rms = float(np.sqrt(np.mean(np.sum((path-projected)**2, axis=1))))
    replay_contrast = pair_contrast(g.path, path, primary_label=primary_label)
    record.update(replay_xy_rms_m=rms, replay_report=physical, replay_pair_contrast=replay_contrast)
    if not counterfactual_replay_eligible(physical, rms, safety, target_label=target_label,
                                          diagnostics=diagnostics, scene=g.scene):
        return None, dict(record, status='replay_not_'+target_label+'_or_not_close')
    if strong_contrast and not strong_pair_eligible(replay_contrast):
        return None, dict(record, status='replay_pair_contrast_insufficient')
    return (Generation(g.scene, derived_id, g.sdf, g.seed, path, diagnostics, physical,
                       embedding_delta=delta, counterfactual_of=g.scene_id),
            dict(record, status='validated'))
