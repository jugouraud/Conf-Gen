"""Conditional flow-matching optimization and versioned weight-only checkpoint."""

import hashlib
import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.trajectory_flow.continuous_local_sdf import (
    ContinuousSDFArchitecture, ContinuousSDFTrajectoryFlowModel,
)
from backend.src.trajectory_flow.data import FlowExample, PreparedTraining
from backend.src.trajectory_flow.dynamic_loss import DERIVATIVE_NAMES, PENALTY_NAMES, DynamicLoss
from backend.src.trajectory_flow.focused_loss import (
    LossGeometry,
    focused_losses,
    prepare_loss_geometry,
    rollout_losses,
)
from backend.src.trajectory_flow.local_sdf_model import (
    SDFArchitecture,
    SDFTrajectoryFlowModel,
)
from backend.src.trajectory_flow.model import FlowArchitecture, TrajectoryFlowModel

MAX_CHECKPOINT_METADATA_BYTES = 12*1024 * 1024
TRAINING_CHECKPOINT_INTERVAL_EPOCHS = 5
TRAINING_RESUME_SCHEMA = "trajectory-flow-training-resume-v1"


def _write_training_progress(output: Path, progress: dict) -> None:
    """Publish a small atomic heartbeat for external read-only monitors."""
    write_json(output / "progress.json", progress)


@dataclass(frozen=True)
class TrainingSettings:
    seed: int = 20261112
    epochs: int = 200
    batch_size: int = 16
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    unconditional_probability: float = 0.15
    validation_fraction: float = 0.2
    patience: int = 35
    threads: int = 2
    device: str = "cpu"
    focus_weight: float = 0.0
    clearance_weight: float = 0.0
    focus_sigma_m: float = 0.5
    clearance_margin_m: float = 0.12
    rollout_focus_weight: float = 0.0
    rollout_clearance_weight: float = 0.0
    rollout_steps: int = 8
    rollout_batch_size: int = 2
    dynamic_weight: float = 0.0
    dynamic_warmup_epochs: int = 10
    dynamic_peak_weight: float = 1.0
    dynamic_speed_weight: float = 1.0
    dynamic_acceleration_weight: float = 1.0
    dynamic_steering_weight: float = 1.0
    dynamic_steering_rate_weight: float = 1.0
    dynamic_total_acceleration_weight: float = 1.0
    dynamic_forward_speed_weight: float = 1.0
    dynamic_initial_velocity_weight: float = 1.0
    dynamic_initial_steering_weight: float = 1.0
    dynamic_objective: str = "constraints"
    dynamic_start_epoch: int = 0  # Complete FM-only epochs before activation.
    dynamic_velocity_matching_weight: float = 1.0
    dynamic_acceleration_matching_weight: float = 1.0
    dynamic_jerk_matching_weight: float = 1.0

    @property
    def dynamic_penalty_names(self) -> tuple[str, ...]:
        return DERIVATIVE_NAMES if self.dynamic_objective == "derivative_matching" else PENALTY_NAMES

    def __post_init__(self) -> None:
        if any(type(value) is not int or not low <= value <= high for value, low, high in (
            (self.seed, 0, 2**32 - 1), (self.epochs, 1, 100000),
            (self.batch_size, 1, 4096), (self.patience, 1, 100000),
            (self.threads, 1, 32),
            (self.dynamic_warmup_epochs, 0, 100000),
            (self.dynamic_start_epoch, 0, 100000),
            (self.rollout_steps, 1, 32),
            (self.rollout_batch_size, 1, 256),
        )):
            raise ValueError("Invalid integer training budget")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or (
            not np.isfinite(value) or not low <= value <= high
        ) for value, low, high in (
            (self.learning_rate, 1e-8, 1.0), (self.weight_decay, 0.0, 1.0),
            (self.grad_clip, 1e-8, 1000.0),
            (self.unconditional_probability, 0.01, 0.9),
            (self.validation_fraction, 0.01, 0.49),
            (self.focus_weight, 0.0, 1000.0),
            (self.clearance_weight, 0.0, 1000.0),
            (self.focus_sigma_m, 1e-5, 100.0),
            (self.clearance_margin_m, 0.0, 10.0),
            (self.rollout_focus_weight, 0.0, 1000.0),
            (self.rollout_clearance_weight, 0.0, 1000.0),
        )):
            raise ValueError("Invalid learning rate/dropout/gradient settings")
        if self.dynamic_objective not in ("constraints", "derivative_matching"):
            raise ValueError("Unknown dynamic objective")
        if self.dynamic_weight and self.dynamic_start_epoch >= self.epochs:
            raise ValueError("Dynamic objective must activate within the training budget")
        for name in ("dynamic_weight", "dynamic_peak_weight", *(
            "dynamic_" + name + "_weight" for name in (*PENALTY_NAMES, *DERIVATIVE_NAMES)
        )):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or not 0 <= value <= 1000:
                raise ValueError(f"Invalid {name}")
        if (self.rollout_focus_weight or self.rollout_clearance_weight) and (
            self.rollout_steps * min(self.rollout_batch_size, self.batch_size) > 256
        ):
            raise ValueError("Training rollout gradient budget exceeds 256 steps x examples")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("Supported training devices are cpu and cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")


def _batch_loss(
    model: TrajectoryFlowModel,
    rows: tuple[FlowExample, ...],
    x1: torch.Tensor,
    geometry: LossGeometry,
    generator: torch.Generator,
    settings: TrainingSettings,
    *,
    training: bool,
    dynamics: DynamicLoss | None = None,
    dynamic_scale: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """FM with optional legacy geometry or local-SDF dynamic regularization."""
    device = model.target_mean.device
    x0 = x1.clone()
    # CPU generator explicitly controls the random stream on CPU and GPU.
    x0[:, 4:] = torch.randn((len(rows), x1.shape[1] - 4), generator=generator).to(device)
    t = torch.rand((len(rows), 1), generator=generator).to(device)
    xt = (1 - t) * x0 + t * x1
    velocity = x1 - x0
    drop = (torch.rand((len(rows),), generator=generator) <
            settings.unconditional_probability).to(device) if training else None
    prediction = model.drift_batch(
        xt, t, [row.context for row in rows], [row.guidance for row in rows],
        drop_mask=drop,
    )
    conditioned = ~drop if drop is not None else torch.ones(len(rows), dtype=torch.bool, device=device)
    total, fm, focus, barrier = focused_losses(
        model, x1, xt, t, prediction, velocity, geometry, conditioned,
        focus_weight=settings.focus_weight,
        clearance_weight=settings.clearance_weight,
        clearance_margin_m=settings.clearance_margin_m,
    )
    rollout_focus, rollout_barrier = fm.new_zeros(()), fm.new_zeros(())
    if (settings.rollout_focus_weight or settings.rollout_clearance_weight) and (
        geometry.centers.shape[1] > 0
    ):
        eligible = torch.nonzero(conditioned, as_tuple=False).flatten().tolist()
        selected = torch.randperm(len(eligible), generator=generator)[
            :settings.rollout_batch_size
        ].tolist()
        indices = [eligible[j] for j in selected]
        if indices:
            rollout_focus, rollout_barrier = rollout_losses(
                model, x0[indices], x1[indices],
                tuple(rows[i] for i in indices), geometry.take(indices),
                steps=settings.rollout_steps,
                clearance_margin_m=settings.clearance_margin_m,
            )
            total = (total + settings.rollout_focus_weight * rollout_focus
                     + settings.rollout_clearance_weight * rollout_barrier)
    pieces = (total, fm, focus, barrier, rollout_focus, rollout_barrier)
    if settings.dynamic_weight:
        if dynamics is None:
            raise ValueError("Dynamic loss requires the frozen local dataset configuration")
        if dynamic_scale == 0:
            dynamic = fm.new_zeros(())
            penalties = tuple(fm.new_zeros(()) for _ in settings.dynamic_penalty_names)
        else:
            dynamic, penalties = dynamics(model, xt + (1 - t) * prediction, x1, geometry, rows, settings)
        pieces = (total + settings.dynamic_weight * dynamic_scale * dynamic, *pieces[1:], dynamic, *penalties)
    return pieces


def _epoch_loss(
    model: TrajectoryFlowModel,
    rows: tuple[FlowExample, ...],
    latents: torch.Tensor,
    geometry: LossGeometry,
    settings: TrainingSettings,
    generator: torch.Generator,
    optimizer: torch.optim.Optimizer | None,
    dynamics: DynamicLoss | None = None,
    dynamic_scale: float = 1.0,
) -> tuple[float, ...]:
    training = optimizer is not None
    model.train(training)
    order = torch.randperm(len(rows), generator=generator).tolist() if training else list(range(len(rows)))
    weighted, count = np.zeros(6 + (1 + len(settings.dynamic_penalty_names) if settings.dynamic_weight else 0), dtype=np.float64), 0
    for index in range(0, len(order), settings.batch_size):
        indices = order[index:index + settings.batch_size]
        batch = tuple(rows[j] for j in indices)
        targets = latents[indices]
        local_geometry = geometry.take(indices)
        if training:
            optimizer.zero_grad(set_to_none=True)
            pieces = _batch_loss(model, batch, targets, local_geometry, generator, settings, training=True, dynamics=dynamics, dynamic_scale=dynamic_scale)
            if not bool(torch.isfinite(pieces[0])):
                raise ValueError("Nonfinite training loss")
            pieces[0].backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip, error_if_nonfinite=True)
            optimizer.step()
        else:
            with torch.no_grad():
                pieces = _batch_loss(model, batch, targets, local_geometry, generator, settings, training=False, dynamics=dynamics, dynamic_scale=dynamic_scale)
        weighted += np.asarray([float(value.detach()) for value in pieces]) * len(batch)
        count += len(batch)
    return tuple((weighted / count).tolist())


def _publish_weights(path: Path, state: dict) -> None:
    """A complete state_dict only; never serialize Python model objects."""
    _publish_torch_artifact(path, state, prefix=".weights.")


def _publish_torch_artifact(path: Path, state: dict, *, prefix: str) -> None:
    """Atomically publish a tensor-only PyTorch artifact."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=prefix, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _resume_fingerprint(
    prepared: PreparedTraining,
    architecture: FlowArchitecture,
    settings: TrainingSettings,
    source_fingerprints: dict[str, str],
) -> str:
    def groups_sha256(groups: tuple[str, ...]) -> str:
        encoded = json.dumps(groups, separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    identity = {
        "schema": TRAINING_RESUME_SCHEMA,
        "dataset_id": prepared.dataset_id,
        "manifest_sha256": prepared.manifest_sha256,
        "fit_count": len(prepared.fit),
        "validation_count": len(prepared.validation),
        "fit_groups_sha256": groups_sha256(prepared.fit_groups),
        "validation_groups_sha256": groups_sha256(prepared.validation_groups),
        "guidance": prepared.guidance,
        "horizon": prepared.horizon,
        "dt": prepared.dt,
        "footprint_radius": prepared.footprint_radius,
        "architecture": architecture.to_record(),
        "settings": asdict(settings),
        "source_sha256": source_fingerprints,
        "torch_version": torch.__version__,
    }
    encoded = json.dumps(
        identity, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _capture_numpy_rng() -> dict:
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "name": name,
        "keys": keys.tolist(),
        "position": position,
        "has_gauss": has_gauss,
        "cached_gaussian": cached_gaussian,
    }


def _restore_numpy_rng(state: dict) -> None:
    np.random.set_state((
        state["name"],
        np.asarray(state["keys"], dtype=np.uint32),
        state["position"],
        state["has_gauss"],
        state["cached_gaussian"],
    ))


def _write_resume_checkpoint(path: Path, state: dict) -> None:
    _publish_torch_artifact(path, state, prefix=".training-resume.")


def _load_resume_checkpoint(path: Path, fingerprint: str) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "schema", "fingerprint", "epoch", "early_stopped", "model_state",
        "optimizer_state", "schedule_state", "generator_state", "python_rng_state",
        "numpy_rng_state", "torch_rng_state", "cuda_rng_state", "history",
        "best_loss", "best_mse", "best_epoch", "best_state", "stale",
        "elapsed_seconds",
    }
    if not isinstance(state, dict) or set(state) != required or (
        state["schema"] != TRAINING_RESUME_SCHEMA
        or state["fingerprint"] != fingerprint
    ):
        raise ValueError("Resume checkpoint does not match this training run")
    if type(state["epoch"]) is not int or state["epoch"] < 1 or (
        type(state["early_stopped"]) is not bool
        or type(state["best_epoch"]) is not int
        or type(state["stale"]) is not int
        or not isinstance(state["history"], list)
        or len(state["history"]) != state["epoch"]
        or not isinstance(state["model_state"], dict)
        or not isinstance(state["best_state"], dict)
        or not isinstance(state["optimizer_state"], dict)
        or not isinstance(state["schedule_state"], dict)
        or not isinstance(state["generator_state"], torch.Tensor)
        or not isinstance(state["torch_rng_state"], torch.Tensor)
        or not np.isfinite(state["best_loss"])
        or not np.isfinite(state["best_mse"])
        or not np.isfinite(state["elapsed_seconds"])
        or state["elapsed_seconds"] < 0
    ):
        raise ValueError("Resume checkpoint has invalid training state")
    return state


def run_flow_training(
    prepared: PreparedTraining,
    architecture: FlowArchitecture,
    settings: TrainingSettings,
    output: Path,
    *,
    resume_from: Path | None = None,
    dynamics: DynamicLoss | None = None,
) -> dict:
    """Train or resume one model from the selected expert training split.

    Saves a restricted, resumable training state every five epochs. Output owns
    weights.pt (strict safe state_dict), metadata.json and history.json when complete.
    """
    if settings.dynamic_weight:
        if not isinstance(architecture, SDFArchitecture) or dynamics is None:
            raise ValueError("Dynamic regularization is restricted to configured local SDF training")
        if (dynamics.config.dataset.horizon, dynamics.config.dataset.dt) != (architecture.horizon, architecture.dt):
            raise ValueError("Dynamic loss physical indexing differs from architecture")
    if (architecture.horizon, architecture.dt) != (prepared.horizon, prepared.dt):
        raise ValueError("Architecture differs from expert physical indexing")
    if resume_from is not None and not resume_from.is_file():
        raise ValueError(f"Resume checkpoint does not exist: {resume_from}")
    if output.exists():
        if not output.is_dir():
            raise ValueError("Training output must be a directory")
        existing = {item.name for item in output.iterdir()}
        if existing and resume_from is None and existing != {"progress.json"}:
            raise ValueError("Training output is nonempty; provide a resume checkpoint")
        if existing - {"progress.json", "training-resume.pt", "weights.pt", "history.json"}:
            raise ValueError("Training output contains unexpected or completed artifacts")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _write_training_progress(output, {
        "schema": "trajectory-flow-progress-v1",
        "state": "preparing",
        "fit_targets": len(prepared.fit),
        "validation_targets": len(prepared.validation),
        "epochs": settings.epochs,
        "device": settings.device,
    })
    source_dir = Path(__file__).parent
    source_names = ("model.py", "data.py", "train.py", "sample.py", "representation.py", "focused_loss.py")
    sdf = isinstance(architecture, SDFArchitecture)
    continuous = isinstance(architecture, ContinuousSDFArchitecture)
    if continuous:
        if settings.dynamic_weight:
            raise ValueError("Continuous spline currently supports FM-only training")
        source_names += ("continuous_local_sdf.py",)
    if sdf:
        if any((settings.focus_weight, settings.clearance_weight,
                settings.rollout_focus_weight, settings.rollout_clearance_weight)):
            raise ValueError("SDF training requires the nominal flow-matching objective")
        source_names += ("local_sdf_model.py", "generate_local_scenes.py",
                         "read_local_dataset.py", "local_dataset_config.py", "format_local_dataset.py")
    if settings.dynamic_weight:
        source_names += ("dynamic_loss.py",)
    fingerprints = {name: calculate_file_sha256(source_dir / name) for name in source_names}
    resume_fingerprint = _resume_fingerprint(
        prepared, architecture, settings, fingerprints
    )
    if settings.dynamic_weight:
        resume_fingerprint = hashlib.sha256((resume_fingerprint + json.dumps({
            "config": asdict(dynamics.config), "velocity_tolerance": dynamics.velocity_tolerance,
            "steering_tolerance": dynamics.steering_tolerance,
        }, sort_keys=True)).encode()).hexdigest()
    torch.set_num_threads(settings.threads)
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    random.seed(settings.seed)
    if any(row.track != architecture.track for row in (*prepared.fit, *prepared.validation)):
        raise ValueError("Training scene track differs from model fixed-track geometry")
    model_type = (ContinuousSDFTrajectoryFlowModel if continuous else
                  SDFTrajectoryFlowModel if sdf else TrajectoryFlowModel)
    model = model_type(architecture, prepared.guidance).to(settings.device)
    model.set_normalization(
        np.stack([row.target for row in prepared.fit]),
        [row.context for row in prepared.fit],
    )
    # Fixed contexts/labels: project paths to spline coordinates once, not per epoch.
    fit_latents = model.normalize(
        torch.as_tensor(np.stack([row.target for row in prepared.fit])),
        [row.context for row in prepared.fit],
    ).detach()
    validation_latents = model.normalize(
        torch.as_tensor(np.stack([row.target for row in prepared.validation])),
        [row.context for row in prepared.validation],
    ).detach()
    geometry_options = dict(
        footprint_radius=prepared.footprint_radius,
        clearance_margin_m=settings.clearance_margin_m,
        focus_sigma_m=settings.focus_sigma_m,
    )
    fit_geometry = prepare_loss_geometry(model, prepared.fit, fit_latents, **geometry_options)
    validation_geometry = prepare_loss_geometry(
        model, prepared.validation, validation_latents, **geometry_options
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.epochs)
    generator = torch.Generator(device="cpu").manual_seed(settings.seed + 1)
    history, best_loss, best_mse, best_epoch, best_state, stale = (
        [], float("inf"), float("inf"), 0, None, 0
    )
    start_epoch, elapsed_before_resume, resume_early_stopped = 0, 0.0, False
    if resume_from is not None:
        resume = _load_resume_checkpoint(resume_from, resume_fingerprint)
        if resume["epoch"] > settings.epochs or (
            settings.device == "cuda" and not isinstance(resume["cuda_rng_state"], list)
        ):
            raise ValueError("Resume checkpoint is incompatible with the requested run")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        schedule.load_state_dict(resume["schedule_state"])
        generator.set_state(resume["generator_state"])
        random.setstate(resume["python_rng_state"])
        _restore_numpy_rng(resume["numpy_rng_state"])
        torch.set_rng_state(resume["torch_rng_state"])
        if settings.device == "cuda":
            torch.cuda.set_rng_state_all(resume["cuda_rng_state"])
        history = resume["history"]
        best_loss = float(resume["best_loss"])
        best_mse = float(resume["best_mse"])
        best_epoch = resume["best_epoch"]
        best_state = resume["best_state"]
        stale = resume["stale"]
        start_epoch = resume["epoch"]
        elapsed_before_resume = float(resume["elapsed_seconds"])
        resume_early_stopped = resume["early_stopped"]
    latest_checkpoint_epoch = start_epoch
    _write_training_progress(output, {
        "schema": "trajectory-flow-progress-v1",
        "state": "training",
        "fit_targets": len(prepared.fit),
        "validation_targets": len(prepared.validation),
        "epochs": settings.epochs,
        "device": settings.device,
        "epoch": start_epoch,
        "resume_checkpoint_epoch": latest_checkpoint_epoch,
        "elapsed_seconds": elapsed_before_resume,
    })
    print(
        ("Resuming" if resume_from is not None else "Training blank")
        + " trajectory flow field: "
        f"{len(prepared.fit)} fit targets, {len(prepared.validation)} validation targets, "
        f"starting at epoch {start_epoch}/{settings.epochs} on {settings.device}.",
        flush=True,
    )
    for epoch in (() if resume_early_stopped else range(start_epoch + 1, settings.epochs + 1)):
        dynamic_scale = min(1.0, max(0, epoch - settings.dynamic_start_epoch) /
                            max(1, settings.dynamic_warmup_epochs))
        (train_total, train_mse, train_focus, train_clearance,
         train_rollout_focus, train_rollout_clearance, *train_dynamic) = _epoch_loss(
            model, prepared.fit, fit_latents, fit_geometry, settings, generator, optimizer, dynamics, dynamic_scale
        )
        # The same held-out (x0,t) stream each epoch makes selection comparable.
        validation_generator = torch.Generator(device="cpu").manual_seed(settings.seed + 2)
        (validation_total, validation_mse, validation_focus, validation_clearance,
         validation_rollout_focus, validation_rollout_clearance, *validation_dynamic) = _epoch_loss(
            model, prepared.validation, validation_latents, validation_geometry,
            settings, validation_generator, None, dynamics, 1.0,
        )
        if not all(np.isfinite(value) for value in (
            validation_total, validation_mse, validation_focus, validation_clearance,
            validation_rollout_focus, validation_rollout_clearance, *validation_dynamic
        )):
            raise ValueError("Nonfinite held-out flow loss")
        history.append({
            "epoch": epoch, "train_mse": train_mse, "validation_mse": validation_mse,
            "train_objective": train_total, "validation_objective": validation_total,
            "train_focus_m2": train_focus, "validation_focus_m2": validation_focus,
            "train_clearance_m2": train_clearance, "validation_clearance_m2": validation_clearance,
            "train_rollout_focus_m2": train_rollout_focus,
            "validation_rollout_focus_m2": validation_rollout_focus,
            "train_rollout_clearance_m2": train_rollout_clearance,
            "validation_rollout_clearance_m2": validation_rollout_clearance,
        })
        if settings.dynamic_weight:
            history[-1]["dynamic_weight_effective"] = settings.dynamic_weight * dynamic_scale
            for split, values in (("train", train_dynamic), ("validation", validation_dynamic)):
                history[-1].update({split + "_dynamic_" + name: value for name, value in
                                    zip(("loss", *settings.dynamic_penalty_names), values, strict=True)})
        if validation_total < best_loss - 1e-8:
            best_loss, best_mse, best_epoch, stale = validation_total, validation_mse, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        schedule.step()
        elapsed = elapsed_before_resume + time.perf_counter() - started
        early_stopped = stale >= settings.patience
        if (
            epoch % TRAINING_CHECKPOINT_INTERVAL_EPOCHS == 0
            or epoch == settings.epochs
            or early_stopped
        ):
            resume_state = {
                "schema": TRAINING_RESUME_SCHEMA,
                "fingerprint": resume_fingerprint,
                "epoch": epoch,
                "early_stopped": early_stopped,
                "model_state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "optimizer_state": optimizer.state_dict(),
                "schedule_state": schedule.state_dict(),
                "generator_state": generator.get_state(),
                "python_rng_state": random.getstate(),
                "numpy_rng_state": _capture_numpy_rng(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all() if settings.device == "cuda" else None
                ),
                "history": history,
                "best_loss": best_loss,
                "best_mse": best_mse,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "stale": stale,
                "elapsed_seconds": elapsed,
            }
            _write_resume_checkpoint(output / "training-resume.pt", resume_state)
            latest_checkpoint_epoch = epoch
        _write_training_progress(output, {
            "schema": "trajectory-flow-progress-v1",
            "state": "training",
            "fit_targets": len(prepared.fit),
            "validation_targets": len(prepared.validation),
            "epochs": settings.epochs,
            "device": settings.device,
            "epoch": epoch,
            "resume_checkpoint_epoch": latest_checkpoint_epoch,
            "train_mse": train_mse,
            "validation_mse": validation_mse,
            "validation_objective": validation_total,
            "best_epoch": best_epoch,
            "elapsed_seconds": elapsed,
        })
        print(
            f"Flow epoch {epoch}/{settings.epochs}: train_mse={train_mse:.6g}, "
            f"validation_mse={validation_mse:.6g}, "
            f"validation_objective={validation_total:.6g}, best={best_loss:.6g} "
            f"(epoch {best_epoch}, stale {stale}/{settings.patience}, "
            f"elapsed {elapsed:.1f}s).",
            flush=True,
        )
        if early_stopped:
            print("Flow training stopped early: validation patience exhausted.", flush=True)
            break
    if best_state is None:
        raise ValueError("Training produced no valid checkpoint")
    model.load_state_dict(best_state, strict=True)
    weights = output / "weights.pt"
    _publish_weights(weights, best_state)
    digest = calculate_file_sha256(weights)
    if any(calculate_file_sha256(source_dir / name) != checksum
           for name, checksum in fingerprints.items()):
        raise ValueError("Model source changed during training")
    revision = hashlib.sha256(json.dumps({
        "weights": digest, "architecture": architecture.to_record(),
        "guidance": prepared.guidance, "source_sha256": fingerprints,
    }, sort_keys=True).encode()).hexdigest()
    model.freeze(revision)
    metadata = {
        "schema": "trajectory-flow-checkpoint-v1",
        "model_revision": revision,
        "weights_sha256": digest,
        "architecture": architecture.to_record(),
        "guidance": prepared.guidance,
        "dataset_id": prepared.dataset_id,
        "expert_manifest_sha256": prepared.manifest_sha256,
        "fit_groups": prepared.fit_groups,
        "validation_groups": prepared.validation_groups,
        "fit_targets": len(prepared.fit),
        "validation_targets": len(prepared.validation),
        "settings": asdict(settings),
        "training_checkpoint_interval_epochs": TRAINING_CHECKPOINT_INTERVAL_EPOCHS,
        "seed": settings.seed,
        "best_epoch": best_epoch,
        "best_validation_mse": best_mse,
        "best_validation_objective": best_loss,
        "epochs_run": len(history),
        "flow_coupling": "endpoints fixed; spline q0~N(0,I), t~U(0,1), qt=(1-t)*q0+t*q1, u=q1-q0; G=0",
        "geometric_objective": (
            "nominal flow matching; optional training-only derivative matching or bicycle penalties" if sdf else
            "conditioned one-step clean estimate; local path MSE and risk-window "
            "swept clearance; optional differentiable Heun rollout on a seeded "
            "conditioned subset with the same local losses"
        ),
        "normalization": "fit-groups only; spline coefficient and ego moments; buffers in state_dict",
        "source_sha256": fingerprints,
        "torch_version": torch.__version__,
    }
    if settings.dynamic_weight:
        metadata["dynamic_config"] = asdict(dynamics.config)
        metadata["dynamic_initial_tolerances"] = {
            "velocity": dynamics.velocity_tolerance, "steering": dynamics.steering_tolerance,
        }
    # Full metadata is written last, acting as a completion marker.
    write_json(output / "history.json", history)
    write_json(output / "metadata.json", metadata)
    _write_training_progress(output, {
        "schema": "trajectory-flow-progress-v1",
        "state": "complete",
        "fit_targets": len(prepared.fit),
        "validation_targets": len(prepared.validation),
        "epochs": settings.epochs,
        "epoch": len(history),
        "best_epoch": best_epoch,
        "best_validation_mse": best_mse,
        "resume_checkpoint_epoch": latest_checkpoint_epoch,
        "elapsed_seconds": elapsed_before_resume + time.perf_counter() - started,
    })
    print(
        "Trajectory flow training complete: "
        f"best epoch {best_epoch}, validation_mse={best_mse:.6g}, "
        f"validation_objective={best_loss:.6g}, "
        f"{len(history)} epochs, "
        f"{elapsed_before_resume + time.perf_counter() - started:.1f}s elapsed.",
        flush=True,
    )
    return dict(metadata, model=model)


def load_flow_checkpoint(directory: Path, *, expected_sha256: str, device: str = "cpu") -> TrajectoryFlowModel:
    """Reconstruct a trusted model and verify weights without unpickling modules."""
    path = directory / "metadata.json"
    with path.open("rb") as stream:
        raw = stream.read(MAX_CHECKPOINT_METADATA_BYTES + 1)
    if len(raw) > MAX_CHECKPOINT_METADATA_BYTES:
        raise ValueError("Checkpoint metadata exceeds 1 MiB")
    metadata = json.loads(raw.decode("utf-8"))
    if metadata.get("schema") != "trajectory-flow-checkpoint-v1" or (
        metadata.get("weights_sha256") != expected_sha256 or len(expected_sha256) != 64
    ):
        raise ValueError("Checkpoint identity mismatch")
    weights = directory / "weights.pt"
    if calculate_file_sha256(weights) != expected_sha256:
        raise ValueError("Checkpoint weight checksum mismatch")
    fingerprints = metadata["source_sha256"]
    source_dir = Path(__file__).parent
    old_sources = {"model.py", "data.py", "train.py", "sample.py", "representation.py"}
    expected_sources = old_sources | {"focused_loss.py"}
    # data.py, train.py and focused_loss.py do not participate in frozen inference.
    runtime_sources = {"model.py", "sample.py", "representation.py"}
    sdf = "grid" in metadata["architecture"]
    continuous = "boundary_mode" in metadata["architecture"]
    if continuous and not sdf:
        raise ValueError("Continuous checkpoint requires local SDF architecture")
    if sdf:
        runtime_sources |= {"local_sdf_model.py", "generate_local_scenes.py"}
        expected_sources |= {"local_sdf_model.py", "generate_local_scenes.py",
                             "read_local_dataset.py", "local_dataset_config.py", "format_local_dataset.py"}
    if continuous:
        runtime_sources.add("continuous_local_sdf.py")
        expected_sources.add("continuous_local_sdf.py")
    allowed_sources = (expected_sources, expected_sources | {"dynamic_loss.py"}) if sdf else (old_sources, expected_sources)
    # Accept only the exact audited predecessor/current file pair (LF/CRLF)
    # for legacy full-knot SDF inference. All other runtime checks stay strict.
    legacy_sdf = (sdf and metadata["architecture"]["knots"] == metadata["architecture"]["horizon"] - 1
                  and fingerprints.get("local_sdf_model.py") in {
                      "fc28fef7f615d5b296bcf7352611ef0796597ccb9a66ca6d3dd95007f0e6f0ab",
                      "7aa74e9ea52b930f086ebd1cc49f1069693a30914463cc8fa988d6be36bfcde7",
                  } and calculate_file_sha256(source_dir / "local_sdf_model.py") in {
                      "e9256173ba559d641f525194f2d97890ffe1fe7f93ac57e60abecb0276d85a55",
                      "fddd27701b9661d75b86d65c0662a6ab556394269ebb4e7f6263e6b6c822def0",
                  })
    if set(fingerprints) not in allowed_sources or any(
        calculate_file_sha256(source_dir / name) != fingerprints[name]
        for name in runtime_sources if not (legacy_sdf and name == "local_sdf_model.py")
    ):
        raise ValueError("Model implementation changed; recalibrate and retrain")
    revision = hashlib.sha256(json.dumps({
        "weights": expected_sha256, "architecture": metadata["architecture"],
        "guidance": metadata["guidance"], "source_sha256": fingerprints,
    }, sort_keys=True).encode()).hexdigest()
    if metadata.get("model_revision") != revision:
        raise ValueError("Model revision mismatch")
    architecture_type = (ContinuousSDFArchitecture if continuous else
                         SDFArchitecture if sdf else FlowArchitecture)
    model_type = (ContinuousSDFTrajectoryFlowModel if continuous else
                  SDFTrajectoryFlowModel if sdf else TrajectoryFlowModel)
    model = model_type(
        architecture_type(**metadata["architecture"]), metadata["guidance"], revision=revision
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.to(device).freeze(revision)
    return model
