"""Fit a one-class safe-set threshold from a frozen signature bank.

The default reserves 200 independent expert episodes for threshold calibration
and uses the other 800 as safe references. This is an offline expert-distribution
rule; it does not establish coverage for a deployed controller or unsafe inputs.
"""

import argparse
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.control.contracts import ProbeBank
from backend.src.control.safe_set import (
    SafeSetRule,
    nearest_safe_reference_distance,
)
from backend.src.detection.calibration import calculate_conformal_cutoff
from backend.src.expert.storage import read_record


def calibrate_safe_set_rule(
    bank_directory: Path,
    output: Path,
    *,
    calibration_count: int = 200,
    alpha: float = 0.05,
    seed: int = 20261127,
) -> dict:
    """Split bank episodes, fit the safe-only cutoff, and publish its rule record."""
    bank_directory, output = bank_directory.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if type(calibration_count) is not int or calibration_count < 1:
        raise ValueError("Calibration count must be a positive integer")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Alpha must lie strictly between zero and one")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")

    bank_manifest = read_record(bank_directory / "manifest.json")
    artifact_name = bank_manifest.get("artifact")
    if (
        bank_manifest.get("schema") != "safe-trajectory-signature-bank-v1"
        or bank_manifest.get("status") != "complete"
        or bank_manifest.get("safety_label_source")
        != "run_expert_validation recomputed from target states and controls"
        or artifact_name != "safe_signature_bank.npz"
    ):
        raise ValueError("Unsupported or incomplete safe signature bank")
    bank_path = bank_directory / artifact_name
    if calculate_file_sha256(bank_path) != bank_manifest.get("artifact_sha256"):
        raise ValueError("Safe signature bank checksum mismatch")

    with np.load(bank_path, allow_pickle=False) as archive:
        required = {
            "signatures", "probe_states", "probe_times", "probe_episodes",
            "episode_ids", "target_ids", "guidance", "compatibility",
        }
        if not required.issubset(archive.files):
            raise ValueError("Signature bank is missing required arrays")
        signatures = np.asarray(archive["signatures"], dtype=np.float64)
        probe_states = np.asarray(archive["probe_states"], dtype=np.float64)
        probe_times = np.asarray(archive["probe_times"], dtype=np.float64)
        probe_episodes = tuple(archive["probe_episodes"].astype(str).tolist())
        episode_ids = archive["episode_ids"].astype(str)
        target_ids = archive["target_ids"].astype(str)
        guidance = archive["guidance"].astype(str)
        compatibility = archive["compatibility"].astype(str)

    count = len(signatures)
    if (
        signatures.ndim != 3
        or probe_states.ndim != 2
        or signatures.shape[1:] != probe_states.shape
        or probe_times.shape != (len(probe_states),)
        or len(episode_ids) != count
        or len(target_ids) != count
        or len(guidance) != count
        or len(compatibility) != count
        or count != bank_manifest.get("reference_count")
        or len(set(episode_ids.tolist())) != count
        or len(set(target_ids.tolist())) != count
        or not np.isfinite(signatures).all()
        or not np.isfinite(probe_states).all()
        or not np.isfinite(probe_times).all()
        or np.any((probe_times < 0) | (probe_times >= 1))
        or not bank_manifest.get("model_revision")
    ):
        raise ValueError("Malformed or nonfinite signature bank")
    if not 1 <= calibration_count < count:
        raise ValueError("Calibration count must leave at least one safe reference")

    rank = math.ceil((calibration_count + 1) * (1 - alpha))
    if rank > calibration_count:
        raise ValueError("Calibration set is too small for a finite requested cutoff")
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    calibration_indices = np.sort(order[:calibration_count])
    reference_indices = np.sort(order[calibration_count:])
    if set(episode_ids[calibration_indices]) & set(episode_ids[reference_indices]):
        raise ValueError("Calibration and reference episodes overlap")

    probes = ProbeBank(
        probe_states, probe_times, probe_episodes, bank_manifest["model_revision"]
    )
    reference_signatures = signatures[reference_indices]
    calibration_scores = np.asarray(
        [
            nearest_safe_reference_distance(signatures[index], reference_signatures)
            for index in calibration_indices
        ],
        dtype=np.float64,
    )
    threshold = calculate_conformal_cutoff(calibration_scores, alpha)
    if not np.isfinite(calibration_scores).all() or not np.isfinite(threshold):
        raise ValueError("Calibration produced nonfinite scores or threshold")
    rule = SafeSetRule(probes, reference_signatures, threshold)
    acceptance_fraction = float(np.mean(calibration_scores <= rule.threshold))

    manifest = {
        "schema": "safe-trajectory-set-rule-v1",
        "status": "complete",
        "parent_bank": str(bank_path),
        "parent_bank_sha256": bank_manifest["artifact_sha256"],
        "parent_bank_manifest_sha256": calculate_file_sha256(
            bank_directory / "manifest.json"
        ),
        "model_revision": bank_manifest["model_revision"],
        "checkpoint_weights_sha256": bank_manifest["checkpoint_weights_sha256"],
        "probe_count": len(probe_states),
        "reference_count": len(reference_indices),
        "calibration_count": len(calibration_indices),
        "reference_indices": reference_indices.tolist(),
        "reference_episode_ids": episode_ids[reference_indices].tolist(),
        "reference_target_ids": target_ids[reference_indices].tolist(),
        "calibration_indices": calibration_indices.tolist(),
        "calibration_episode_ids": episode_ids[calibration_indices].tolist(),
        "calibration_target_ids": target_ids[calibration_indices].tolist(),
        "calibration_scores": calibration_scores.tolist(),
        "alpha": float(alpha),
        "finite_sample_rank_one_based": rank,
        "threshold": threshold,
        "score": "minimum RMS field-signature distance to safe references",
        "distance": "rho(q,r) = FrobeniusNorm(q-r) / sqrt(probe_count)",
        "decision": "accept as safe iff score <= threshold; otherwise flag outside safe set",
        "calibration_split_seed": seed,
        "calibration_split": "uniform random episode split from the safe expert bank",
        "calibration_acceptance_fraction": acceptance_fraction,
        "scope": (
            "Offline safe expert-reference novelty rule. Exchangeability is assumed for "
            "future safe expert-reference signatures under the same frozen model and probes. "
            "No unsafe-class recall or deployed-policy coverage claim is made."
        ),
        "design_deviation": {
            "reason": "The user requested threshold calibration using a held-out part of this bank.",
            "compensating_control": (
                "Restrict claims to the expert-reference distribution; use independent "
                "frozen deployed-policy samples before online coverage claims."
            ),
            "owner": "repository maintainers",
            "review_date": "2027-02-26",
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        write_json(staging / "rule.json", manifest)
        os.replace(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_safe_set_rule(rule_path: Path, bank_directory: Path | None = None):
    """Load a rule only when its parent bank and indexed rows still match."""
    rule_path = rule_path.resolve()
    metadata = read_record(rule_path)
    if metadata.get("schema") != "safe-trajectory-set-rule-v1" or (
        metadata.get("status") != "complete"
    ):
        raise ValueError("Unsupported or incomplete safe-set rule")
    if bank_directory is None:
        bank_path = Path(metadata["parent_bank"])
        bank_directory = bank_path.parent
    else:
        bank_directory = bank_directory.resolve()
        bank_path = bank_directory / "safe_signature_bank.npz"
    bank_manifest_path = bank_directory / "manifest.json"
    if calculate_file_sha256(bank_manifest_path) != metadata["parent_bank_manifest_sha256"]:
        raise ValueError("Safe-set rule belongs to a different bank manifest")
    bank_manifest = read_record(bank_manifest_path)
    if calculate_file_sha256(bank_path) != metadata["parent_bank_sha256"] or (
        bank_manifest.get("artifact_sha256") != metadata["parent_bank_sha256"]
    ):
        raise ValueError("Safe-set rule parent bank checksum mismatch")

    with np.load(bank_path, allow_pickle=False) as archive:
        signatures = np.asarray(archive["signatures"], dtype=np.float64)
        probes = ProbeBank(
            archive["probe_states"],
            archive["probe_times"],
            tuple(archive["probe_episodes"].astype(str).tolist()),
            metadata["model_revision"],
        )
    indices = np.asarray(metadata["reference_indices"], dtype=np.int64)
    if (
        indices.ndim != 1
        or len(indices) != metadata["reference_count"]
        or len(np.unique(indices)) != len(indices)
        or np.any((indices < 0) | (indices >= len(signatures)))
    ):
        raise ValueError("Safe-set rule has invalid reference indices")
    rule = SafeSetRule(probes, signatures[indices], metadata["threshold"])
    return rule, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bank", type=Path,
        default=Path(".cache/half-distance-safe-signature-bank"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(".cache/half-distance-safe-set-rule"),
    )
    parser.add_argument("--calibration-count", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    manifest = calibrate_safe_set_rule(
        args.bank,
        args.output,
        calibration_count=args.calibration_count,
        alpha=args.alpha,
        seed=args.seed,
    )
    print(
        f"Safe-set threshold={manifest['threshold']:.8g}; "
        f"n_ref={manifest['reference_count']}; n_cal={manifest['calibration_count']}; "
        f"alpha={manifest['alpha']:.3g}; rank={manifest['finite_sample_rank_one_based']}"
    )


if __name__ == "__main__":
    main()
