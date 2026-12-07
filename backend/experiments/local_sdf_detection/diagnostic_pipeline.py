"""Run the eight prioritized local-SDF experiments with independent final calibration."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from backend.experiments.local_sdf_detection.diagnostic_analysis import (
    run_diagnostic_analysis,
)
from backend.experiments.local_sdf_detection.diagnostic_inputs import (
    run_diagnostic_inputs,
)
from backend.experiments.local_sdf_detection.fresh_calibration import (
    run_fresh_calibration,
)
from backend.experiments.local_sdf_repair.ungated_diagnostics import (
    run_ungated_diagnostics,
)
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
)
from backend.src.expert.storage import publish_record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-dataset", "dataset", "detection", "checkpoint", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--fresh-count", type=int, default=160)
    parser.add_argument("--seed", type=int, default=2026120708)
    args = parser.parse_args(argv)
    if not 40 <= args.fresh_count <= 2000 or not 0 <= args.seed < 2**32:
        parser.error("Fresh count must be 40..2000 and seed a uint32")
    with threadpool_limits(limits=args.threads):
        detector, cohorts, signatures, safety, forbidden = run_diagnostic_inputs(args)
        try:
            candidate = run_diagnostic_analysis(detector, cohorts, signatures, args.output)
            print("Signature diagnostics complete; starting ungated steering", flush=True)
            strength = run_ungated_diagnostics(detector, signatures, safety, args.output)
            print(f"Frozen detector={candidate['name']}, strength={strength}; starting fresh calibration", flush=True)
            run_fresh_calibration(detector, candidate, strength, safety, forbidden, args.output,
                                  seed=args.seed, count=args.fresh_count)
            detector.inputs.model.assert_frozen()
            sources = [str(p.relative_to(Path.cwd())).replace("\\", "/")
                       for p in Path(__file__).resolve().parent.glob("diagnostic*.py")]
            sources += ["backend/experiments/local_sdf_detection/fresh_calibration.py",
                        "backend/experiments/local_sdf_repair/ungated_diagnostics.py",
                        "backend/experiments/local_sdf_repair/repair_field.py",
                        "backend/src/codre/build_steering_schedules.py"]
            publish_record(args.output / "status.json", {"status": "complete", "stages": list(range(1, 9))})
            publish_record(args.output / "receipt.json", {
                "implementation": calculate_source_fingerprints(sources),
                "outputs": {p.name: calculate_file_sha256(p) for p in args.output.iterdir() if p.is_file()},
            })
        except Exception as exc:
            publish_record(args.output / "status.json", {"status": "failed", "error": str(exc)})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
