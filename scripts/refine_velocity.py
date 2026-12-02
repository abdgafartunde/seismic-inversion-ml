"""Refine a learned Vel-A velocity map with multiscale acoustic full-waveform inversion."""

import argparse
import json
from pathlib import Path

import numpy as np

from seismic_inversion_ml.data.paired import GATHER_SHAPE, VELOCITY_SHAPE, sha256_file
from seismic_inversion_ml.hybrid.refinement import prepare_shared_objectives, refine_velocity
from seismic_inversion_ml.inversion.initialization import surface_calibrated_mean
from seismic_inversion_ml.physics.openfwi_numba import NumbaOpenFWISolver


def read_velocity(path):
    values = np.load(path, allow_pickle=False)
    if (
        not isinstance(values, np.ndarray)
        or values.shape != VELOCITY_SHAPE
        or values.dtype.kind != "f"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{path.name}: expected one finite (1,70,70) velocity map in m/s")
    if values.min() < 1500 or values.max() > 4500:
        raise ValueError(f"{path.name}: velocity must be in [1500,4500] m/s")
    return values[0].astype(np.float64)


def waveform_error(solver, velocity, observed):
    synthetic = solver.forward_shotwise(velocity**-2).data
    return float(np.linalg.norm(synthetic - observed) / np.linalg.norm(observed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gather", type=Path, required=True, help="Same input used for prediction")
    parser.add_argument(
        "--prediction", type=Path, required=True, help="Prediction output directory"
    )
    parser.add_argument(
        "--training-mean", type=Path, required=True, help="Training mean velocity .npy"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-evaluations",
        type=int,
        default=12,
        help="Joint evaluations per frequency (minimum two)",
    )
    parser.add_argument(
        "--wavefield-memory-mib",
        type=float,
        default=1024,
        help="Memory allowance for saved wavefields",
    )
    args = parser.parse_args()
    if args.max_evaluations < 2:
        parser.error("--max-evaluations must be at least two")
    receipt = json.loads((args.prediction / "summary.json").read_text())
    prediction = args.prediction / "velocity.npy"
    if (
        sha256_file(args.gather) != receipt["gather_sha256"]
        or sha256_file(prediction) != receipt["velocity_sha256"]
    ):
        raise ValueError("gather or predicted velocity differs from the prediction record")
    nt = receipt["record_nt"]
    if type(nt) is not int or not 250 <= nt <= GATHER_SHAPE[1]:
        raise ValueError("near-offset calibration requires at least 250 recorded time samples")
    raw = np.load(args.gather, mmap_mode="r", allow_pickle=False)
    if not isinstance(raw, np.ndarray) or raw.shape != GATHER_SHAPE or raw.dtype.kind != "f":
        raise ValueError("expected a floating-point (5,1000,70) Vel-A gather")
    observed = raw[:, :nt].astype(np.float64)
    if not np.isfinite(observed).all() or not np.any(observed):
        raise ValueError("expected finite observations with at least one nonzero measurement")
    start = read_velocity(prediction)
    reference, calibration = surface_calibrated_mean(observed, read_velocity(args.training_mean))
    solver = NumbaOpenFWISolver.vel_a(nt=nt, memory_limit_mb=args.wavefield_memory_mib)
    stages = prepare_shared_objectives(
        solver,
        observed,
        reference,
        reference_velocity=2000.0,
        velocity_bounds=(1500.0, 4500.0),
        frequencies=(8.0, 12.0, 18.0),
        alpha=0.01,
        preprocessing={"taper_fraction": 0.05, "balance": True, "rms_floor": 0.2},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "gather_sha256": receipt["gather_sha256"],
        "learned_velocity_sha256": receipt["velocity_sha256"],
        "training_mean_sha256": sha256_file(args.training_mean),
        "record_nt": nt,
        "reference_calibration": calibration,
        "max_evaluations_per_frequency": args.max_evaluations,
        "wavefield_memory_mib": args.wavefield_memory_mib,
        "status": "running",
    }
    summary = args.output / "summary.json"
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    try:
        result, info = refine_velocity(
            stages,
            start,
            reference_velocity=2000.0,
            options={"max_evaluations": args.max_evaluations},
            precondition=True,
        )
        report.update(
            optimization=info,
            initial_relative_waveform_error=waveform_error(solver, start, observed),
            refined_relative_waveform_error=waveform_error(solver, result, observed),
        )
        np.save(args.output / "velocity.npy", result[None])
        report["status"] = (
            "complete"
            if info["completed_schedule"] and info["all_accepted_monotonic"]
            else "failed"
        )
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
