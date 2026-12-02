"""One immutable set of FWI objectives, reused for every admissible start."""

from __future__ import annotations

import numpy as np

from ..inversion import DataTransform, FWIObjective, theta_to_velocity, velocity_to_theta
from ..inversion.convergence import converged_lbfgsb
from ..physics.grid import finite_array, immutable_array

FAILURES = frozenset({"optimizer_failure", "numerical_failure"})


def prepare_shared_objectives(
    solver,
    observed,
    reference_velocity_model,
    *,
    reference_velocity,
    velocity_bounds,
    frequencies,
    alpha,
    preprocessing,
):
    """Fit the same transforms and fix a start-independent regularizer reference."""
    freqs = tuple(float(f) for f in frequencies)
    if not freqs or any(b <= a for a, b in zip(freqs[:-1], freqs[1:], strict=True)):
        raise ValueError("strictly increasing nonempty frequencies required")
    ref = immutable_array(velocity_to_theta(reference_velocity_model, reference_velocity))
    return tuple(
        (
            hz,
            FWIObjective(
                solver,
                observed,
                DataTransform(observed, solver.dt, high_hz=hz, **preprocessing),
                reference_velocity=reference_velocity,
                velocity_bounds=velocity_bounds,
                reference_model=ref,
                alpha=alpha,
            ),
        )
        for hz in freqs
    )


def refine_velocity(
    shared_objectives, initial_velocity, *, reference_velocity, options, precondition, progress=None
):
    """Run multiscale continuation from one start, without redefining the objective."""
    stages = tuple(shared_objectives)
    if not stages:
        raise ValueError("shared objectives required")
    theta = velocity_to_theta(
        finite_array(initial_velocity, stages[0][1].solver.grid.shape, "initial velocity"),
        reference_velocity,
    )
    # All stages have exactly the original reference/bounds, not the initial estimate.
    first = stages[0][1]
    if float(reference_velocity) != first.reference_velocity:
        raise ValueError("reference velocity differs from shared objective")
    for _, obj in stages:
        obj.validate(theta)
        if (
            obj.solver is not first.solver
            or obj.bounds != first.bounds
            or obj.m0 != first.m0
            or obj.alpha != first.alpha
            or obj.transform.observed_digest != first.transform.observed_digest
            or not np.array_equal(obj.reference, first.reference)
        ):
            raise ValueError("inconsistent shared stage objective")
    records = []
    for hz, obj in stages:

        def on_progress(row, hz=hz):
            if progress is not None:
                progress(hz, row)

        theta, stage = converged_lbfgsb(
            obj, theta, precondition=precondition, progress=on_progress, **options
        )
        stage["frequency_hz"] = hz
        records.append(stage)
        if progress is not None:
            progress(hz, stage)
        if stage["status"] in FAILURES:
            break
    monotonic = all(
        all(
            b["objective"] <= a["objective"] + 1e-12
            for a, b in zip(r["history"][:-1], r["history"][1:], strict=True)
        )
        for r in records
    )
    return theta_to_velocity(theta, reference_velocity), {
        "stages": records,
        "completed_schedule": len(records) == len(stages)
        and all(s["status"] not in FAILURES for s in records),
        "all_accepted_monotonic": monotonic,
        "forward_calls": sum(r["forward_calls"] for r in records),
        "adjoint_calls": sum(r["adjoint_calls"] for r in records),
        "recomputation_forwards": sum(r["recomputation_forwards"] for r in records),
        "seconds": sum(r["seconds"] for r in records),
    }
