"""Projected preconditioned gradient and prevalidated frequency continuation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ..physics.grid import immutable_array, integer, positive
from .objective import FWIObjective
from .preprocess import BandFilter, DataTransform


@dataclass(frozen=True)
class Iteration:
    iteration: int
    objective: float
    data: float
    regularization: float
    stationarity: float | None
    step: float
    backtracks: int
    forward_calls: int
    adjoint_calls: int


@dataclass(frozen=True)
class Trial:
    iteration: int
    attempt: int
    step: float
    slope: float | None
    objective: float | None
    status: str
    forward_calls: int
    adjoint_calls: int
    detail: str | None = None


@dataclass(frozen=True)
class InversionResult:
    theta: np.ndarray
    history: tuple[Iteration, ...]
    status: str
    forward_calls: int
    adjoint_calls: int
    trials: tuple[Trial, ...] = ()
    failure_reason: str | None = None
    wavefield_mode: str = "full"
    recomputation_forwards: int = 0


FAILURE_STATUSES = frozenset({"line_search_failed", "no_descent_direction", "numerical_failure"})


@dataclass(frozen=True)
class Stage:
    high_hz: float | None
    iterations: int
    max_forward: int
    alpha: float = 0.0
    low_hz: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "iterations", integer(self.iterations, "iterations", 0))
        object.__setattr__(self, "max_forward", integer(self.max_forward, "max_forward", 1))
        for name in ("low_hz", "high_hz"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, positive(value, name))
        if self.low_hz is not None and self.high_hz is not None and self.low_hz >= self.high_hz:
            raise ValueError("ordered low/high cutoffs required")
        a = float(self.alpha)
        if not math.isfinite(a) or a < 0:
            raise ValueError("invalid regularization weight")
        object.__setattr__(self, "alpha", a)


@dataclass(frozen=True)
class StageResult:
    stage: Stage
    result: InversionResult


def _validated_options(
    objective,
    *,
    iterations=20,
    max_forward=80,
    max_adjoint=None,
    max_change=0.08,
    tolerance=1e-7,
    armijo=1e-4,
    max_backtracks=15,
    precondition=True,
    illumination_floor=0.05,
):
    iterations = integer(iterations, "iterations", 0)
    max_forward = integer(max_forward, "max_forward", 1)
    max_adjoint = iterations + 1 if max_adjoint is None else integer(max_adjoint, "max_adjoint", 1)
    if max_forward < 1 + objective.gradient_forward_cost:
        raise ValueError(
            "forward budget cannot cover initial objective and required gradient recomputation"
        )
    max_backtracks = integer(max_backtracks, "max_backtracks", 0)
    max_change, tolerance = positive(max_change, "max_change"), positive(tolerance, "tolerance")
    if not 0 < armijo < 1 or not 0 < illumination_floor <= 1:
        raise ValueError("invalid line search or illumination setting")
    if not isinstance(precondition, bool):
        raise ValueError("precondition must be boolean")
    return (
        iterations,
        max_forward,
        max_adjoint,
        max_change,
        tolerance,
        armijo,
        max_backtracks,
        precondition,
        illumination_floor,
    )


def projected_gradient(
    objective: FWIObjective,
    initial,
    *,
    iterations=20,
    max_forward=80,
    max_adjoint=None,
    max_change=0.08,
    tolerance=1e-7,
    armijo=1e-4,
    max_backtracks=15,
    precondition=True,
    illumination_floor=0.05,
):
    """Bounded Armijo descent including rejected trial and recomputation counts.

    Counts are attempted whole-survey equivalents. Full mode retains accepted
    state plus at most one trial tape; shotwise mode recomputes one survey in
    the gradient pass, and this forward work is charged explicitly.
    """
    (
        iterations,
        max_forward,
        max_adjoint,
        max_change,
        tolerance,
        armijo,
        max_backtracks,
        precondition,
        illumination_floor,
    ) = _validated_options(
        objective,
        iterations=iterations,
        max_forward=max_forward,
        max_adjoint=max_adjoint,
        max_change=max_change,
        tolerance=tolerance,
        armijo=armijo,
        max_backtracks=max_backtracks,
        precondition=precondition,
        illumination_floor=illumination_floor,
    )
    lo, hi = objective.bounds
    theta = objective.validate(initial).copy()
    cost = objective.gradient_forward_cost
    evaluation = objective.evaluate(theta, save=True)
    forward_calls, adjoint_calls, recomputation_forwards = 1, 0, 0
    history = []
    trials = []
    last_step, last_backtracks = 0.0, 0
    status = "iteration_limit"
    reason = None
    for k in range(iterations + 1):
        forward_calls += cost
        recomputation_forwards += cost
        adjoint_calls += 1
        try:
            grad_info = objective.gradient(evaluation, illumination=precondition)
        except FloatingPointError as exc:
            status = "numerical_failure"
            reason = str(exc)
            history.append(
                Iteration(
                    k,
                    evaluation.value,
                    evaluation.data_value,
                    evaluation.reg_value,
                    None,
                    last_step,
                    last_backtracks,
                    forward_calls,
                    adjoint_calls,
                )
            )
            break
        grad, illum = grad_info if precondition else (grad_info, None)
        stationarity = float(
            np.linalg.norm(theta - np.clip(theta - grad, lo, hi)) / np.sqrt(theta.size)
        )
        history.append(
            Iteration(
                k,
                evaluation.value,
                evaluation.data_value,
                evaluation.reg_value,
                stationarity,
                last_step,
                last_backtracks,
                forward_calls,
                adjoint_calls,
            )
        )
        if stationarity <= tolerance:
            status = "stationary"
            break
        if k == iterations:
            break
        # Reserve the recomputation and adjoint needed for an accepted trial.
        if forward_calls + 1 + cost > max_forward or adjoint_calls >= max_adjoint:
            status = "evaluation_budget"
            break
        direction = -grad
        if illum is not None and float(np.max(illum)) > 0:
            direction = direction / np.sqrt(illum / np.max(illum) + illumination_floor)
        peak = float(np.max(np.abs(direction)))
        if peak == 0 or not math.isfinite(peak):
            status = "no_descent_direction"
            reason = "preconditioned direction has zero or nonfinite norm"
            break
        step = max_change / peak
        if not math.isfinite(step):
            status = "numerical_failure"
            reason = "nonfinite initial trial step"
            break
        accepted = False
        for backtracks in range(max_backtracks + 1):
            if forward_calls + 1 + cost > max_forward:
                status = "evaluation_budget"
                break
            trial = np.clip(theta + step * direction, lo, hi)
            delta = trial - theta
            slope = float(np.vdot(grad, delta).real)
            if not np.any(delta) or not math.isfinite(slope) or slope >= 0:
                trials.append(
                    Trial(
                        k,
                        backtracks,
                        step,
                        slope if math.isfinite(slope) else None,
                        None,
                        "not_descent",
                        forward_calls,
                        adjoint_calls,
                    )
                )
                step *= 0.5
                continue
            forward_calls += 1
            try:
                candidate = objective.evaluate(trial, save=True)
            except FloatingPointError as exc:
                trials.append(
                    Trial(
                        k,
                        backtracks,
                        step,
                        slope,
                        None,
                        "nonfinite",
                        forward_calls,
                        adjoint_calls,
                        str(exc),
                    )
                )
                step *= 0.5
                continue
            accepted = (
                candidate.value <= evaluation.value + armijo * slope
                and candidate.value < evaluation.value
            )
            trials.append(
                Trial(
                    k,
                    backtracks,
                    step,
                    slope,
                    candidate.value,
                    "accepted" if accepted else "armijo_rejected",
                    forward_calls,
                    adjoint_calls,
                )
            )
            if accepted:
                theta, evaluation = trial, candidate
                last_step, last_backtracks = step, backtracks
                del candidate
                break
            # Do not hold a previous rejected tape while allocating the next.
            del candidate
            step *= 0.5
        if not accepted:
            if status != "evaluation_budget":
                status = "line_search_failed"
                reason = "no trial satisfied the projected Armijo condition"
            break
    return InversionResult(
        immutable_array(theta),
        tuple(history),
        status,
        forward_calls,
        adjoint_calls,
        tuple(trials),
        reason,
        objective.wavefield_mode,
        recomputation_forwards,
    )


def validate_frequency_schedule(stages, nt, dt):
    stages = tuple(stages)
    if not stages or not all(isinstance(s, Stage) for s in stages):
        raise ValueError("nonempty sequence of Stage objects required")
    cutoffs = [math.inf if s.high_hz is None else s.high_hz for s in stages]
    if any(b <= a for a, b in pairwise(cutoffs)):
        raise ValueError("high cutoffs must increase strictly (full band last)")
    for stage in stages:
        BandFilter(nt, dt, low_hz=stage.low_hz, high_hz=stage.high_hz)
    return stages


def prepare_multiscale(
    solver,
    observed,
    initial,
    stages,
    *,
    reference_velocity,
    velocity_bounds,
    reference_model,
    taper_fraction=0.05,
    mute=None,
    balance=False,
    rms_floor=0.1,
    wavefield_mode="auto",
    **optimizer_options,
):
    """Validate every band, observed energy, constraints, storage and budget before any solve."""
    stages = validate_frequency_schedule(stages, solver.nt, solver.dt)
    prepared = []
    for stage in stages:
        transform = DataTransform(
            observed,
            solver.dt,
            low_hz=stage.low_hz,
            high_hz=stage.high_hz,
            taper_fraction=taper_fraction,
            mute=mute,
            balance=balance,
            rms_floor=rms_floor,
        )
        objective = FWIObjective(
            solver,
            observed,
            transform,
            reference_velocity=reference_velocity,
            velocity_bounds=velocity_bounds,
            reference_model=reference_model,
            alpha=stage.alpha,
            wavefield_mode=wavefield_mode,
        )
        objective.validate(initial)
        _validated_options(
            objective,
            iterations=stage.iterations,
            max_forward=stage.max_forward,
            **optimizer_options,
        )
        prepared.append((stage, objective))
    return tuple(prepared)


def run_prepared_multiscale(prepared, initial, **optimizer_options):
    """Execute prevalidated objectives, retaining all stage outcomes."""
    prepared = tuple(prepared)
    if not prepared:
        raise ValueError("nonempty prepared schedule required")
    # Recheck the actual options supplied at execution; callers may have
    # changed them since preparing the objectives.
    for stage, objective in prepared:
        objective.validate(initial)
        _validated_options(
            objective,
            iterations=stage.iterations,
            max_forward=stage.max_forward,
            **optimizer_options,
        )
    theta = initial
    output = []
    for stage, objective in prepared:
        result = projected_gradient(
            objective,
            theta,
            iterations=stage.iterations,
            max_forward=stage.max_forward,
            **optimizer_options,
        )
        output.append(StageResult(stage, result))
        theta = result.theta
        if result.status in FAILURE_STATUSES:
            break
    return tuple(output)


def multiscale_inversion(
    solver,
    observed,
    initial,
    stages,
    *,
    reference_velocity,
    velocity_bounds,
    reference_model,
    taper_fraction=0.05,
    mute=None,
    balance=False,
    rms_floor=0.1,
    wavefield_mode="auto",
    **optimizer_options,
):
    prepared = prepare_multiscale(
        solver,
        observed,
        initial,
        stages,
        reference_velocity=reference_velocity,
        velocity_bounds=velocity_bounds,
        reference_model=reference_model,
        taper_fraction=taper_fraction,
        mute=mute,
        balance=balance,
        rms_floor=rms_floor,
        wavefield_mode=wavefield_mode,
        **optimizer_options,
    )
    return run_prepared_multiscale(prepared, initial, **optimizer_options)
