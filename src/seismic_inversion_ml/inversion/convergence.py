"""Convergence-driven box-constrained L-BFGS-B, with explicit work accounting."""

from __future__ import annotations

import math
import time

import numpy as np

from ..physics.grid import integer, positive


class _SafetyLimit(Exception):
    pass


def projected_residual(theta, grad, bounds):
    lo, hi = bounds
    p = theta - np.clip(theta - grad, lo, hi)
    return float(np.max(abs(p))), float(np.linalg.norm(p) / np.sqrt(p.size))


def converged_lbfgsb(
    objective,
    initial,
    *,
    max_iterations=120,
    max_evaluations=240,
    max_seconds=600.0,
    gradient_abs_tol=1e-6,
    gradient_relative_tol=0.02,
    plateau_window=10,
    plateau_relative_tol=0.005,
    precondition=True,
    illumination_floor=0.05,
    progress=None,
):
    """L-BFGS-B with unscaled projected-gradient and sustained-objective stopping.

    Every un-cached joint objective/gradient call is charged (including rejected
    line-search points). Stage status separates stationarity, practical plateau,
    and resource stops. A fixed positive variable scaling is optional.
    """
    from scipy.optimize import minimize

    max_iterations = integer(max_iterations, "max_iterations", 1)
    max_evaluations = integer(max_evaluations, "max_evaluations", 2)
    max_seconds = positive(max_seconds, "max_seconds")
    gradient_abs_tol = positive(gradient_abs_tol, "gradient_abs_tol")
    plateau_window = integer(plateau_window, "plateau_window", 2)
    if (
        not 0 < gradient_relative_tol < 1
        or not 0 < plateau_relative_tol < 1
        or not 0 < illumination_floor <= 1
    ):
        raise ValueError("invalid convergence/scaling settings")
    if not isinstance(precondition, bool):
        raise ValueError("precondition must be bool")
    t0 = objective.validate(initial).copy()
    shape = t0.shape
    lo, hi = objective.bounds
    start = time.perf_counter()
    history = []
    evaluations = []
    counts = {"forward": 0, "adjoint": 0, "recomputation": 0}
    last_x = None
    last_value = None
    last_grad = None
    last_row = None
    last_accepted = t0.copy()
    stop = None
    message = None
    scaling = np.ones(shape)

    def evaluate(theta, need_illumination=False):
        nonlocal last_x, last_value, last_grad, last_row
        if last_x is not None and np.array_equal(theta, last_x) and not need_illumination:
            return last_value, last_grad, None, last_row
        if len(evaluations) >= max_evaluations:
            raise _SafetyLimit("evaluation_safety_limit")
        if time.perf_counter() - start > max_seconds:
            raise _SafetyLimit("wall_time_safety_limit")
        counts["forward"] += 1
        ev = objective.evaluate(theta, save=True)
        counts["forward"] += objective.gradient_forward_cost
        counts["recomputation"] += objective.gradient_forward_cost
        counts["adjoint"] += 1
        ans = objective.gradient(ev, illumination=need_illumination)
        grad, illum = ans if need_illumination else (ans, None)
        if not math.isfinite(ev.value) or not np.isfinite(grad).all():
            raise FloatingPointError("nonfinite L-BFGS-B evaluation")
        inf, rms = projected_residual(theta, grad, objective.bounds)
        row = {
            "evaluation": len(evaluations) + 1,
            "objective": ev.value,
            "data": ev.data_value,
            "regularization": ev.reg_value,
            "projected_gradient_inf": inf,
            "projected_gradient_rms": rms,
            "forward_calls": counts["forward"],
            "adjoint_calls": counts["adjoint"],
            "accepted_iteration": None,
        }
        evaluations.append(row)
        last_x, last_value, last_grad, last_row = theta.copy(), ev.value, grad.copy(), row
        del ev
        return last_value, last_grad, illum, row

    # Initial evaluation is both the initial iterate and illumination source.
    value, grad, illum, row = evaluate(t0, precondition)
    if illum is not None and float(np.max(illum)) > 0:
        scaling = 1 / np.sqrt(illum / np.max(illum) + illumination_floor)
        # Overall scale is bounded; dimensionless scaling is held fixed for the stage.
        scaling /= np.min(scaling)
    grad_target = max(gradient_abs_tol, gradient_relative_tol * row["projected_gradient_inf"])
    row["accepted_iteration"] = 0
    history.append(dict(row))
    centre = t0.copy()
    zlo = (lo - centre) / scaling
    zhi = (hi - centre) / scaling
    zero = np.zeros(shape).ravel()

    def unpack(z):
        # Coordinate transformation is exactly affine in the feasible interior.
        return np.clip(centre + scaling * z.reshape(shape), lo, hi)

    def fun(z):
        f, g, _, _ = evaluate(unpack(z))
        return f, (scaling * g).ravel()

    def callback(xk):
        nonlocal last_accepted, stop
        theta = unpack(xk)
        _, _, _, item = evaluate(theta)
        last_accepted = theta.copy()
        item["accepted_iteration"] = len(history)
        history.append(dict(item))
        k = len(history) - 1
        if progress is not None and (k % 10 == 0 or k == 1):
            progress(history[-1])
        if item["projected_gradient_inf"] <= grad_target:
            stop = "projected_gradient_tolerance"
            raise StopIteration
        if k >= plateau_window:
            old = history[-plateau_window - 1]["objective"]
            recent = (old - item["objective"]) / max(abs(old), 1e-15)
            if 0 <= recent <= plateau_relative_tol:
                stop = "objective_plateau"
                raise StopIteration

    scipy_message = "not called"
    scipy_success = None
    if row["projected_gradient_inf"] <= grad_target:
        stop = "projected_gradient_tolerance"
    else:
        try:
            result = minimize(
                fun,
                zero,
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(zlo.ravel(), zhi.ravel(), strict=True)),
                callback=callback,
                options={
                    "maxiter": max_iterations,
                    "maxfun": max_evaluations,
                    "maxls": 25,
                    "maxcor": 12,
                    "ftol": 1e-13,
                    "gtol": 1e-12,
                },
            )
            scipy_message = str(result.message)
            scipy_success = bool(result.success)
            if stop is None:
                if result.nit >= max_iterations:
                    stop = "iteration_safety_limit"
                elif len(evaluations) >= max_evaluations:
                    stop = "evaluation_safety_limit"
                elif result.success:
                    stop = "library_tolerance"
                else:
                    stop = "optimizer_failure"
                    message = scipy_message
            # Last accepted callback is the authoritative feasible state.
            if not np.allclose(unpack(result.x), last_accepted, rtol=0, atol=2e-14):
                # A library stop before any callback must not silently use an
                # unrecorded trial. Return the accepted state with explicit flag.
                if stop not in ("projected_gradient_tolerance", "objective_plateau"):
                    message = (
                        message or ""
                    ) + " library terminal point differs from last recorded accepted iterate"
        except _SafetyLimit as exc:
            stop = str(exc)
        except FloatingPointError as exc:
            stop = "numerical_failure"
            message = str(exc)
    final = history[-1]
    return last_accepted, {
        "status": stop,
        "detail": message,
        "scipy_message": scipy_message,
        "scipy_success": scipy_success,
        "accepted_iterations": len(history) - 1,
        "gradient_target": grad_target,
        "initial_projected_gradient_inf": history[0]["projected_gradient_inf"],
        "final_projected_gradient_inf": final["projected_gradient_inf"],
        "plateau_window": plateau_window,
        "plateau_relative_tol": plateau_relative_tol,
        "initial_objective": history[0]["objective"],
        "final_objective": final["objective"],
        "history": history,
        "evaluations": evaluations,
        "forward_calls": counts["forward"],
        "adjoint_calls": counts["adjoint"],
        "recomputation_forwards": counts["recomputation"],
        "scaling_range": [float(scaling.min()), float(scaling.max())],
        "seconds": time.perf_counter() - start,
    }
