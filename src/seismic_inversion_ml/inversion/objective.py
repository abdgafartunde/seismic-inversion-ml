"""Bounded, scaled squared-slowness least-squares objective."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from ..physics.acoustic import AcousticSolver, ForwardResult
from ..physics.grid import FrozenConfiguration, finite_array, immutable_array, positive
from .preprocess import DataTransform


def velocity_to_theta(velocity, reference_velocity):
    if np.iscomplexobj(velocity):
        raise ValueError("velocity must be real")
    c = np.asarray(velocity, dtype=np.float64)
    ref = positive(reference_velocity, "reference velocity")
    if not np.isfinite(c).all() or (c <= 0).any():
        raise ValueError("velocity must be finite and positive")
    t = (ref / c) ** 2
    if not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("scaled squared slowness is not representable")
    return t


def theta_to_velocity(theta, reference_velocity):
    if np.iscomplexobj(theta):
        raise ValueError("scaled squared slowness must be real")
    t = np.asarray(theta, dtype=np.float64)
    ref = positive(reference_velocity, "reference velocity")
    if not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("scaled squared slowness must be finite and positive")
    c = ref / np.sqrt(t)
    if not np.isfinite(c).all() or (c <= 0).any():
        raise ValueError("velocity is not representable")
    return c


def smoothness(theta_minus_reference, dx, dz):
    """Half mean squared scaled first differences and exact transpose gradient."""
    raw = np.asarray(theta_minus_reference)
    if raw.ndim != 2 or min(raw.shape) < 2:
        raise ValueError("regularizer expects a 2D model with at least two nodes per axis")
    t = finite_array(raw, raw.shape, "regularization model")
    dx, dz = positive(dx, "dx"), positive(dz, "dz")
    h = min(dx, dz)
    a, b = h / dx, h / dz
    gx, gz = a * np.diff(t, axis=1), b * np.diff(t, axis=0)
    nedge = gx.size + gz.size
    value = 0.5 * (np.sum(gx * gx) + np.sum(gz * gz)) / nedge
    grad = np.zeros_like(t)
    grad[:, :-1] -= a * gx / nedge
    grad[:, 1:] += a * gx / nedge
    grad[:-1, :] -= b * gz / nedge
    grad[1:, :] += b * gz / nedge
    return float(value), grad


@dataclass(frozen=True)
class Evaluation:
    value: float
    data_value: float
    reg_value: float
    forward: ForwardResult
    theta: np.ndarray
    _owner: object


class FWIObjective(FrozenConfiguration):
    """J(theta)=0.5||W(F(m0 theta)-d)||²+alpha R(theta-theta_ref)."""

    def __init__(
        self,
        solver: AcousticSolver,
        observed,
        transform: DataTransform,
        *,
        reference_velocity: float,
        velocity_bounds: tuple[float, float],
        reference_model,
        alpha=0.0,
        wavefield_mode="auto",
    ):
        self.solver = solver
        self.observed = immutable_array(finite_array(observed, solver.data_shape, "observations"))
        if transform.shape != solver.data_shape or transform.band.dt != solver.dt:
            raise ValueError("data transform geometry or sampling mismatch")
        if transform.observed_digest != hashlib.sha256(self.observed.tobytes()).hexdigest():
            raise ValueError("data transform must be fitted to these observations")
        self.transform = transform
        cref = positive(reference_velocity, "reference velocity")
        self.reference_velocity, self.m0 = cref, cref**-2
        vmin, vmax = (positive(v, "velocity bounds") for v in velocity_bounds)
        if (
            vmin >= vmax
            or vmin < getattr(solver, "min_velocity", 0.0)
            or vmax > solver.max_velocity
        ):
            raise ValueError("ordered velocity bounds must lie inside the solver velocity range")
        self.velocity_bounds = (vmin, vmax)
        self.bounds = (float((cref / vmax) ** 2), float((cref / vmin) ** 2))
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        self.alpha = float(alpha)
        self.reference = immutable_array(self.validate(reference_model))
        if wavefield_mode not in ("auto", "full", "shotwise"):
            raise ValueError("wavefield_mode must be auto, full or shotwise")
        # Full optimization may hold its accepted and one trial tape at once.
        full_fits = 2 * solver.storage_mb <= solver.memory_limit_mb
        self.wavefield_mode = (
            ("full" if full_fits else "shotwise") if wavefield_mode == "auto" else wavefield_mode
        )
        if self.wavefield_mode == "full" and not full_fits:
            raise MemoryError("two survey tapes exceed wavefield budget; use shotwise mode")
        if self.wavefield_mode == "shotwise" and solver.shot_storage_mb > solver.memory_limit_mb:
            raise MemoryError(
                "one shot tape exceeds wavefield budget; use a smaller grid or future checkpointing"
            )
        self.gradient_forward_cost = int(self.wavefield_mode == "shotwise")
        self._shot_solvers = (
            tuple(solver.single_shot(i) for i in range(solver.n_shot))
            if self.gradient_forward_cost
            else ()
        )
        self._token = object()
        self._freeze()

    def validate(self, theta):
        t = finite_array(theta, self.solver.grid.shape, "scaled squared slowness")
        lo, hi = self.bounds
        if (t < lo - 1e-13 * lo).any() or (t > hi + 1e-13 * hi).any():
            raise ValueError("model lies outside velocity bounds")
        return t

    def evaluate(self, theta, *, save=True):
        t = immutable_array(self.validate(theta))
        forward = (
            self.solver.forward_shotwise(self.m0 * t)
            if self.wavefield_mode == "shotwise"
            else self.solver.forward(self.m0 * t, save=save)
        )
        residual = self.transform.apply(forward.data - self.observed)
        data_value = 0.5 * float(np.vdot(residual, residual).real)
        reg, _ = smoothness(t - self.reference, self.solver.grid.dx, self.solver.grid.dz)
        reg_value = self.alpha * reg
        value = data_value + reg_value
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite FWI objective")
        return Evaluation(value, data_value, reg_value, forward, t, self._token)

    def gradient(self, evaluation: Evaluation, *, illumination=False):
        if not isinstance(evaluation, Evaluation) or evaluation._owner is not self._token:
            raise ValueError("evaluation must originate from this objective")
        residual = self.transform.apply(evaluation.forward.data - self.observed)
        y = self.transform.transpose(residual)
        if self.wavefield_mode == "shotwise":
            gm = np.zeros(self.solver.grid.shape)
            illum = np.zeros_like(gm) if illumination else None
            for i, shot in enumerate(self._shot_solvers):
                saved = shot.forward(evaluation.forward.model, save=True)
                result = shot.adjoint(saved, y[i : i + 1], illumination=illumination)
                if illumination:
                    g, ix = result
                    gm += g
                    illum += ix
                else:
                    gm += result
                del saved  # do not retain previous tape while allocating the next
        else:
            result = self.solver.adjoint(evaluation.forward, y, illumination=illumination)
            gm, illum = result if illumination else (result, None)
        _, gr = smoothness(
            evaluation.theta - self.reference, self.solver.grid.dx, self.solver.grid.dz
        )
        grad = self.m0 * gm + self.alpha * gr
        if not np.isfinite(grad).all():
            raise FloatingPointError("nonfinite objective gradient")
        return (grad, illum) if illumination else grad
