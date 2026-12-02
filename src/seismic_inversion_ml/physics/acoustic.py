"""Small CPU, float64 acoustic reference with a consistent discrete derivative."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .grid import (
    FrozenConfiguration,
    Grid,
    PointMap,
    finite_array,
    immutable_array,
    integer,
    positive,
    readonly_tape,
)


def laplacian(field, dx: float, dz: float, space_order: int = 2):
    """Symmetric 2nd/4th-order Dirichlet Laplacian on the last two axes.

    Fourth order uses odd extension beyond the zero exterior node; equivalently
    each 1D operator is L2 - h² L2²/12. This preserves symmetry and positivity.
    """
    if space_order not in (2, 4):
        raise ValueError("space_order must be 2 or 4")
    scale = 1.0 if space_order == 2 else 4.0 / 3.0
    center = -2.0 if space_order == 2 else -2.5
    out = center * (dx**-2 + dz**-2) * field
    out[..., :, 1:] += scale * dx**-2 * field[..., :, :-1]
    out[..., :, :-1] += scale * dx**-2 * field[..., :, 1:]
    out[..., 1:, :] += scale * dz**-2 * field[..., :-1, :]
    out[..., :-1, :] += scale * dz**-2 * field[..., 1:, :]
    if space_order == 4:
        bx, bz = dx**-2 / 12.0, dz**-2 / 12.0
        out[..., :, 2:] -= bx * field[..., :, :-2]
        out[..., :, :-2] -= bx * field[..., :, 2:]
        out[..., 2:, :] -= bz * field[..., :-2, :]
        out[..., :-2, :] -= bz * field[..., 2:, :]
        out[..., :, 0] += bx * field[..., :, 0]
        out[..., :, -1] += bx * field[..., :, -1]
        out[..., 0, :] += bz * field[..., 0, :]
        out[..., -1, :] += bz * field[..., -1, :]
    return out


def ricker_wavelet(nt: int, dt: float, frequency: float, *, delay: float | None = None):
    """Delayed Ricker pulse with a smooth causal startup and exact zero at t=0."""
    nt, dt, frequency = integer(nt, "nt", 3), positive(dt, "dt"), positive(frequency, "frequency")
    delay = 1.5 / frequency if delay is None else positive(delay, "delay")
    if delay >= (nt - 1) * dt:
        raise ValueError("wavelet peak lies outside the recording")
    if frequency >= 0.5 / dt:
        raise ValueError("dominant frequency must be below Nyquist")
    t = dt * np.arange(nt, dtype=np.float64)
    u = np.pi * frequency * (t - delay)
    start = np.sin(0.5 * np.pi * np.minimum(t / (0.5 * delay), 1.0)) ** 2
    return start * (1.0 - 2.0 * u * u) * np.exp(-u * u)


def sponge(grid: Grid, background_velocity: float, reflection: float):
    """Fixed quadratic damping in the padded cells, not a PML."""
    c = positive(background_velocity, "background velocity")
    if not math.isfinite(reflection) or not 0 < reflection < 1:
        raise ValueError("sponge reflection parameter must lie in (0, 1)")
    p = grid.padding
    if p == 0:
        return np.zeros(grid.padded_shape)
    nz, nx = grid.padded_shape
    iz, ix = np.arange(nz), np.arange(nx)
    z = np.maximum(np.maximum(p - iz, iz - (p + grid.nz - 1)), 0) / p
    x = np.maximum(np.maximum(p - ix, ix - (p + grid.nx - 1)), 0) / p
    # Approximate normal-incidence round-trip amplitude design; actual
    # absorption is measured, not guaranteed by this heuristic.
    gamma = -3.0 * c * np.log(reflection) / (p * min(grid.dx, grid.dz))
    return c**-2 * gamma * np.maximum(z[:, None] ** 2, x[None, :] ** 2)


@dataclass(frozen=True)
class ForwardResult:
    data: np.ndarray
    states: np.ndarray | None  # (nt, n_shot, padded_nz, padded_nx)
    model: np.ndarray  # immutable physical squared slowness used for this solve
    _owner: object


class AcousticSolver(FrozenConfiguration):
    """Solve m p_tt + eta p_t - Lap p = q, with fixed padding.

    One point source per shot, shared or shot-specific receivers. Input
    model is physical squared slowness (s²/m²), and q uses SI grid area.
    Each gather has (shot,time,receiver) order. p^0=p^1=0, q^0=0;
    source samples 1..nt-2 force transitions to levels 2..nt-1.
    """

    def __init__(
        self,
        grid: Grid,
        *,
        dt: float,
        nt: int,
        sources,
        receivers,
        wavelet,
        background_velocity: float,
        max_velocity: float,
        reflection: float = 1e-3,
        damping: bool = True,
        memory_limit_mb: float = 768.0,
        space_order: int = 2,
    ):
        self.grid = grid
        self.dt, self.nt = positive(dt, "dt"), integer(nt, "nt", 3)
        self.background_velocity = positive(background_velocity, "background velocity")
        self.max_velocity = positive(max_velocity, "maximum velocity")
        if self.background_velocity > self.max_velocity:
            raise ValueError("background exceeds maximum velocity")
        self.space_order = integer(space_order, "space_order", 2)
        if self.space_order not in (2, 4):
            raise ValueError("space_order must be 2 or 4")
        factor = 1.0 if self.space_order == 2 else 4.0 / 3.0
        self.cfl = self.max_velocity * self.dt * math.sqrt(factor * (grid.dx**-2 + grid.dz**-2))
        if self.cfl > 0.8 + 1e-14:
            raise ValueError(f"CFL {self.cfl:.6g} exceeds reference safety limit 0.8")
        self.memory_limit_mb = positive(memory_limit_mb, "memory limit MB")
        if np.iscomplexobj(sources) or np.iscomplexobj(receivers) or np.iscomplexobj(wavelet):
            raise ValueError("acquisition coordinates and source wavelet must be real")
        coords = np.asarray(sources, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("sources must have shape (n_shot, 2)")
        self.sources = PointMap(grid, coords[:, None, :])
        self.n_shot = self.sources.n_shot
        rec = np.asarray(receivers, dtype=np.float64)
        if rec.ndim == 2:
            rec = np.broadcast_to(rec, (self.n_shot, *rec.shape))
        self.receivers = PointMap(grid, rec)
        if self.receivers.n_shot != self.n_shot:
            raise ValueError("source/receiver shot count mismatch")
        self.data_shape = self.n_shot, self.nt, self.receivers.n_point
        w = np.asarray(wavelet, dtype=np.float64)
        if w.shape == (self.nt,):
            w = np.broadcast_to(w, (self.n_shot, self.nt))
        self.wavelet = finite_array(w, (self.n_shot, self.nt), "wavelet").copy()
        if np.any(self.wavelet[:, 0] != 0):
            raise ValueError("zero starter requires exactly zero forcing at time zero")
        self.wavelet = immutable_array(self.wavelet)
        self.reflection = float(reflection)
        self.damping = bool(damping)
        self.eta = sponge(grid, self.background_velocity, reflection)
        if not damping:
            self.eta.fill(0)
        self.eta = immutable_array(self.eta)
        self._source_pattern = immutable_array(
            self.sources._scatter(np.ones((self.n_shot, 1))) / (grid.dx * grid.dz)
        )
        self._token = object()
        self._freeze()

    def _coefficients(self, model):
        m = finite_array(model, self.grid.shape, "squared slowness")
        if (m <= 0).any() or (m < self.max_velocity**-2 * (1 - 1e-13)).any():
            raise ValueError("squared slowness must be positive and respect maximum velocity")
        M = self.grid.extend(m, self.background_velocity**-2) / self.dt**2
        H = self.eta / (2 * self.dt)
        D = M + H
        if not np.isfinite(D).all() or (D <= 0).any():
            raise ValueError("invalid time-step coefficients")
        return 1.0 / D, 2.0 * M, M - H

    def _lap(self, field):
        return laplacian(field, self.grid.dx, self.grid.dz, self.space_order)

    def _advance(self, prev, curr, forcing, invD, twiceM, B):
        return invD * (twiceM * curr - B * prev + self._lap(curr) + forcing)

    @property
    def storage_mb(self):
        return self.nt * self.n_shot * math.prod(self.grid.padded_shape) * 8 / 1024**2

    @property
    def shot_storage_mb(self):
        return self.storage_mb / self.n_shot

    def single_shot(self, index):
        index = integer(index, "shot index", 0)
        if index >= self.n_shot:
            raise ValueError("shot index out of range")
        return AcousticSolver(
            self.grid,
            dt=self.dt,
            nt=self.nt,
            sources=self.sources.coordinates[index : index + 1, 0, :],
            receivers=self.receivers.coordinates[index : index + 1],
            wavelet=self.wavelet[index : index + 1],
            background_velocity=self.background_velocity,
            max_velocity=self.max_velocity,
            reflection=self.reflection,
            damping=self.damping,
            memory_limit_mb=self.memory_limit_mb,
            space_order=self.space_order,
        )

    def forward_shotwise(self, model):
        """Assemble data without retaining survey wavefields; one shot at a time."""
        physical = immutable_array(finite_array(model, self.grid.shape, "squared slowness"))
        data = np.empty(self.data_shape)
        for i in range(self.n_shot):
            shot = self.single_shot(i)
            data[i] = shot.forward(physical).data[0]
        return ForwardResult(immutable_array(data), None, physical, self._token)

    def forward(self, model, *, save: bool = False) -> ForwardResult:
        invD, twiceM, B = self._coefficients(model)
        if save and self.storage_mb > self.memory_limit_mb:
            raise MemoryError(
                f"saved wavefields need {self.storage_mb:.1f} MiB, limit {self.memory_limit_mb:.1f}"
            )
        prev = np.zeros((self.n_shot, *self.grid.padded_shape))
        curr = np.zeros_like(prev)
        data = np.zeros(self.data_shape)
        states = np.zeros((self.nt, *prev.shape)) if save else None
        for n in range(1, self.nt - 1):
            q = self.wavelet[:, n, None, None] * self._source_pattern
            nxt = self._advance(prev, curr, q, invD, twiceM, B)
            data[:, n + 1, :] = self.receivers._sample(nxt)
            if states is not None:
                states[n + 1] = nxt
            prev, curr = curr, nxt
        if (
            not np.isfinite(data).all()
            or not np.isfinite(curr).all()
            or (states is not None and not np.isfinite(states).all())
        ):
            raise FloatingPointError("nonfinite wave propagation")
        frozen_model = immutable_array(np.asarray(model, dtype=np.float64))
        data = immutable_array(data)
        if states is not None:
            states = readonly_tape(states)
        return ForwardResult(data, states, frozen_model, self._token)

    def propagate_distributed(self, model, forcing, *, initial_zero, initial_one):
        """Verification path for prescribed dense forcing and two initial levels.

        ``forcing(n)`` returns (shot,padded_z,padded_x). The exact same step
        kernel as ``forward`` is used. These states are not an adjoint tape;
        arbitrary starting/source dependencies are outside the inverse API.
        """
        invD, twiceM, B = self._coefficients(model)
        if self.storage_mb > self.memory_limit_mb:
            raise MemoryError("distributed verification exceeds saved-state memory limit")
        shape = (self.n_shot, *self.grid.padded_shape)
        states = np.zeros((self.nt, *shape))
        states[0] = finite_array(initial_zero, shape, "initial time zero")
        states[1] = finite_array(initial_one, shape, "initial time one")
        for n in range(1, self.nt - 1):
            q = finite_array(forcing(n), shape, "distributed forcing")
            states[n + 1] = self._advance(states[n - 1], states[n], q, invD, twiceM, B)
        if not np.isfinite(states).all():
            raise FloatingPointError("nonfinite distributed propagation")
        return states

    def _check_state(self, result):
        if (
            not isinstance(result, ForwardResult)
            or result._owner is not self._token
            or result.states is None
        ):
            raise ValueError("a saved forward result from this solver is required")
        return result.states

    def linearized(self, result: ForwardResult, perturbation):
        """J(m) δm using the exact derivative of the residual recurrence."""
        u = self._check_state(result)
        invD, twiceM, B = self._coefficients(result.model)
        dm = self.grid.extend(perturbation, 0.0) / self.dt**2
        prev = np.zeros_like(u[0])
        curr = np.zeros_like(prev)
        data = np.zeros(self.data_shape)
        for n in range(1, self.nt - 1):
            forcing = -dm * (u[n + 1] - 2 * u[n] + u[n - 1])
            nxt = self._advance(prev, curr, forcing, invD, twiceM, B)
            data[:, n + 1, :] = self.receivers._sample(nxt)
            prev, curr = curr, nxt
        if not np.isfinite(data).all():
            raise FloatingPointError("nonfinite tangent propagation")
        return data

    def adjoint(self, result: ForwardResult, data_adjoint, *, illumination: bool = False):
        """J(m)^T y, and optionally a positive approximate illumination scale.

        Reverse the discrete recurrence, rather than separately discretizing
        a continuous equation: lambda_n = D^{-1} a^{n+1}; accumulate
        -lambda_n * Dtt p^n and propagate to the earlier two time levels.
        """
        u = self._check_state(result)
        y = finite_array(data_adjoint, self.data_shape, "data adjoint")
        invD, twiceM, B = self._coefficients(result.model)
        a_next = self.receivers._scatter(y[:, -1, :])
        a_curr = self.receivers._scatter(y[:, -2, :])
        grad = np.zeros(self.grid.shape)
        illum = np.zeros(self.grid.shape) if illumination else None
        z, x = self.grid.physical
        for n in range(self.nt - 2, 0, -1):
            lam = invD * a_next
            dtt = (u[n + 1, :, z, x] - 2 * u[n, :, z, x] + u[n - 1, :, z, x]) / self.dt**2
            grad -= np.sum(lam[:, z, x] * dtt, axis=0)
            if illum is not None:
                illum += np.sum(dtt * dtt, axis=0)
            a_curr += twiceM * lam + self._lap(lam)
            a_prev = self.receivers._scatter(y[:, n - 1, :]) - B * lam
            a_next, a_curr = a_curr, a_prev
        if not np.isfinite(grad).all() or (illum is not None and not np.isfinite(illum).all()):
            raise FloatingPointError("nonfinite adjoint gradient or illumination")
        return (grad, illum) if illumination else grad
