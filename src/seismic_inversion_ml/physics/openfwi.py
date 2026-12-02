"""Differentiable FlatVel-A reconstruction of the identified discrete conventions.

The reference AcousticSolver uses fixed padding and centered damping.
Only the smooth-min sponge is differentiable; hard-min replay is forward-only.
"""

from __future__ import annotations

import math

import numpy as np

from .acoustic import ForwardResult
from .grid import (
    FrozenConfiguration,
    Grid,
    finite_array,
    immutable_array,
    integer,
    positive,
    readonly_tape,
)


def periodic_stencil(field):
    """Dimensionless symmetric 4th-order Laplacian on the two periodic axes."""
    out = -5 * field
    for axis in (-2, -1):
        out += (4 / 3) * (np.roll(field, 1, axis) + np.roll(field, -1, axis))
        out -= (np.roll(field, 2, axis) + np.roll(field, -2, axis)) / 12
    return out


def soft_minimum(speed, temperature):
    """Normalized smooth min and its exact derivative on the physical grid."""
    tau = positive(temperature, "soft minimum temperature")
    c = np.asarray(speed, dtype=np.float64)
    if not c.size or not np.isfinite(c).all() or np.any(c <= 0):
        raise ValueError("finite positive physical speed required")
    anchor = c.min()
    e = np.exp(-(c - anchor) / tau)
    total = float(e.sum())
    return float(anchor - tau * np.log(total / c.size)), e / total


class EdgeExtension(FrozenConfiguration):
    """Replicate nearest physical cell; transpose sums every replicated cell."""

    def __init__(self, grid):
        z = np.clip(np.arange(grid.padded_shape[0]) - grid.padding, 0, grid.nz - 1)
        x = np.clip(np.arange(grid.padded_shape[1]) - grid.padding, 0, grid.nx - 1)
        self.grid = grid
        self.flat = immutable_array((z[:, None] * grid.nx + x[None, :]).ravel())
        self._freeze()

    def apply(self, field):
        a = finite_array(field, self.grid.shape, "physical field")
        return a.ravel()[self.flat].reshape(self.grid.padded_shape)

    def transpose(self, field):
        a = finite_array(field, self.grid.padded_shape, "padded field")
        return np.bincount(
            self.flat, weights=a.ravel(), minlength=math.prod(self.grid.shape)
        ).reshape(self.grid.shape)


def identified_ricker(nt, dt, frequency):
    nt = integer(nt, "nt", 3)
    dt = positive(dt, "dt")
    frequency = positive(frequency, "frequency")
    if frequency >= 0.5 / dt:
        raise ValueError("source frequency must be below Nyquist")
    centre = math.floor(1.1 / (frequency * dt))
    if centre >= nt:
        raise ValueError("Ricker peak is outside the recording")
    q = np.zeros(nt)
    n = min(nt, 2 * centre + 1)
    u = np.pi * frequency * dt * (np.arange(n) - centre)
    q[:n] = (1 - 2 * u * u) * np.exp(-u * u)
    return q


class OpenFWIAcousticSolver(FrozenConfiguration):
    """Acoustic reference with exact derivatives of the smooth-min recurrence.

    m is physical squared slowness; source/receiver pairs are integer (z,x)
    relative to the physical origin, and can enter the replicated padding.
    Record u^(k+1) at k=0,...,nt-1; tape slots 0,1 hold u^(-1),u^0.
    """

    def __init__(
        self,
        grid,
        *,
        dt,
        nt,
        sources_zx,
        receivers_zx,
        wavelet,
        max_velocity,
        min_velocity=1500.0,
        temperature=0.1,
        reflection=1e-7,
        memory_limit_mb=768.0,
        hard_min_replay=False,
    ):
        if grid.padding < 2 or grid.dx != grid.dz:
            raise ValueError("OpenFWI reference requires equal spacing and padding >= 2")
        self.grid = grid
        self.dt = positive(dt, "dt")
        self.nt = integer(nt, "nt", 3)
        self.min_velocity = positive(min_velocity, "minimum velocity")
        self.max_velocity = positive(max_velocity, "maximum velocity")
        if self.min_velocity >= self.max_velocity:
            raise ValueError("invalid velocity bounds")
        self.temperature = positive(temperature, "temperature")
        if not 0 < reflection < 1:
            raise ValueError("reflection must be in (0,1)")
        self.reflection = float(reflection)
        self.hard_min_replay = bool(hard_min_replay)
        self.memory_limit_mb = positive(memory_limit_mb, "memory budget")
        self.extension = EdgeExtension(grid)
        p = grid.padding
        self.sponge_factor = 1.5 * math.log(1 / self.reflection) * self.dt / ((p - 1) * grid.dx)
        beta_max = self.sponge_factor * self.max_velocity
        # Rewrite backward damping as centred damping and modified positive mass.
        if beta_max >= 1:
            raise ValueError("explicit sponge is too strong for this grid/time step")
        self.cfl = self.max_velocity * self.dt / grid.dx * math.sqrt((8 / 3) / (1 - beta_max / 2))
        if self.cfl > 0.8 + 1e-14:
            raise ValueError("CFL exceeds conservative damped safety margin")
        profile = np.linspace(1.0, 0.0, p) ** 2
        sponge = np.zeros(grid.padded_shape)
        sponge[:, :p] = profile
        sponge[:, -p:] = profile[::-1]
        sponge[:p, p:-p] = profile[:, None]
        sponge[-p:, p:-p] = profile[::-1, None]
        self.beta_profile = immutable_array(self.sponge_factor * sponge)
        self.sources_zx = self._coords(sources_zx, "sources")
        self.n_shot = len(self.sources_zx)
        self.receivers_zx = self._coords(receivers_zx, "receivers")
        self.n_receiver = len(self.receivers_zx)
        self.data_shape = (self.n_shot, self.nt, self.n_receiver)
        w = np.asarray(wavelet)
        if w.shape == (self.nt,):
            w = np.broadcast_to(w, (self.n_shot, self.nt))
        self.wavelet = immutable_array(finite_array(w, (self.n_shot, self.nt), "source wavelet"))
        self.source_z = immutable_array(self.sources_zx[:, 0] + p)
        self.source_x = immutable_array(self.sources_zx[:, 1] + p)
        self.rec_z = immutable_array(self.receivers_zx[:, 0] + p)
        self.rec_x = immutable_array(self.receivers_zx[:, 1] + p)
        self._shots = immutable_array(np.arange(self.n_shot))
        self._token = object()
        self._freeze()

    def _coords(self, value, name):
        a = np.asarray(value)
        if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f"{name} must be nonempty integer (z,x) pairs")
        pos = a + self.grid.padding
        if (
            np.any(pos < 0)
            or np.any(pos[:, 0] >= self.grid.padded_shape[0])
            or np.any(pos[:, 1] >= self.grid.padded_shape[1])
        ):
            raise ValueError(f"{name} outside padded grid")
        return immutable_array(a.astype(np.intp))

    @classmethod
    def legacy_flatvel_a(cls, *, nt=1000, **kwargs):
        """Return the older acquisition with both arrays shifted right by one cell."""
        return cls._vel_acquisition(nt, 1, **kwargs)

    phase4_flatvel_a = legacy_flatvel_a

    @classmethod
    def flatvel_a(cls, *, nt=1000, **kwargs):
        """Verified FlatVel-A acquisition for new simulations and inversions."""
        return cls.vel_a(nt=nt, **kwargs)

    @classmethod
    def vel_a(cls, *, nt=1000, **kwargs):
        """OpenFWI FlatVel-A/CurveVel-A acquisition, with the first receiver at x=0."""
        return cls._vel_acquisition(nt, 0, **kwargs)

    @classmethod
    def _vel_acquisition(cls, nt, x_origin, **kwargs):
        return cls(
            Grid(70, 70, 10.0, 10.0, 120),
            dt=0.001,
            nt=nt,
            sources_zx=[[1, x_origin + x] for x in (0, 17, 34, 52, 69)],
            receivers_zx=[[1, x_origin + x] for x in range(70)],
            wavelet=identified_ricker(nt, 0.001, 15.0),
            max_velocity=4500.0,
            **kwargs,
        )

    @property
    def storage_mb(self):
        return (self.nt + 2) * self.n_shot * math.prod(self.grid.padded_shape) * 8 / 1024**2

    @property
    def shot_storage_mb(self):
        return self.storage_mb / self.n_shot

    def single_shot(self, index):
        i = integer(index, "shot index", 0)
        if i >= self.n_shot:
            raise ValueError("shot index out of range")
        return OpenFWIAcousticSolver(
            self.grid,
            dt=self.dt,
            nt=self.nt,
            sources_zx=self.sources_zx[i : i + 1],
            receivers_zx=self.receivers_zx,
            wavelet=self.wavelet[i : i + 1],
            max_velocity=self.max_velocity,
            min_velocity=self.min_velocity,
            temperature=self.temperature,
            reflection=self.reflection,
            memory_limit_mb=self.memory_limit_mb,
            hard_min_replay=self.hard_min_replay,
        )

    def _coeff(self, model):
        m = finite_array(model, self.grid.shape, "squared slowness")
        if np.any(m < self.max_velocity**-2 * (1 - 1e-13)) or np.any(
            m > self.min_velocity**-2 * (1 + 1e-13)
        ):
            raise ValueError("physical model outside configured velocity bounds")
        speed = 1 / np.sqrt(m)
        ext = self.extension.apply(m)
        a = (self.dt / self.grid.dx) ** 2 / ext
        minimum, weights = soft_minimum(speed, self.temperature)
        if self.hard_min_replay:
            minimum = float(speed.min())
        beta = self.beta_profile * minimum
        dm_min = -0.5 * weights * speed**3
        return m, ext, a, beta, dm_min

    def _forcing_stencil(self, current, k):
        stencil = periodic_stencil(current)
        stencil[self._shots, self.source_z, self.source_x] += self.grid.dx**2 * self.wavelet[:, k]
        return stencil

    def _scatter(self, y):
        a = np.zeros((self.n_shot, *self.grid.padded_shape))
        np.add.at(a, (self._shots[:, None], self.rec_z[None, :], self.rec_x[None, :]), y)
        return a

    def _sample(self, field):
        return field[:, self.rec_z, self.rec_x]

    def forward(self, model, *, save=False):
        m, _, a, beta, _ = self._coeff(model)
        if save and self.storage_mb > self.memory_limit_mb:
            raise MemoryError("saved OpenFWI tape exceeds memory budget")
        prev = np.zeros((self.n_shot, *self.grid.padded_shape))
        curr = np.zeros_like(prev)
        data = np.empty(self.data_shape)
        states = np.zeros((self.nt + 2, *prev.shape)) if save else None
        for k in range(self.nt):
            nxt = 2 * curr - prev - beta * (curr - prev) + a * self._forcing_stencil(curr, k)
            data[:, k] = self._sample(nxt)
            if states is not None:
                states[k + 2] = nxt
            prev, curr = curr, nxt
        if (
            not np.isfinite(data).all()
            or not np.isfinite(curr).all()
            or (states is not None and not np.isfinite(states).all())
        ):
            raise FloatingPointError("nonfinite OpenFWI propagation")
        return ForwardResult(
            immutable_array(data),
            readonly_tape(states) if states is not None else None,
            immutable_array(m),
            self._token,
        )

    def forward_shotwise(self, model):
        m = immutable_array(finite_array(model, self.grid.shape, "squared slowness"))
        result = np.empty(self.data_shape)
        for i in range(self.n_shot):
            result[i] = self.single_shot(i).forward(m).data[0]
        return ForwardResult(immutable_array(result), None, m, self._token)

    def _saved(self, result):
        if self.hard_min_replay:
            raise ValueError("hard-min replay is forward-only (nondifferentiable at ties)")
        if (
            not isinstance(result, ForwardResult)
            or result._owner is not self._token
            or result.states is None
        ):
            raise ValueError("saved forward result from this solver required")
        return result.states

    def linearized(self, result, perturbation):
        u = self._saved(result)
        _, ext, a, beta, dm_min = self._coeff(result.model)
        dm = finite_array(perturbation, self.grid.shape, "model perturbation")
        da = -a * self.extension.apply(dm) / ext
        dbeta = self.beta_profile * np.vdot(dm_min, dm).real
        prev = np.zeros_like(u[0])
        curr = np.zeros_like(prev)
        out = np.empty(self.data_shape)
        for k in range(self.nt):
            nxt = 2 * curr - prev - beta * (curr - prev) + a * periodic_stencil(curr)
            nxt += da * self._forcing_stencil(u[k + 1], k) - dbeta * (u[k + 1] - u[k])
            out[:, k] = self._sample(nxt)
            prev, curr = curr, nxt
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite OpenFWI tangent")
        return out

    def adjoint(self, result, data_adjoint, *, illumination=False):
        u = self._saved(result)
        _, ext, a, beta, dm_min = self._coeff(result.model)
        y = finite_array(data_adjoint, self.data_shape, "data covector")
        lam = self._scatter(y[:, -1])
        earlier = self._scatter(y[:, -2])
        ga = np.zeros(self.grid.padded_shape)
        gbeta = np.zeros_like(ga)
        illum_a = np.zeros_like(ga) if illumination else None
        illum_beta = 0.0
        for k in range(self.nt - 1, -1, -1):
            b = self._forcing_stencil(u[k + 1], k)
            d = u[k + 1] - u[k]
            ga += np.sum(lam * b, axis=0)
            gbeta -= np.sum(lam * d, axis=0)
            if illumination:
                illum_a += np.sum(b * b, axis=0)
                illum_beta += float(np.sum((self.beta_profile * d) ** 2))
            earlier += (2 - beta) * lam + periodic_stencil(a * lam)
            previous = -(1 - beta) * lam
            if k >= 2:
                previous += self._scatter(y[:, k - 2])
            lam, earlier = earlier, previous
        grad = (
            self.extension.transpose(-a * ga / ext)
            + np.vdot(gbeta, self.beta_profile).real * dm_min
        )
        if illumination:
            # Positive approximate diagonal forcing scale; not a Hessian.
            illum = self.extension.transpose((a / ext) ** 2 * illum_a) + illum_beta * dm_min**2
            if not np.isfinite(illum).all():
                raise FloatingPointError("nonfinite OpenFWI illumination")
        if not np.isfinite(grad).all():
            raise FloatingPointError("nonfinite OpenFWI adjoint")
        return (grad, illum) if illumination else grad
