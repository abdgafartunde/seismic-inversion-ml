"""Optional compiled CPU kernels for the verified OpenFWI recurrence.

No fast-math or reduced precision. Parallelism is only over independent shots.
The original NumPy solver remains the scientific reference.
"""

from __future__ import annotations

import numpy as np

from .acoustic import ForwardResult
from .grid import finite_array, immutable_array, integer, readonly_tape
from .openfwi import OpenFWIAcousticSolver

try:
    from numba import njit, prange
except ImportError as exc:
    raise ImportError("Install the optional verified FWI environment for Numba kernels") from exc


@njit(inline="always")
def _lap_at(u, z, x, nz, nx):
    zm1 = z - 1 if z else nz - 1
    zm2 = z - 2 if z >= 2 else nz + z - 2
    zp1 = z + 1 if z + 1 < nz else 0
    zp2 = z + 2 if z + 2 < nz else z + 2 - nz
    xm1 = x - 1 if x else nx - 1
    xm2 = x - 2 if x >= 2 else nx + x - 2
    xp1 = x + 1 if x + 1 < nx else 0
    xp2 = x + 2 if x + 2 < nx else x + 2 - nx
    value = -5 * u[z, x]
    value += (4 / 3) * (u[zm1, x] + u[zp1, x])
    value -= (u[zm2, x] + u[zp2, x]) / 12
    value += (4 / 3) * (u[z, xm1] + u[z, xp1])
    value -= (u[z, xm2] + u[z, xp2]) / 12
    return value


@njit(parallel=True, cache=True)
def _forward(a, beta, wavelet, h2, source_z, source_x, rec_z, rec_x, states, save):
    ns, nt = wavelet.shape
    nz, nx = a.shape
    data = np.empty((ns, nt, len(rec_z)))
    for shot in prange(ns):
        if save:
            prev = states[0, shot]
            curr = states[1, shot]
            prev[:] = 0.0
            curr[:] = 0.0
        else:
            prev = np.zeros((nz, nx))
            curr = np.zeros_like(prev)
        spare = np.empty((nz, nx))
        iz = source_z[shot]
        ix = source_x[shot]
        for k in range(nt):
            nxt = states[k + 2, shot] if save else spare
            for z in range(nz):
                for x in range(nx):
                    b = _lap_at(curr, z, x, nz, nx)
                    if z == iz and x == ix:
                        b += h2 * wavelet[shot, k]
                    nxt[z, x] = (
                        2 * curr[z, x]
                        - prev[z, x]
                        - beta[z, x] * (curr[z, x] - prev[z, x])
                        + a[z, x] * b
                    )
            for r in range(len(rec_z)):
                data[shot, k, r] = nxt[rec_z[r], rec_x[r]]
            spare, prev, curr = prev, curr, nxt
    return data


@njit(parallel=True, cache=True)
def _reverse(
    a, beta, beta_profile, wavelet, h2, source_z, source_x, rec_z, rec_x, states, y, illumination
):
    ns, nt = wavelet.shape
    nz, nx = a.shape
    ga = np.zeros((ns, nz, nx))
    gbeta = np.zeros_like(ga)
    illum_a = np.zeros_like(ga)
    illum_beta = np.zeros(ns)
    for shot in prange(ns):
        lam = np.zeros((nz, nx))
        earlier = np.zeros_like(lam)
        previous = np.empty_like(lam)
        weighted = np.empty_like(lam)
        for r in range(len(rec_z)):
            lam[rec_z[r], rec_x[r]] += y[shot, nt - 1, r]
            earlier[rec_z[r], rec_x[r]] += y[shot, nt - 2, r]
        iz = source_z[shot]
        ix = source_x[shot]
        for k in range(nt - 1, -1, -1):
            curr = states[k + 1, shot]
            prev = states[k, shot]
            for z in range(nz):
                for x in range(nx):
                    weighted[z, x] = a[z, x] * lam[z, x]
            damp_squares = 0.0
            for z in range(nz):
                for x in range(nx):
                    b = _lap_at(curr, z, x, nz, nx)
                    if z == iz and x == ix:
                        b += h2 * wavelet[shot, k]
                    diff = curr[z, x] - prev[z, x]
                    ga[shot, z, x] += lam[z, x] * b
                    gbeta[shot, z, x] -= lam[z, x] * diff
                    if illumination:
                        illum_a[shot, z, x] += b * b
                        d = beta_profile[z, x] * diff
                        damp_squares += d * d
                    earlier[z, x] += (2 - beta[z, x]) * lam[z, x] + _lap_at(weighted, z, x, nz, nx)
                    previous[z, x] = -(1 - beta[z, x]) * lam[z, x]
            if illumination:
                illum_beta[shot] += damp_squares
            if k >= 2:
                for r in range(len(rec_z)):
                    previous[rec_z[r], rec_x[r]] += y[shot, k - 2, r]
            lam, earlier, previous = earlier, previous, lam
    return ga, gbeta, illum_a, illum_beta


class NumbaOpenFWISolver(OpenFWIAcousticSolver):
    """Same model and derivatives as OpenFWIAcousticSolver; compiled float64."""

    def single_shot(self, index):
        i = integer(index, "shot index", 0)
        if i >= self.n_shot:
            raise ValueError("shot index out of range")
        return type(self)(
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

    def forward(self, model, *, save=False):
        m, _, a, beta, _ = self._coeff(model)
        if save and self.storage_mb > self.memory_limit_mb:
            raise MemoryError("saved OpenFWI tape exceeds memory budget")
        states = (
            np.empty((self.nt + 2, self.n_shot, *self.grid.padded_shape))
            if save
            else np.empty((0, 0, 0, 0))
        )
        data = _forward(
            a,
            beta,
            self.wavelet,
            self.grid.dx**2,
            self.source_z,
            self.source_x,
            self.rec_z,
            self.rec_x,
            states,
            save,
        )
        if not np.isfinite(data).all() or (save and not np.isfinite(states).all()):
            raise FloatingPointError("nonfinite compiled OpenFWI propagation")
        return ForwardResult(
            immutable_array(data),
            readonly_tape(states) if save else None,
            immutable_array(m),
            self._token,
        )

    def forward_shotwise(self, model):
        # No saved tape; independent shots run in parallel, with rolling states.
        return self.forward(model, save=False)

    def adjoint(self, result, data_adjoint, *, illumination=False):
        states = self._saved(result)
        _, ext, a, beta, dm_min = self._coeff(result.model)
        y = finite_array(data_adjoint, self.data_shape, "data covector")
        ga, gbeta, illum_a, illum_beta = _reverse(
            a,
            beta,
            self.beta_profile,
            self.wavelet,
            self.grid.dx**2,
            self.source_z,
            self.source_x,
            self.rec_z,
            self.rec_x,
            states,
            y,
            illumination,
        )
        g = (
            self.extension.transpose(-a * np.sum(ga, axis=0) / ext)
            + np.vdot(np.sum(gbeta, axis=0), self.beta_profile).real * dm_min
        )
        if not np.isfinite(g).all():
            raise FloatingPointError("nonfinite compiled adjoint")
        if illumination:
            illum = (
                self.extension.transpose((a / ext) ** 2 * np.sum(illum_a, axis=0))
                + float(illum_beta.sum()) * dm_min**2
            )
            if not np.isfinite(illum).all():
                raise FloatingPointError("nonfinite compiled illumination")
            return g, illum
        return g
