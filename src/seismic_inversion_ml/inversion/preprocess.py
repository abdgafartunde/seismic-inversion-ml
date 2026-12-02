"""Fixed linear data preprocessing with an explicitly matched transpose."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from ..physics.grid import FrozenConfiguration, finite_array, immutable_array, integer, positive


def time_taper(nt: int, fraction: float = 0.05):
    """Symmetric cosine endpoints; `fraction` is tapered at each end."""
    nt = integer(nt, "sample count", 3)
    if not math.isfinite(fraction) or not 0 <= fraction < 0.5:
        raise ValueError("invalid taper length/fraction")
    k = math.floor(nt * fraction)
    out = np.ones(nt)
    if k:
        edge = np.sin(np.linspace(0, np.pi / 2, k + 1)[:-1]) ** 2
        out[:k], out[-k:] = edge, edge[::-1]
    return out


class BandFilter(FrozenConfiguration):
    """Real zero-phase spectral filter, zero-pad then crop (self-adjoint).

    The high cutoff is the end of the cosine roll-off; low cutoff is its
    start. The default full-band operator is exactly the identity.
    """

    def __init__(self, nt, dt, *, low_hz=None, high_hz=None, transition=0.2):
        self.nt = nt = integer(nt, "sample count", 3)
        self.dt = positive(dt, "dt")
        if not 0 < transition < 1:
            raise ValueError("invalid filter size/transition")
        nyquist = 0.5 / self.dt
        if low_hz is not None:
            low_hz = positive(low_hz, "low cutoff")
            if low_hz >= nyquist:
                raise ValueError("low cutoff must be below Nyquist")
        if high_hz is not None:
            high_hz = positive(high_hz, "high cutoff")
            if high_hz >= nyquist:
                raise ValueError("high cutoff must be below Nyquist")
        if low_hz is not None and high_hz is not None and low_hz >= high_hz:
            raise ValueError("ordered low/high cutoffs required")
        self.low_hz, self.high_hz = low_hz, high_hz
        self.nfft = 2 * nt
        f = np.fft.rfftfreq(self.nfft, self.dt)
        h = np.ones_like(f)
        if high_hz is not None:
            x = np.clip((high_hz - f) / (transition * high_hz), 0, 1)
            h *= 0.5 - 0.5 * np.cos(np.pi * x)
        if low_hz is not None:
            x = np.clip((f - low_hz) / (transition * low_hz), 0, 1)
            h *= 0.5 - 0.5 * np.cos(np.pi * x)
        self.response = immutable_array(h[None, :, None])
        self._freeze()

    def apply(self, data):
        if np.iscomplexobj(data):
            raise ValueError("gathers must be real")
        d = np.asarray(data, dtype=np.float64)
        if d.ndim != 3 or d.shape[1] != self.nt or not np.isfinite(d).all():
            raise ValueError("expected finite (shot,time,receiver) gathers")
        if self.low_hz is None and self.high_hz is None:
            return d.copy()
        return np.fft.irfft(
            np.fft.rfft(d, n=self.nfft, axis=1) * self.response, n=self.nfft, axis=1
        )[:, : self.nt, :]

    transpose = apply


class DataTransform(FrozenConfiguration):
    """W = G B T / s, fixed from observed data, with transpose T B^T G / s.

    T: time taper and optional pre-specified mute; B: band filter;
    G: optional capped trace balancing from observations only; s: fixed
    norm of transformed observations (optional) for relative data misfit.
    """

    def __init__(
        self,
        observed,
        dt,
        *,
        low_hz=None,
        high_hz=None,
        taper_fraction=0.05,
        mute=None,
        balance=False,
        rms_floor=0.1,
        relative=True,
    ):
        if np.iscomplexobj(observed):
            raise ValueError("observed gathers must be real")
        obs = np.asarray(observed, dtype=np.float64)
        if obs.ndim != 3 or min(obs.shape) < 1 or obs.shape[1] < 3 or not np.isfinite(obs).all():
            raise ValueError("invalid observed gathers")
        if not math.isfinite(rms_floor) or not 0 < rms_floor <= 1:
            raise ValueError("rms_floor must lie in (0,1]")
        self.shape = obs.shape
        self.band = BandFilter(obs.shape[1], dt, low_hz=low_hz, high_hz=high_hz)
        taper = np.broadcast_to(
            time_taper(obs.shape[1], taper_fraction)[None, :, None], obs.shape
        ).copy()
        if mute is not None:
            mask = finite_array(mute, obs.shape, "mute weights")
            if (mask < 0).any() or (mask > 1).any():
                raise ValueError("mute weights must lie in [0,1]")
            taper *= mask
        self.taper = immutable_array(taper)
        rms = np.sqrt(np.mean((taper * obs) ** 2, axis=1, keepdims=True))
        max_rms = float(np.max(rms))
        if balance and max_rms <= 0:
            raise ValueError("cannot balance zero observed traces")
        self.gain = (
            max_rms / np.maximum(rms, rms_floor * max_rms)
            if balance
            else np.ones((obs.shape[0], 1, obs.shape[2]))
        )
        self.gain = immutable_array(self.gain)
        transformed = self.gain * self.band.apply(taper * obs)
        energy = float(np.linalg.norm(transformed))
        if relative and (
            not np.isfinite(energy)
            or energy <= 1e-14 * max(float(np.linalg.norm(obs)), np.finfo(float).tiny)
        ):
            raise ValueError("no usable observed energy in the selected band/window")
        self.scale = energy if relative else 1.0
        self.observed_digest = hashlib.sha256(np.ascontiguousarray(obs).tobytes()).hexdigest()
        self._freeze()

    def apply(self, data):
        d = finite_array(data, self.shape, "gathers")
        return self.gain * self.band.apply(self.taper * d) / self.scale

    def transpose(self, data):
        y = finite_array(data, self.shape, "transformed gathers")
        return self.taper * self.band.transpose(self.gain * y) / self.scale
