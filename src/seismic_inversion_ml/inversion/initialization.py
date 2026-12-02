"""Observation-only near-offset calibration of a training-mean starting profile."""

from __future__ import annotations

import numpy as np


def surface_calibrated_mean(
    observed, mean_velocity, *, dt=0.001, dx=10.0, bounds=(1500.0, 4500.0), shot_keep=None
):
    """Estimate apparent surface slowness from near-offset direct-wave peaks.

    Use the five identified shot positions and both available directions;
    fit a slope within each shot/direction, then robustly aggregate. This is
    a development initialization heuristic, not a guarantee of first arrivals.
    The depth-decayed shift leaves the deeper training mean as the prior.
    """
    d = np.asarray(observed, dtype=np.float64)
    base = np.asarray(mean_velocity, dtype=np.float64)
    if (
        d.shape[0] != 5
        or d.ndim != 3
        or d.shape[1] < 250
        or d.shape[2] != 70
        or base.shape != (70, 70)
    ):
        raise ValueError("expected FlatVel-A gathers and training mean")
    if not np.isfinite(d).all() or not np.isfinite(base).all():
        raise ValueError("nonfinite initialization input")
    lo, hi = bounds
    keep = np.ones(5, dtype=bool) if shot_keep is None else np.asarray(shot_keep)
    if keep.shape != (5,) or keep.dtype != bool or not keep.any():
        raise ValueError("shot_keep must select at least one of five shots")
    values = []
    for shot, src in enumerate((0, 17, 34, 52, 69)):
        if not keep[shot]:
            continue
        peak = int(np.argmax(abs(d[shot, :200, src])))
        for sign in (-1, 1):
            offsets = []
            times = []
            for step in range(3, 13):
                r = src + sign * step
                if not 0 <= r < 70:
                    continue
                dist = dx * step
                left = max(0, int(peak + dist / (hi * dt)) - 6)
                right = min(250, int(np.ceil(peak + dist / (lo * dt))) + 7)
                if right <= left:
                    continue
                idx = left + int(np.argmax(abs(d[shot, left:right, r])))
                offsets.append(dist)
                times.append(idx * dt)
            if len(offsets) >= 6:
                x = np.asarray(offsets)
                y = np.asarray(times)
                slope = float(
                    np.vdot(x - x.mean(), y - y.mean()) / np.vdot(x - x.mean(), x - x.mean())
                )
                if 1 / (hi * 1.1) <= slope <= 1 / (lo * 0.9):
                    values.append(1 / slope)
    if not values:
        return base.copy(), {
            "status": "fallback_no_reliable_near_offset_fit",
            "surface_estimate_m_s": None,
            "fits": 0,
        }
    estimate = float(np.clip(np.median(values), lo, hi))
    shift = estimate - float(base[0].mean())
    decay = np.exp(-np.arange(70) * dx / 250.0)[:, None]
    result = np.clip(base + shift * decay, lo, hi)
    return result, {
        "status": "calibrated",
        "surface_estimate_m_s": estimate,
        "surface_shift_m_s": shift,
        "fits": len(values),
        "individual_estimates_m_s": [float(v) for v in values],
    }
