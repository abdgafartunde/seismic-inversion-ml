"""Controlled perturbations of shot–time–receiver gathers."""

import numpy as np


def perturb_gather(clean, *, noise_fraction=0.0, seed=0, shot_keep=None):
    """Drop selected shots and add zero-mean Gaussian noise to the retained traces.

    Pass the recording window to be evaluated. The noise norm equals
    `noise_fraction` times the norm of the retained clean samples. Missing
    shots stay zero. Reusing a seed produces the same direction at every level.
    """
    data = np.asarray(clean)
    if data.ndim != 3 or not all(data.shape) or np.iscomplexobj(data):
        raise ValueError("expected a nonempty real shot–time–receiver gather")
    keep = np.ones(data.shape[0], dtype=bool) if shot_keep is None else np.asarray(shot_keep)
    if keep.shape != (data.shape[0],) or keep.dtype != bool or not keep.any():
        raise ValueError("shot_keep must select at least one shot")
    if not np.isfinite(noise_fraction) or noise_fraction < 0:
        raise ValueError("noise_fraction must be finite and nonnegative")

    observed = np.array(data, dtype=np.float64, copy=True)
    observed[~keep] = 0.0
    if not np.isfinite(observed).all():
        raise ValueError("retained samples must be finite")
    if noise_fraction == 0:
        return observed

    noise = np.random.default_rng(seed).normal(size=observed.shape)
    noise[~keep] = 0.0
    noise[keep] -= noise[keep].mean()
    signal_norm = np.linalg.norm(observed)
    noise_norm = np.linalg.norm(noise)
    if signal_norm == 0 or noise_norm == 0:
        raise ValueError("relative centered noise requires a nonzero signal and two samples")
    return observed + noise * (noise_fraction * signal_norm / noise_norm)
