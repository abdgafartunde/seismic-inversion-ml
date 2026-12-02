"""Small, self-generated examples in physical coordinates (no external data)."""

from __future__ import annotations

import numpy as np

from ..physics import Grid
from ..physics.grid import positive


def layered_anomaly(
    grid: Grid,
    *,
    background: float,
    layer_increment: float,
    layer_depth: float,
    layer_width: float,
    anomaly_increment: float,
    anomaly_center: tuple[float, float],
    anomaly_width: tuple[float, float],
):
    """Smooth layer and optional Gaussian inclusion, sampled on physical nodes."""
    x = np.arange(grid.nx) * grid.dx
    z = np.arange(grid.nz) * grid.dz
    background = positive(background, "background velocity")
    width = positive(layer_width, "layer width")
    sx, sz = (positive(v, "Gaussian width") for v in anomaly_width)
    cx, cz = anomaly_center
    model = background + 0.5 * layer_increment * (1 + np.tanh((z[:, None] - layer_depth) / width))
    model = model + anomaly_increment * np.exp(
        -0.5 * (((x[None, :] - cx) / sx) ** 2 + ((z[:, None] - cz) / sz) ** 2)
    )
    if not np.isfinite(model).all() or (model <= 0).any():
        raise ValueError("invalid generated velocity")
    return model


def relative_noise(data, fraction: float, seed: int):
    """Independent seeded Gaussian noise with exact requested relative L2 norm."""
    data = np.asarray(data, dtype=np.float64)
    if not np.isfinite(data).all() or not np.isfinite(fraction) or fraction < 0:
        raise ValueError("invalid noise specification")
    if fraction == 0:
        return data.copy()
    if np.linalg.norm(data) == 0:
        raise ValueError("nonzero relative noise is undefined for zero data")
    noise = np.random.default_rng(seed).normal(size=data.shape)
    return data + noise * (fraction * np.linalg.norm(data) / np.linalg.norm(noise))
