"""Physical grid, bilinear sampling, and exact Euclidean scatter transpose."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np


def positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def finite_array(value, shape, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real, not complex")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite with shape {shape}; got {arr.shape}")
    return arr


def immutable_array(value):
    """Small configuration arrays backed by immutable bytes, not merely flagged."""
    arr = np.ascontiguousarray(value)
    return np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(arr.shape)


def readonly_tape(value):
    """Expose a read-only view of an existing large allocation without copying it."""
    value.setflags(write=False)
    return value.view()


class FrozenConfiguration:
    """Reject accidental reconfiguration after successful initialization."""

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise AttributeError("configuration is immutable; create a new instance")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if getattr(self, "_frozen", False):
            raise AttributeError("configuration is immutable; create a new instance")
        object.__delattr__(self, name)

    def _freeze(self):
        object.__setattr__(self, "_frozen", True)


@dataclass(frozen=True)
class Grid:
    """Physical node array (nz, nx); coordinate pairs are (x, z), in metres."""

    nz: int
    nx: int
    dz: float
    dx: float
    padding: int = 0

    def __post_init__(self):
        for name, minimum in (("nz", 2), ("nx", 2), ("padding", 0)):
            object.__setattr__(self, name, integer(getattr(self, name), name, minimum))
        for name in ("dz", "dx"):
            object.__setattr__(self, name, positive(getattr(self, name), name))

    @property
    def shape(self):
        return self.nz, self.nx

    @property
    def padded_shape(self):
        return self.nz + 2 * self.padding, self.nx + 2 * self.padding

    @property
    def physical(self):
        p = self.padding
        return slice(p, p + self.nz), slice(p, p + self.nx)

    @property
    def extent(self):
        return (self.nx - 1) * self.dx, (self.nz - 1) * self.dz

    def extend(self, model, background: float):
        out = np.full(self.padded_shape, background, dtype=np.float64)
        out[self.physical] = finite_array(model, self.shape, "model")
        return out


class PointMap(FrozenConfiguration):
    """Bilinear sample and scatter for one geometry per shot.

    Coordinates are (n_shot, n_point, 2). Coincident nodes/points are summed,
    not overwritten. The scatter is the transpose, without area weighting.
    """

    def __init__(self, grid: Grid, points):
        raw = np.asarray(points)
        if np.iscomplexobj(raw):
            raise ValueError("point coordinates must be real")
        pts = np.array(raw, dtype=np.float64, copy=True)
        if (
            pts.ndim != 3
            or pts.shape[-1] != 2
            or min(pts.shape[:2]) < 1
            or not np.isfinite(pts).all()
        ):
            raise ValueError("points must be finite (n_shot, n_point, 2) coordinates")
        xmax, zmax = grid.extent
        if (pts < 0).any() or (pts[..., 0] > xmax).any() or (pts[..., 1] > zmax).any():
            raise ValueError("point outside physical node extent")
        self.grid = grid
        self.coordinates = immutable_array(pts)
        self.n_shot, self.n_point = pts.shape[:2]
        x = pts[..., 0] / grid.dx
        z = pts[..., 1] / grid.dz
        ix = np.minimum(np.floor(x).astype(int), grid.nx - 2)
        iz = np.minimum(np.floor(z).astype(int), grid.nz - 2)
        fx, fz = x - ix, z - iz
        ix, iz = ix + grid.padding, iz + grid.padding
        width = grid.padded_shape[1]
        self._indices = np.stack(
            [
                iz * width + ix,
                iz * width + ix + 1,
                (iz + 1) * width + ix,
                (iz + 1) * width + ix + 1,
            ],
            axis=-1,
        )
        self._weights = np.stack(
            [(1 - fz) * (1 - fx), (1 - fz) * fx, fz * (1 - fx), fz * fx], axis=-1
        )
        self._shots = np.arange(self.n_shot)[:, None, None]
        self._indices = immutable_array(self._indices)
        self._weights = immutable_array(self._weights)
        self._shots = immutable_array(self._shots)
        self._freeze()

    def _sample(self, field):
        flat = field.reshape(self.n_shot, -1)
        return np.sum(flat[self._shots, self._indices] * self._weights, axis=-1)

    def sample(self, field):
        return self._sample(finite_array(field, (self.n_shot, *self.grid.padded_shape), "field"))

    def _scatter(self, values):
        out = np.zeros((self.n_shot, *self.grid.padded_shape), dtype=np.float64)
        np.add.at(
            out.reshape(self.n_shot, -1),
            (self._shots, self._indices),
            values[..., None] * self._weights,
        )
        return out

    def scatter(self, values):
        return self._scatter(finite_array(values, (self.n_shot, self.n_point), "point values"))
