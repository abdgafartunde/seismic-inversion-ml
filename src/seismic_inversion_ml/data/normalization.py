"""Reversible training-only gather statistics and fixed physical velocity scale."""

from dataclasses import dataclass, replace

import numpy as np

from .paired import GATHER_SHAPE, VELOCITY_SHAPE


@dataclass(frozen=True)
class Normalization:
    mean: tuple
    scale: tuple
    velocity_bounds: tuple
    record_nt: int | None = None

    def __post_init__(self):
        if self.record_nt is not None and (
            type(self.record_nt) is not int or not 1 <= self.record_nt <= GATHER_SHAPE[1]
        ):
            raise ValueError("invalid normalization time window")
        for key in ("mean", "scale", "velocity_bounds"):
            object.__setattr__(self, key, tuple(float(a) for a in getattr(self, key)))
        if len(self.mean) != 5 or len(self.scale) != 5 or len(self.velocity_bounds) != 2:
            raise ValueError("invalid normalization dimensions")
        if (
            not np.isfinite((*self.mean, *self.scale, *self.velocity_bounds)).all()
            or min(self.scale) <= 0
            or not 0 < self.velocity_bounds[0] < self.velocity_bounds[1]
        ):
            raise ValueError("invalid normalization values")

    @classmethod
    def fit(cls, dataset, *, record_nt=None):
        # Two passes over training only; stable variance even for nonzero offsets.
        if record_nt is not None and (
            type(record_nt) is not int or not 1 <= record_nt <= GATHER_SHAPE[1]
        ):
            raise ValueError("invalid normalization time window")
        total = np.zeros(5)
        count = 0
        mean_velocity = np.zeros(VELOCITY_SHAPE)
        for sample_id in dataset.splits["train"]:
            x, v = dataset.sample(sample_id)
            x = x[:, :record_nt]
            total += np.sum(x, axis=(1, 2), dtype=np.float64)
            count += x.shape[1] * x.shape[2]
            mean_velocity += v
        mean = total / count
        variance = np.zeros(5)
        for sample_id in dataset.splits["train"]:
            x, _ = dataset.sample(sample_id)
            residual = x[:, :record_nt].astype(np.float64) - mean[:, None, None]
            variance += np.sum(residual**2, axis=(1, 2))
        scale = np.sqrt(variance / count)
        return cls(tuple(mean), tuple(scale), tuple(dataset.bounds), record_nt), (
            mean_velocity / len(dataset.splits["train"])
        ).astype(np.float32)

    def gather(self, x):
        x = np.asarray(x)
        if x.shape[-3:] != GATHER_SHAPE or not np.isfinite(x).all():
            raise ValueError("invalid gather")
        if self.record_nt is not None:
            x = x.copy()
            x[..., self.record_nt :, :] = 0
        result = (
            (x - np.asarray(self.mean)[:, None, None]) / np.asarray(self.scale)[:, None, None]
        ).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("normalized gather not representable")
        return result

    def for_observed_window(self, record_nt=None):
        """Retain training statistics and mask samples beyond the available recording."""
        if record_nt is None:
            return self
        limit = self.record_nt or GATHER_SHAPE[1]
        if type(record_nt) is not int or not 1 <= record_nt <= limit:
            raise ValueError(f"observed window must be between 1 and {limit} samples")
        return replace(self, record_nt=record_nt)

    def inverse_gather(self, y):
        return (
            np.asarray(y) * np.asarray(self.scale)[:, None, None]
            + np.asarray(self.mean)[:, None, None]
        )

    def velocity(self, v):
        v = np.asarray(v)
        lo, hi = self.velocity_bounds
        if (
            v.shape[-3:] != VELOCITY_SHAPE
            or not np.isfinite(v).all()
            or np.any(v < lo)
            or np.any(v > hi)
        ):
            raise ValueError("invalid physical velocity")
        return ((v - lo) / (hi - lo)).astype(np.float32)

    def inverse_velocity(self, y):
        y = np.asarray(y)
        if (
            y.shape[-3:] != VELOCITY_SHAPE
            or not np.isfinite(y).all()
            or np.any(y < 0)
            or np.any(y > 1)
        ):
            raise ValueError("invalid normalized velocity")
        lo, hi = self.velocity_bounds
        return ((hi - lo) * y + lo).astype(np.float32)
