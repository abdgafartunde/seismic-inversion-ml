"""Optional correction penalty; preserves the original common FWI objective."""

from dataclasses import replace

import numpy as np

from ..inversion.objective import FWIObjective, smoothness
from ..physics.grid import immutable_array


def correction_penalty(delta, dx, dz, smooth_weight):
    """Half mean squared correction plus squared differences of correction."""
    if not np.isfinite(smooth_weight) or smooth_weight < 0:
        raise ValueError("invalid correction smoothness")
    delta = np.asarray(delta, dtype=np.float64)
    value, grad = smoothness(delta, dx, dz)
    return (
        float(0.5 * np.mean(delta**2) + smooth_weight * value),
        delta / delta.size + smooth_weight * grad,
    )


class AnchoredObjective(FWIObjective):
    """FWI plus a fixed, learned-start-specific correction penalty."""

    def __init__(self, base, anchor, beta, smooth_weight):
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("invalid anchor weight")
        self.anchor = immutable_array(base.validate(anchor))
        self.beta = float(beta)
        self.smooth_weight = float(smooth_weight)
        correction_penalty(
            self.anchor - self.anchor, base.solver.grid.dx, base.solver.grid.dz, self.smooth_weight
        )
        super().__init__(
            base.solver,
            base.observed,
            base.transform,
            reference_velocity=base.reference_velocity,
            velocity_bounds=base.velocity_bounds,
            reference_model=base.reference,
            alpha=base.alpha,
            wavefield_mode=base.wavefield_mode,
        )

    def _penalty(self, theta):
        return correction_penalty(
            theta - self.anchor, self.solver.grid.dx, self.solver.grid.dz, self.smooth_weight
        )

    def evaluate(self, theta, *, save=True):
        ev = super().evaluate(theta, save=save)
        v, _ = self._penalty(ev.theta)
        return replace(ev, value=ev.value + self.beta * v, reg_value=ev.reg_value + self.beta * v)

    def gradient(self, evaluation, *, illumination=False):
        base = super().gradient(evaluation, illumination=illumination)
        _, g = self._penalty(evaluation.theta)
        if illumination:
            grad, illum = base
            return grad + self.beta * g, illum
        return base + self.beta * g
