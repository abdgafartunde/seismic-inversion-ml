"""Depth-profile restriction of a two-dimensional physical FWI objective."""

import numpy as np

from ..physics.grid import FrozenConfiguration, finite_array


class DepthProfileObjective(FrozenConfiguration):
    """Evaluate J(Eq) with E repeating each depth across horizontal grid points.

    A profile q contains one scaled squared slowness per depth. The Euclidean
    adjoint of E sums along the horizontal axis. The summed, nonnegative
    illumination proxy is used only for optimizer coordinate scaling.
    """

    def __init__(self, objective):
        self.base = objective
        self.shape = objective.solver.grid.shape
        self.bounds = objective.bounds
        self.gradient_forward_cost = objective.gradient_forward_cost
        self._freeze()

    def expand(self, profile):
        q = finite_array(profile, (self.shape[0],), "depth profile")
        return np.broadcast_to(q[:, None], self.shape)

    def validate(self, profile):
        expanded = self.base.validate(self.expand(profile))
        return expanded[:, 0]

    def evaluate(self, profile, *, save=True):
        return self.base.evaluate(self.expand(profile), save=save)

    def gradient(self, evaluation, *, illumination=False):
        answer = self.base.gradient(evaluation, illumination=illumination)
        if illumination:
            grad, weights = answer
            return grad.sum(axis=1), weights.sum(axis=1)
        return answer.sum(axis=1)
