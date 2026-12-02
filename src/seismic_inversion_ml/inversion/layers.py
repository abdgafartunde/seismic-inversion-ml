"""Projection for a geological prior of flat, nondecreasing velocity layers."""

import numpy as np

from ..physics.grid import finite_array, integer


def project_flat_layers(velocity, *, min_thickness=3, segment_cost=10000.0):
    """Return a laterally constant, piecewise constant, increasing velocity map.

    Pool adjacent violators in the lateral mean depth profile. On that
    monotone fit, minimize the sum of squared residuals plus a fixed cost
    per additional segment, subject to the minimum thickness in grid cells.
    The objective counts one residual per depth cell, independent of width.
    """
    raw = np.asarray(velocity)
    if raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError("expected a nonempty depth-by-distance velocity map")
    c = finite_array(raw, raw.shape, "velocity")
    if c.min() <= 0:
        raise ValueError("velocity must be positive")
    minimum = integer(min_thickness, "minimum layer thickness", 1)
    if minimum > c.shape[0] or not np.isfinite(segment_cost) or segment_cost < 0:
        raise ValueError("invalid layer thickness or segment cost")

    means = []
    sizes = []
    for value in c.mean(axis=1):
        means.append(float(value))
        sizes.append(1)
        while len(means) >= 2 and means[-2] > means[-1]:
            n = sizes[-2] + sizes[-1]
            means[-2:] = [(sizes[-2] * means[-2] + sizes[-1] * means[-1]) / n]
            sizes[-2:] = [n]
    profile = np.repeat(means, sizes)
    centered = profile - profile[0]
    sums = np.r_[0.0, np.cumsum(centered)]
    squares = np.r_[0.0, np.cumsum(centered**2)]
    ndepth = len(profile)
    best = np.full(ndepth + 1, np.inf)
    previous = np.zeros(ndepth + 1, dtype=int)
    best[0] = -segment_cost
    for stop in range(minimum, ndepth + 1):
        start = np.arange(stop - minimum + 1)
        variance = squares[stop] - squares[start] - (sums[stop] - sums[start]) ** 2 / (stop - start)
        costs = best[start] + np.maximum(0.0, variance) + segment_cost
        previous[stop] = int(np.argmin(costs))
        best[stop] = costs[previous[stop]]
    layered = np.empty_like(profile)
    stop = ndepth
    while stop:
        start = previous[stop]
        layered[start:stop] = profile[start:stop].mean()
        stop = start
    return np.broadcast_to(layered[:, None], c.shape).copy()
