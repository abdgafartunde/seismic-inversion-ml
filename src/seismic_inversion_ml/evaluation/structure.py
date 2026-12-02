"""Column-wise interface position and contrast metrics for piecewise layers."""

import numpy as np

from ..physics.grid import finite_array, integer, positive


def layer_interface_metrics(estimate, truth, *, dz=10.0, min_jump=50.0, radius=3):
    """Evaluate the position, contrast and interior variation of layered maps.

    Interfaces are truth jumps at least min_jump m/s in one vertical step.
    Prediction candidates are local maxima of absolute increments above that
    threshold, using the first index of a plateau. Assign each candidate to
    its nearest true interface in the same column, within radius grid steps.
    Each interface retains its nearest candidate (larger amplitude breaks ties).
    Contrast is the signed difference between adjacent layer averages, using
    truth segment masks for both fields, including missed interfaces. Interior
    variation is averaged only over exactly constant true vertical edges.
    Conditional displacement is returned alongside recall and precision.
    """
    raw = np.asarray(truth)
    if raw.ndim != 2 or min(raw.shape) < 1 or raw.shape[0] < 2:
        raise ValueError("expected layered maps with at least two depth samples")
    c = finite_array(estimate, raw.shape, "estimated velocity")
    t = finite_array(truth, raw.shape, "true velocity")
    step = positive(dz, "depth spacing")
    threshold = positive(min_jump, "minimum jump")
    reach = integer(radius, "matching radius", 0)
    dt, dc = np.diff(t, axis=0), np.diff(c, axis=0)
    interior = dt == 0.0
    position_errors = []
    contrast_errors = []
    ntruth = npred = 0
    for col in range(t.shape[1]):
        edges = np.flatnonzero(abs(dt[:, col]) >= threshold)
        magnitude = abs(dc[:, col])
        peak = (magnitude > np.r_[-np.inf, magnitude[:-1]]) & (
            magnitude >= np.r_[magnitude[1:], -np.inf]
        )
        candidates = np.flatnonzero(peak & (magnitude >= threshold))
        ntruth += len(edges)
        npred += len(candidates)
        if not edges.size:
            continue
        closest = (
            np.argmin(abs(candidates[:, None] - edges[None, :]), axis=1) if candidates.size else []
        )
        for j, edge in enumerate(edges):
            eligible = candidates[(np.asarray(closest) == j) & (abs(candidates - edge) <= reach)]
            if eligible.size:
                position_errors.append(float(np.min(abs(eligible - edge)) * step))
        boundaries = np.r_[0, edges + 1, t.shape[0]]
        layer_bias = np.asarray(
            [
                np.mean(c[top:bottom, col] - t[top:bottom, col])
                for top, bottom in zip(boundaries[:-1], boundaries[1:], strict=True)
            ]
        )
        contrast_errors.extend(np.diff(layer_bias).tolist())
    nmatched = len(position_errors)
    return {
        "true_interfaces": ntruth,
        "predicted_peaks": npred,
        "matches": nmatched,
        "matched_fraction": nmatched / ntruth if ntruth else None,
        "peak_precision": nmatched / npred if npred else None,
        "matched_displacement_m": float(np.mean(position_errors)) if position_errors else None,
        "signed_contrast_bias_m_s": float(np.mean(contrast_errors)) if contrast_errors else None,
        "contrast_mae_m_s": float(np.mean(np.abs(contrast_errors))) if contrast_errors else None,
        "within_layer_variation_m_s_per_step": float(np.mean(abs(dc[interior])))
        if interior.any()
        else None,
    }
