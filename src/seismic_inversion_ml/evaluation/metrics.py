"""Physical-unit model metrics and independent waveform fit."""

import numpy as np


def velocity_metrics(predicted, truth):
    predicted, truth = np.asarray(predicted, dtype=float), np.asarray(truth, dtype=float)
    if (
        predicted.shape != truth.shape
        or truth.size == 0
        or not np.isfinite(predicted).all()
        or not np.isfinite(truth).all()
        or (truth <= 0).any()
        or (predicted <= 0).any()
    ):
        raise ValueError("matched finite positive velocity fields required")
    error = predicted - truth
    return {
        "mae_m_s": float(np.mean(np.abs(error))),
        "rmse_m_s": float(np.sqrt(np.mean(error * error))),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(truth)),
    }


def waveform_residual(predicted, observed):
    predicted, observed = np.asarray(predicted, dtype=float), np.asarray(observed, dtype=float)
    if (
        predicted.shape != observed.shape
        or observed.size == 0
        or not np.isfinite(predicted).all()
        or not np.isfinite(observed).all()
    ):
        raise ValueError("matched finite waveform data required")
    norm = float(np.linalg.norm(observed))
    absolute = float(np.linalg.norm(predicted - observed))
    return {"absolute_l2": absolute, "relative_l2": absolute / norm if norm > 0 else None}
