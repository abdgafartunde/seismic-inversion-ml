"""Verified finite-difference acoustic reference backend."""

from .acoustic import AcousticSolver, ForwardResult, laplacian, ricker_wavelet, sponge
from .grid import Grid, PointMap

__all__ = [
    "Grid",
    "PointMap",
    "AcousticSolver",
    "ForwardResult",
    "laplacian",
    "ricker_wavelet",
    "sponge",
]
