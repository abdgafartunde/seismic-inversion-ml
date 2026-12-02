"""Published OpenFWI Vel-family specification and a candidate reference setup.

This is not a reproduction of the benchmark's data-generation code.
"""

from dataclasses import dataclass

from ..physics import AcousticSolver, Grid, ricker_wavelet
from ..physics.grid import finite_array, integer


@dataclass(frozen=True)
class OpenFWIVelSpec:
    """Published simulation dimensions; recording alignment remains unverified."""

    grid: Grid = Grid(70, 70, 10.0, 10.0, 120)
    dt: float = 0.001
    simulation_nt: int = 1001
    stored_nt: int = 1000
    dominant_hz: float = 15.0
    space_order: int = 4
    max_velocity: float = 4500.0
    sources: tuple = tuple((140.0 * i, 0.0) for i in range(5))
    receivers: tuple = tuple((10.0 * i, 0.0) for i in range(70))

    def candidate_solver(self, background_velocity, *, wavelet=None, memory_limit_mb=768.0):
        """Use reference sponge and source conventions, not assumed benchmark parity."""
        if wavelet is None:
            wavelet = ricker_wavelet(self.simulation_nt, self.dt, self.dominant_hz)
        return AcousticSolver(
            self.grid,
            dt=self.dt,
            nt=self.simulation_nt,
            sources=self.sources,
            receivers=self.receivers,
            wavelet=wavelet,
            background_velocity=background_velocity,
            max_velocity=self.max_velocity,
            space_order=self.space_order,
            memory_limit_mb=memory_limit_mb,
        )

    def align_recording(self, gather, *, sample_start):
        """Explicit candidate crop; caller must establish alignment against real data."""
        start = integer(sample_start, "sample_start", 0)
        if start > self.simulation_nt - self.stored_nt:
            raise ValueError("candidate crop is outside simulated time levels")
        d = finite_array(
            gather, (len(self.sources), self.simulation_nt, len(self.receivers)), "gather"
        )
        return d[:, start : start + self.stored_nt, :].copy()


OPENFWI_VEL_SPEC = OpenFWIVelSpec()
