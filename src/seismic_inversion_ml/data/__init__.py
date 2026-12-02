"""Synthetic verification data and conventions for paired OpenFWI recordings and velocities."""

from .openfwi_spec import OPENFWI_VEL_SPEC, OpenFWIVelSpec
from .perturbations import perturb_gather
from .synthetic import layered_anomaly, relative_noise

__all__ = ["OPENFWI_VEL_SPEC", "OpenFWIVelSpec", "layered_anomaly", "perturb_gather", "relative_noise"]
