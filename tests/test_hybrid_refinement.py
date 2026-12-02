"""Verify the shared objective and initialization-only warm-start policy."""

import importlib.util
import unittest

import numpy as np

from seismic_inversion_ml.hybrid.refinement import prepare_shared_objectives, refine_velocity
from seismic_inversion_ml.inversion import velocity_to_theta
from seismic_inversion_ml.physics import Grid
from seismic_inversion_ml.physics.openfwi import OpenFWIAcousticSolver


@unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy not installed")
class HybridTests(unittest.TestCase):
    def test_shared_objective_and_equal_allowance(self):
        nt = 45
        t = np.arange(nt)
        s = OpenFWIAcousticSolver(
            Grid(5, 6, 10.0, 10.0, 3),
            dt=0.001,
            nt=nt,
            sources_zx=[[0, 1], [0, 4]],
            receivers_zx=[[0, 0], [0, 2], [0, 4], [2, 3], [4, 5]],
            wavelet=np.exp(-(((t - 4) / 2.0) ** 2)),
            max_velocity=3300.0,
            temperature=10.0,
            reflection=0.8,
        )
        reference = np.full(s.grid.shape, 2000.0)
        truth = reference.copy()
        truth[2:] = 2350.0
        learned = reference.copy()
        learned[2:] = 2240.0
        obs = s.forward(truth**-2).data
        stages = prepare_shared_objectives(
            s,
            obs,
            reference,
            reference_velocity=2000.0,
            velocity_bounds=(1500.0, 3300.0),
            frequencies=(40.0, 80.0),
            alpha=0.01,
            preprocessing={"balance": True, "rms_floor": 0.2},
        )
        theta_ref = velocity_to_theta(reference, 2000.0)
        for _, o in stages:
            np.testing.assert_array_equal(o.reference, theta_ref)
        same = velocity_to_theta(learned, 2000.0)
        # Changing initial variable does not refit a data transform or move the reference.
        before = stages[-1][1].evaluate(same).value
        options = {
            "max_iterations": 15,
            "max_evaluations": 5,
            "max_seconds": 30.0,
            "gradient_abs_tol": 1e-8,
            "gradient_relative_tol": 0.001,
        }
        for initial in (reference, learned):
            c, result = refine_velocity(
                stages, initial, reference_velocity=2000.0, options=options, precondition=True
            )
            self.assertTrue(result["completed_schedule"])
            self.assertTrue(result["all_accepted_monotonic"])
            self.assertTrue(np.all((c >= 1500) & (c <= 3300)))
            for r in result["stages"]:
                self.assertLessEqual(r["forward_calls"], 5)
                self.assertEqual(r["forward_calls"], r["adjoint_calls"])
                self.assertEqual(r["recomputation_forwards"], 0)
                self.assertLessEqual(r["final_objective"], r["initial_objective"])
        self.assertEqual(stages[-1][1].evaluate(same).value, before)
        for _, o in stages:
            np.testing.assert_array_equal(o.reference, theta_ref)
        with self.assertRaises(ValueError):
            refine_velocity(
                stages, learned, reference_velocity=2500.0, options=options, precondition=True
            )
