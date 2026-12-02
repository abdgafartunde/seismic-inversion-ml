"""Independent compiled stencil cross-check (optional Devito dependency)."""

import importlib.util
import unittest

import numpy as np
from test_physics import tiny_solver


@unittest.skipUnless(importlib.util.find_spec("devito"), "optional Devito not installed")
class DevitoTests(unittest.TestCase):
    def test_generated_stencil_matches_reference(self):
        from seismic_inversion_ml.physics.devito_check import devito_forward

        for order, damping in ((2, False), (2, True), (4, False), (4, True)):
            solver = tiny_solver(damping=damping, space_order=order)
            m = np.full(solver.grid.shape, 2000.0**-2)
            m[3:8, 5:10] = 2300.0**-2
            reference = solver.forward(m, save=True)
            data, states = devito_forward(solver, m)
            e1 = np.linalg.norm(data - reference.data) / np.linalg.norm(reference.data)
            e2 = np.linalg.norm(states - reference.states) / np.linalg.norm(reference.states)
            print(
                f"Devito order={order} damping={damping}: gather rel-L2 {e1:.3g}; field rel-L2 {e2:.3g}"
            )
            self.assertLess(e1, 1e-10)
            self.assertLess(e2, 1e-10)
