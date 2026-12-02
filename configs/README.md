# Example configurations

| File | Experiment |
| --- | --- |
| [classical_independent.json](classical_independent.json) | Compare single-band and multiscale inversion with independent refined-grid observations and added noise. |
| [classical_surface.json](classical_surface.json) | Examine the effect of observing only near the surface. |
| [classical_same_grid.json](classical_same_grid.json) | Check the inversion implementation using matching generation and inversion grids. |
| [learned_flatvel.json](learned_flatvel.json) | Train a FlatVel-A velocity predictor on 700 observed time samples. |
| [learned_flatvel_full.json](learned_flatvel_full.json) | Train on all 1,000 samples using the [full-record manifest](../data/manifests/flatvel_full.json). This is the training recipe for the network used in the curved-layer hybrid comparison. |

Grid spacing and depth are specified in metres, time in seconds, wave speed in m/s and frequency in Hz. [Classical tutorial](../examples/README.md) · [Learning and refinement](../scripts/README.md)
