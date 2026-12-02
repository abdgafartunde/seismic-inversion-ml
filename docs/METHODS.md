# Inversion methods

The unknown is a two-dimensional map of subsurface wave speed $c$, measured in m/s. The observations are pressure traces recorded at receivers after each source fires. The toolkit compares three ways of estimating the same velocity map from the same observations.

## Classical full-waveform inversion

The finite-difference operator $F$ propagates acoustic waves through a constant-density medium and samples the pressure at the receivers. It takes squared slowness $m=1/c^2$. The inversion uses a dimensionless variable $\theta=(c_0/c)^2$ for a reference speed $c_0$. At frequency stage $f$, it minimizes

$$
J_f(\theta)=\tfrac12\left\|W_f\big(F(\theta/c_0^2)-d\big)\right\|_2^2
  +\alpha R(\theta-\theta_{\mathrm{ref}}).
$$

Here $d$ is the observed gather. The transform $W_f$ applies the time taper, trace weights and frequency filter fitted for that stage. The penalty $R$ measures the mean squared first differences of the departure from a reference model. Velocity bounds constrain every update. Starting with low frequencies and adding higher ones gives the optimizer a chance to align broad arrivals before fitting finer detail.

The NumPy reference solver supports user-defined acquisition geometry. For the synthetic OpenFWI FlatVel-A and CurveVel-A acquisitions, use the calibrated factory in `seismic_inversion_ml.physics.openfwi.OpenFWIAcousticSolver.vel_a()`. Its forward and adjoint operators include the effects of boundary padding and velocity-dependent damping. Dot-product and finite-difference tests check the discrete derivatives. The CPU tutorial demonstrates the classical workflow using observations generated on a finer grid with added noise. [Run the tutorial](../examples/README.md)

## Learned inversion

`CompactInversionNet` is a convolutional encoder–decoder that maps five shot gathers to a velocity image. Per-shot amplitude statistics are fitted using the training examples. The checkpoint stores those statistics, the physical velocity bounds and the input window for models trained on shortened recordings. The prediction function applies these transforms and returns velocity in m/s.

For a compatible checkpoint and a NumPy gather of shape `(5, 1000, 70)`, the following function returns one depth-by-distance image. A model trained on the first 700 samples automatically masks the remainder.

```python
from seismic_inversion_ml.learned.workflow import load_checkpoint, predict_physical


def velocity_image(checkpoint_path, gather):
    model, normalization = load_checkpoint(checkpoint_path, device="cpu")
    return predict_physical(model, normalization, gather, device="cpu")[0]
```

To use the first 700 samples with a full-record checkpoint, pass `normalization.for_observed_window(700)` in place of `normalization`. It retains the training statistics and zeros the unavailable raw samples before normalization. The [command-line workflow](../scripts/README.md) records the chosen length for subsequent physics-based refinement.

## Hybrid refinement

The hybrid uses the network prediction as the starting velocity for classical inversion. In `seismic_inversion_ml.hybrid.refinement`, `prepare_shared_objectives` fixes the observations, preprocessing, reference model, bounds and frequency stages once. Pass these objectives to `refine_velocity` to compare a classical and a learned start under the same stopping policy. The optimizer updates the velocity field and keeps the network weights fixed.

A separate depth-profile option estimates one velocity per depth while retaining full two-dimensional wave propagation. That restriction is appropriate for laterally uniform geology. For curved layers, lateral variations are part of the quantity being recovered. The reported comparisons therefore include velocity errors by depth alongside waveform fit. [Benchmark results](BENCHMARKS.md) · [Inputs and data access](DATA.md)
