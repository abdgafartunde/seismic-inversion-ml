# Benchmark measurements

[Measurements](measurements.json) contains the case-level values behind the [reported results](../docs/BENCHMARKS.md). From the repository root, run the following command to recompute the tables, paired improvement counts and full-record waveform check. It uses the Python standard library.

```sh
python3 benchmarks/summarize.py
```

Velocity errors are in m/s. Waveform errors are stored as norm ratios and multiplied by 100 for display. Each simulation uses 70 depth rows on the OpenFWI grid. Deep error covers the bottom 23 rows, and late waveform error divides the residual norm over samples 400–699 by the observation norm over the same samples.

| Measurement group | Cases and interpretation |
| --- | --- |
| `synthetic_cpu` | One refined-grid synthetic case with 1% added noise and two receiver lines. Starting, single-band and multiscale velocity errors correspond to the [runnable CPU tutorial](../examples/README.md). |
| `full_record_waveform` | Full 1,000-sample recordings at the known velocity for 44 FlatVel-A and six CurveVel-A models. A case passes with relative error at most 0.001, cosine similarity at least 0.9999 and median absolute peak-arrival discrepancy at most one sample. |
| `objective_gradient` | Three perturbation directions at CurveVel-A case `49:0`. Each row gives the relative difference between an adjoint directional derivative and a centered finite difference at the three listed step sizes. |
| `flat_training_window` | Paired errors for each of 64 flat models and each of three training seeds. Both networks see the first 700 samples. The `full_training` model trained on 1,000 samples and the `early_training` model trained on 700. The improvement count averages seed differences within each model first. |
| `flat_classical` | Four flat models, two parameterizations, two stopping policies. Equal work allows 12 joint forward/adjoint evaluations per stage. Practical stopping allows up to 120 accepted iterations and 240 joint evaluations per stage. |
| `curved_transfer` | Four curved models, with one classical inversion per model and three trained seeds per learned method. The hybrid starts from the full-record-trained network, with late inputs masked. Each physics-based refinement spans three frequency stages. |
| `flat_layer_noise` | Four clean models and three independent 5% noise draws on each of two of those models. The disturbances occupy 5–18 Hz. Clean and noisy groups use different numbers of geological models. Compare the same case IDs to measure the effect of noise. |

The optional projected hybrid fits a piecewise-constant, nondecreasing depth profile to a two-dimensional hybrid reconstruction. With clean observations, this raised mean interface recall from 82.46% to 90.83% and increased waveform error from 3.20% to 6.34% across four flat models. Recall counts true jumps of at least 50 m/s that have a matched predicted peak within three vertical grid intervals in the same column. Under 5% in-band noise, the projected hybrid's mean velocity error was 91.45 m/s across six draws, compared with 104.36 m/s for learned inference. One draw worsened after refinement and projection. These experiments assume laterally uniform layers with increasing speed.

For the flat classical and noise comparisons, both starts used a survey with source and receiver coordinates translated one grid cell to the right. The full-record verification and curved-layer comparisons used the calibrated origin at horizontal index zero. The translation matters particularly for late arrivals.

Case identifiers use `shard:row` with zero-based rows. The `data_sha256` and `checkpoint_sha256` records identify the exact inputs for independent comparisons. The benchmark summary can be recalculated directly from the supplied measurements. Repeating an inversion from the waveforms requires obtaining the paired data and, for learned initialization, supplying the corresponding weights. [OpenFWI data and acquisition example](../docs/DATA.md) · [Inversion methods](../docs/METHODS.md)
