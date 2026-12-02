# OpenFWI sample manifest

[flatvel_matched.json](flatvel_matched.json) identifies the paired seismic and velocity files, SHA-256 checksums, array conventions and disjoint sample lists for the FlatVel-A experiment. Row indices are zero-based. The manifest is used by the [training workflow](../../scripts/README.md). See [data and terms](../../docs/DATA.md) for the upstream source.

[flatvel_full.json](flatvel_full.json) identifies the original full-record experiment. Both manifests use the same 2,000 training and 250 validation cases. Their assessment lists differ. The original full-record experiment used 128 cases, and the paired training-window comparison evaluated both sets of predictors on the 64 fresh cases listed in the matched-window manifest. Each checkpoint retains the identity of the manifest used to train it.
