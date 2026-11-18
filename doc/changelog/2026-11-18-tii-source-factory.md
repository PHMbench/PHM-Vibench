# TII source data factory dispatch

The TII source protocol now uses the explicit dataset adapter, per-file dataset
collection, and task-aware sampler through the default Data Factory. It retains
physical group assignments, source-only RMS weighting, projected window identity,
per-round grouped PCG64 sampling, and the existing joint training and validation
batch formats. Source inventory validation still precedes waveform access.
Validation prediction exports consume the complete validation loader, while per-file
projected tensors share storage with their source-level inventory.

Direct HDF5 projection now reads numeric or string record identifiers as HDF5 keys
and materializes each record as an array before projection. Synthetic source tests
compare this path with the inventory reader and compare the generic factory with
the previous source protocol. These checks do not qualify a target episode or a
real-data experiment.
