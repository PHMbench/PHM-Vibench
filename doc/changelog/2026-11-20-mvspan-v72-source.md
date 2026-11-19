# MV-SPAN v7.2 source experiment

- `model.enable_f1_star` adds three learned complementary operator specialists per active sparse view. Their raw native descriptors pass through `asinh` and affine-free joint normalization, then reuse the anchor calibration and sampled band mask. The extension joins the fine view embedding through a zero-initialized `tanh(gamma)` multiplier and shares fine DropPath.
- During training, each extension descriptor uses activation recomputation to fit the native eight-sensor batch. The recomputed operators are deterministic and do not include the classifier's randomized masks or DropPath.
- `model.enable_f3_star` applies sensor-grouped spectral convolutions and overlapping subband pooling to the STFT fine heads. The original STFT descriptors still supply gate inputs, and the original STFT coarse heads still supply the coarse embeddings.
- F1* uses the native Task's AdamW path with decay `0.01` on extension encoder convolution and projection weights. `task.v72_ext_weight_decay` defaults to `0.01` with F1* enabled and to `0.0` otherwise. The Adam configuration for the B0 and F3*-only study arms follows the existing path.
- `forward_details` exposes raw extension and coarse features for fixed-predictor replay. `frontend_coordinates` reports the effective extension parameters used in each operator's forward path.
