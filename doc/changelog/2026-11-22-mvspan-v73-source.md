# MV-SPAN v7.3 source study factors

- `model.enable_g2_star` (default off) opens a bounded readout calibration on the
  `anchored_ms` coarse anchoring branch: every per-view `coarse_normalizers`
  LayerNorm becomes a `BoundedCoarseAffine` with
  `gamma = 1 + 0.85 * tanh(w)` and `beta = 0.5 * tanh(b)` after the unchanged
  affine-free normalization. Both coordinates initialize at the exact identity
  (zeros, no RNG draw), so the disabled arm stays bit-identical to the v7.2
  baseline while the enabled arm gives every coarse descriptor coordinate a
  live gradient that acts on the forward from the first optimizer step. The
  calibration is non-annihilating (`gamma >= 0.15`), shift-bounded
  (`|beta| <= 0.5`), falls into the zero-decay parameter group, and adds
  `2 * sum(coarse_dims)` parameters (C=1: 586; C=3: 1758; C=8: 4688). The
  switch requires `readout_mode=anchored_ms`; the STFT fine encoders, fine path,
  AC gate and view set are untouched, and the factor composes with F1*/F3*
  without new interactions.
- `task.scheduler` now also accepts the plain scheduler name (`scheduler:
  "cosine"`) in addition to the historical `{"name": ..., "options": ...}`
  mapping; an empty string fails. Previously a string value silently produced
  no scheduler at all.
- `task.warmup_epochs` (default 0) adds a per-epoch linear warmup from
  `base_lr / warmup_epochs` to `base_lr` over the first `warmup_epochs` epochs,
  then the unchanged cosine annealing over the remaining horizon
  (`T_max - warmup_epochs`, continuous at the milestone). It is defined for the
  cosine scheduler only; negative, fractional, or horizon-consuming requests
  fail at configure time instead of being rounded.
- `task.label_smoothing` (default 0.0) configures `nn.CrossEntropyLoss(label_smoothing=...)`
  for `task.loss=CE`; positive values with any other loss, or values outside
  `[0, 1)`, fail in `get_loss_fn`.
- EMA/SWA weight averaging is deliberately not done in v7.3: averaging weights
  across epochs conflicts with the strict per-checkpoint restore contract used
  by the source screen, so the stabilization question stays with the schedule
  factors above.
