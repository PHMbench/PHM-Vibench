# MVSPAN v5 and opt-in source-screen reproducibility

- Add the direct ten-view MVSPAN model with feature, additive, ungated, and
  view-wise controls and explicit normalized-descriptor intervention interfaces.
  It is a separate model from the earlier frozen-reference residual model.
- The standard system batch sampler accepts an optional
  `data.train_sampler_seed`; its private RNG keeps epoch order independent of
  Python random draws made elsewhere. Omission retains the previous behavior.
- The classification runtime accepts optional boolean
  `environment.reset_rng_before_fit`, default `false`, to reseed the training
  random streams after all components and hooks are built. Model initialization
  still occurs after the original initial seed.
- These changes make no diagnostic or held-out-domain performance claim. The
  complete training and evaluation lifecycle remains the existing native path.
