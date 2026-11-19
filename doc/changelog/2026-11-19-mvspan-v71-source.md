# MV-SPAN v7.1 source experiment

- MoSPE routing uses log RMS before descriptor normalization. Per-sensor anchoring includes scalar coordinates and active experts.
- Selective AdamW decays only Linear encoder and head weights and preserves the normal Task scheduler setup.
- The native trainer accepts optional `save_last`. The fault-diagnosis Pipeline accepts the existing classification hooks from programmatic callers.
