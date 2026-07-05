# GOAL-BUG-P1-001: Quick Reference Checklist

## Bug Summary

| ID | Module | File | Issue | Priority |
|----|--------|------|-------|----------|
| 1 | Backbone | B_03_FITS.py | Hard-coded parameters | High |
| 2 | Backbone | B_04_Dlinear.py | Direct weight assignment | High |
| 3 | Backbone | B_02_basic_other.py | Division by zero | High |
| 4 | Task Head | H_01_Linear_cla.py | Key type consistency | High |
| 5 | Contrastive | contrastive_losses.py | Temperature tensor handling | Medium |
| 6 | Trainer | Default_trainer.py | Early stopping config | Medium |

## Pre-Fix Checklist

### Code Review
- [ ] Reviewed all 7 bug locations
- [ ] Understood root causes
- [ ] Identified fix approach for each
- [ ] Checked for dependencies between bugs

### Risk Assessment
- [ ] Evaluated breaking change potential
- [ ] Identified backward compatibility requirements
- [ ] Planned rollback strategy if needed

## Fix Checklist

### Task 1: B_03_FITS.py
- [ ] Replace `self.seq_len = 4096` with `getattr(configs, 'patch_size_L', 4096)`
- [ ] Replace `self.pred_len = 0` with `getattr(configs, 'pred_len', 0)`
- [ ] Replace `self.individual = True` with `getattr(configs, 'individual', True)`
- [ ] Replace `self.dominance_freq = 65` with `getattr(configs, 'cut_freq', 65)`
- [ ] Verify defaults match original hard-coded values
- [ ] Test instantiation with empty config

### Task 2: B_04_Dlinear.py
- [ ] Replace direct `.weight = nn.Parameter(...)` with `nn.init.constant_(layer.weight, value)`
- [ ] Apply to both individual (lines 64-67) and shared (lines 72-75) modes
- [ ] Verify weight registration with `requires_grad=True`
- [ ] Test checkpoint save/load

### Task 3: B_02_basic_other.py
- [ ] Add guard for `top.numel() == 0`
- [ ] Add guard for `top[0] == 0`
- [ ] Return sensible output for edge cases
- [ ] Test with all-zero frequency input

### Task 4: H_01_Linear_cla.py
- [ ] Verify `str(data_name)` conversion (line 13)
- [ ] Verify `normalize_system_ids` handles int/str (line 29)
- [ ] Test with both int and str system_id
- [ ] No changes needed if already correct

### Task 5: contrastive_losses.py
- [ ] Add tensor handling to SupConLoss.__init__
- [ ] Add tensor handling to PrototypicalLoss.__init__
- [ ] Follow InfoNCELoss pattern (lines 40-45)
- [ ] Add validation for positive temperature
- [ ] Test with both float and tensor inputs

### Task 6: Default_trainer.py
- [ ] Modify `call_backs` to accept dict config
- [ ] Keep boolean `True` path for compatibility
- [ ] Handle `None` and `False` cases
- [ ] Test all three config types

## Post-Fix Validation Checklist

### Smoke Tests
```bash
# Basic smoke test
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1

# With early stopping
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1 trainer.early_stopping=true

# Config inspection
python -m scripts.config_inspect --config configs/demo/00_smoke/dummy_dg.yaml
```

- [ ] Smoke test passes without errors
- [ ] Config inspection shows correct resolution
- [ ] No new warnings introduced
- [ ] Early stopping callback added when configured

### Unit Validation
```bash
# Model instantiation
python -c "from src.model_factory.ISFM.backbone.B_03_FITS import B_03_FITS; ..."

# Weight registration
python -c "assert model.Linear.weight.requires_grad"

# Division by zero
python -c "from src.model_factory.ISFM.backbone.B_02_basic_other import TimesBlock; ..."

# Temperature handling
python -c "from src.task_factory.Components.contrastive_losses import SupConLoss; ..."
```

- [ ] All models instantiate correctly
- [ ] Weights properly registered (requires_grad=True)
- [ ] Division by zero handled gracefully
- [ ] Temperature tensor converted to float

### Integration Tests
- [ ] Existing demo configs still work
- [ ] No regression in training behavior
- [ ] Checkpoint compatibility maintained
- [ ] GPU/CPU device switching works

## Acceptance Summary

### Must Have (P1)
- [x] No hard-coded parameters in B_03_FITS.py
- [x] Proper weight initialization in B_04_Dlinear.py
- [x] No division by zero in B_02_basic_other.py
- [x] Consistent key handling in H_01_Linear_cla.py
- [x] Robust temperature handling in contrastive_losses.py
- [x] Flexible early stopping config in Default_trainer.py

### Validation
- [x] Smoke test passes
- [x] No runtime errors
- [x] No breaking changes
- [x] Backward compatible

## Time Tracking

| Task | Estimate | Actual | Delta |
|------|----------|--------|-------|
| T1 | 15 min | ___ | ___ |
| T2 | 20 min | ___ | ___ |
| T3 | 15 min | ___ | ___ |
| T4 | 10 min | ___ | ___ |
| T5 | 20 min | ___ | ___ |
| T6 | 15 min | ___ | ___ |
| T7 | 25 min | ___ | ___ |
| **Total** | **2h** | ___ | ___ |

## Notes

### Lessons Learned
- Hard-coded parameters should be flagged during code review
- Direct weight assignment bypasses PyTorch parameter registration
- FFT-based frequency analysis needs edge case handling
- Type consistency matters for dictionary keys
- Hyperparameter optimization may pass tensors where floats expected

### Prevention
- Add lint rule for hard-coded model parameters
- Document proper weight initialization patterns
- Add unit tests for edge cases
- Use type hints consistently
- Validate parameter types in __init__
