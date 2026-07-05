# GOAL-BUG-P1-001: P1 High Priority Bug Fix Batch

## Goal ID

GOAL-BUG-P1-001

## Objective

Fix 7 P1-level bugs across model_factory and trainer_factory modules that affect code maintainability, configuration flexibility, and numerical stability.

## Why

These bugs were identified during code review and represent high-priority issues that:
- Reduce configuration-driven flexibility (hard-coded parameters)
- Break PyTorch parameter initialization best practices (direct weight assignment)
- Cause numerical instability (division by zero)
- Create naming inconsistencies that hinder maintainability
- Lead to runtime errors (type mismatches, missing configuration)

## Scope

Allowed to modify:
- `src/model_factory/ISFM/backbone/B_03_FITS.py` (hard-coded parameters)
- `src/model_factory/ISFM/backbone/B_04_Dlinear.py` (direct weight assignment)
- `src/model_factory/ISFM/backbone/B_02_basic_other.py` (division by zero)
- `src/model_factory/ISFM/task_head/H_01_Linear_cla.py` (dictionary key type)
- `src/task_factory/Components/contrastive_losses.py` (temperature parameter handling)
- `src/trainer_factory/Default_trainer.py` (early stopping configuration)

Out of scope:
- Breaking changes to public APIs
- Changes to config schema (unless required for fix)
- Performance optimizations (not related to bugs)

## Problem Classification

### Module 1: Backbone Models (3 bugs)

#### 1.1 Hard-coded Parameters in B_03_FITS.py
**File**: `src/model_factory/ISFM/backbone/B_03_FITS.py`
**Lines**: 13, 15, 18
**Issues**:
```python
self.seq_len = 4096# configs.patch_size_L  # Line 13
self.pred_len = 0 # configs.pred_len        # Line 14
self.individual = True # configs.individual # Line 15
self.dominance_freq = 65# configs.cut_freq  # Line 18
```
**Impact**: Cannot configure these parameters via YAML; violates config-driven design principle.
**Priority**: High (breaks configurability)

#### 1.2 Direct Weight Assignment in B_04_Dlinear.py
**File**: `src/model_factory/ISFM/backbone/B_04_Dlinear.py`
**Lines**: 64-67, 72-75
**Issues**:
```python
self.Linear_Seasonal[i].weight = nn.Parameter(...)  # Direct assignment
self.Linear_Trend[i].weight = nn.Parameter(...)      # Direct assignment
```
**Impact**: Bypasses PyTorch's parameter registration; can cause issues with optimization, device movement, and checkpointing.
**Priority**: High (breaks PyTorch best practices)

#### 1.3 Division by Zero in B_02_basic_other.py
**File**: `src/model_factory/ISFM/backbone/B_02_basic_other.py`
**Lines**: 165
**Issues**:
```python
period = x.shape[1] // top  # No zero check for 'top'
```
**Impact**: Runtime division by zero error when top_k returns 0 or when frequency calculation fails.
**Priority**: High (causes runtime crash)

### Module 2: Task Head (1 bug)

#### 2.1 Dictionary Key Type Inconsistency in H_01_Linear_cla.py
**File**: `src/model_factory/ISFM/task_head/H_01_Linear_cla.py`
**Lines**: 13
**Issues**:
```python
self.mutiple_fc[str(data_name)] = nn.Linear(args.output_dim, n_class)
# But num_classes keys might be int, causing KeyError
```
**Impact**: Runtime KeyError when system_id is int but dictionary expects str.
**Priority**: High (causes runtime crash)

### Module 3: Contrastive Losses (1 bug)

#### 3.1 Temperature Parameter Type Handling
**File**: `src/task_factory/Components/contrastive_losses.py`
**Lines**: 39-50
**Status**: PARTIALLY FIXED - Already has tensor handling in InfoNCELoss.__init__
**Issues**:
- InfoNCELoss: Has tensor handling (lines 40-45) - OK
- TripletLoss: No temperature parameter
- SupConLoss: temperature is float parameter (line 243) - needs tensor check
- PrototypicalLoss: temperature is float parameter (line 344) - needs tensor check

**Impact**: Runtime error when temperature is passed as tensor (e.g., from hyperparameter optimization).
**Priority**: Medium (already partially fixed)

### Module 4: Trainer Factory (1 bug)

#### 4.1 Early Stopping Configuration Handling
**File**: `src/trainer_factory/Default_trainer.py`
**Lines**: 138-140
**Issues**:
```python
if getattr(args, "early_stopping", False):
    early_stopping = create_early_stopping_callback(args)
    callback_list.append(early_stopping)
```
**Impact**: Early stopping only enabled when explicitly True; no support for dict/object configuration. Limited flexibility.
**Priority**: Medium (feature limitation, not a bug)

## Required Behavior

### 1. B_03_FITS.py - Config-driven Parameters
**Fix**:
```python
# Before (hard-coded):
self.seq_len = 4096# configs.patch_size_L
self.dominance_freq = 65# configs.cut_freq

# After (config-driven):
self.seq_len = getattr(configs, 'patch_size_L', 4096)
self.pred_len = getattr(configs, 'pred_len', 0)
self.individual = getattr(configs, 'individual', True)
self.dominance_freq = getattr(configs, 'cut_freq', 65)
```

### 2. B_04_Dlinear.py - Proper Weight Initialization
**Fix**:
```python
# Before (direct assignment):
self.Linear_Seasonal[i].weight = nnParameter(...)

# After (use nn.init):
nn.init.constant_(self.Linear_Seasonal[i].weight, 1 / self.patch_size_L)
nn.init.constant_(self.Linear_Trend[i].weight, 1 / self.patch_size_L)
```

### 3. B_02_basic_other.py - Division by Zero Guard
**Fix**:
```python
# Before:
period = x.shape[1] // top

# After:
if top.numel() == 0 or top[0] == 0:
    return x  # or handle gracefully
period = x.shape[1] // (top[0] if top.numel() > 0 else 1)
```

### 4. H_01_Linear_cla.py - Consistent Key Types
**Fix**: Already uses `str(data_name)` on line 13. Verify that calling code always passes system_id as str or int (normalize_system_ids handles this on line 29). Current implementation is correct.

### 5. contrastive_losses.py - Temperature Parameter Robustness
**Fix**: Apply same tensor handling from InfoNCELoss to SupConLoss and PrototypicalLoss.

### 6. Default_trainer.py - Flexible Early Stopping Config
**Fix**:
```python
# Before:
if getattr(args, "early_stopping", False):

# After:
early_stopping_config = getattr(args, "early_stopping", None)
if early_stopping_config:
    if isinstance(early_stopping_config, dict):
        callback_list.append(EarlyStopping(**early_stopping_config))
    elif early_stopping_config is True:
        callback_list.append(create_early_stopping_callback(args))
```

## Deliverables

### Code Changes
1. Fixed B_03_FITS.py with config-driven parameters
2. Fixed B_04_Dlinear.py with proper weight initialization
3. Fixed B_02_basic_other.py with division by zero guard
4. Verified H_01_Linear_cla.py key type handling
5. Enhanced contrastive_losses.py temperature parameter handling
6. Enhanced Default_trainer.py early stopping configuration

### Validation Evidence
- Smoke test passes: `python main.py --config configs/demo/00_smoke/dummy_dg.yaml`
- All affected backbones instantiate correctly
- Early stopping callback configures properly
- Unit tests for division by zero scenarios

## Acceptance Criteria

### Core Criteria
- [ ] All hard-coded parameters in B_03_FITS.py are config-driven with sensible defaults
- [ ] B_04_Dlinear.py uses nn.init.* instead of direct weight assignment
- [ ] B_02_basic_other.py handles top_k == 0 gracefully without division by zero
- [ ] H_01_Linear_cla.py handles both int and str system_id keys (current implementation verified)
- [ ] All contrastive losses handle tensor temperature parameters
- [ ] Default_trainer.py supports both boolean and dict early_stopping config

### Validation Criteria
- [ ] Smoke test completes without errors
- [ ] No KeyError or TypeError in system_id handling
- [ ] Early stopping configures from both boolean and dict sources
- [ ] Division by zero scenarios return gracefully (not crash)

## Validation Commands

```bash
# Smoke test
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1

# Test backbone instantiation
python -c "
from src.model_factory.ISFM.backbone.B_03_FITS import B_03_FITS
from src.model_factory.ISFM.backbone.B_04_Dlinear import B_04_Dlinear
from argparse import Namespace

class Config:
    patch_size_L = 256
    pred_len = 0
    individual = False
    cut_freq = 65
    output_dim = 128

cfg = Config()
m1 = B_03_FITS(cfg)
m2 = B_04_Dlinear(cfg)
print('Backbones instantiate correctly')
"

# Test contrastive losses with tensor temperature
python -c "
import torch
from src.task_factory.Components.contrastive_losses import InfoNCELoss, SupConLoss, PrototypicalLoss

# Test with float (default)
loss1 = InfoNCELoss(temperature=0.07)
print('Float temperature OK')

# Test with tensor (should not crash)
temp_tensor = torch.tensor(0.07)
loss2 = InfoNCELoss(temperature=temp_tensor)
print('Tensor temperature OK')
"

# Test early stopping config
python -c "
from src.trainer_factory.Default_trainer import call_backs
from argparse import Namespace

# Test with boolean True
args_true = Namespace(early_stopping=True, monitor='val_loss', patience=10)
callbacks_true = call_backs(args_true, '.')
print(f'Boolean config: {len(callbacks_true)} callbacks')

# Test with dict
args_dict = Namespace(early_stopping={'monitor': 'val_loss', 'patience': 5}, monitor='val_loss', patience=10)
callbacks_dict = call_backs(args_dict, '.')
print(f'Dict config: {len(callbacks_dict)} callbacks')
"
```

## Failure Handling

Report `CODE_CHANGE_FAILED` if:
- Any file modification breaks existing functionality
- Config inspection fails after changes
- Smoke test fails with new errors

Report `VALIDATION_FAILED` if:
- Validation commands raise exceptions
- Division by zero still causes crash
- Early stopping config is ignored

## Time Estimate

| Task | Estimate | Dependencies |
|------|----------|--------------|
| 1. B_03_FITS.py config-driven | 15 min | None |
| 2. B_04_Dlinear.py weight init | 20 min | None |
| 3. B_02_basic_other.py div-by-zero | 15 min | None |
| 4. H_01_Linear_cla.py verification | 10 min | None |
| 5. contrastive_losses.py temp | 20 min | None |
| 6. Default_trainer.py early stop | 15 min | None |
| 7. Validation & smoke test | 25 min | All above |
| **Total** | **2 hours** | - |

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Breaking existing configs | Low | High | Provide sensible defaults for new getattr() calls |
| Checkpoint incompatibility | Low | Medium | Weight initialization change should be transparent |
| Performance regression | Low | Low | Guards only add minimal overhead |
| API breaking change | Very Low | High | No public API changes, only internal fixes |

## Review Checklist

- [ ] B_03_FITS.py: All hard-coded values now use getattr() with defaults
- [ ] B_04_Dlinear.py: Weight initialization uses nn.init.* methods
- [ ] B_02_basic_other.py: Division by zero has guard clause
- [ ] H_01_Linear_cla.py: Key type handling verified correct
- [ ] contrastive_losses.py: Temperature handles tensor inputs
- [ ] Default_trainer.py: Early stopping supports dict config
- [ ] All changes maintain backward compatibility
- [ ] Smoke test passes
- [ ] No new warnings or errors introduced

## Related Issues

- P0-002: Strict preflight validation (catches these bugs early)
- P0-006: Missing metric reasons (related to proper error handling)
- P1-002: Sampler guards (similar defensive programming pattern)

## Notes

### Root Causes
1. **Hard-coding**: Early prototyping code never refactored for config-driven design
2. **Weight assignment**: Developer unfamiliarity with PyTorch parameter initialization patterns
3. **Division by zero**: Missing edge case handling in FFT-based frequency analysis
4. **Type inconsistency**: Implicit assumption that system_id is always str

### Prevention
- Add lint rule: `no-hard-coded-parameters-in-models`
- Add code review checklist: "Use nn.init.* for weight initialization"
- Add unit test: "Test top_k == 0 edge case"
- Add type hints: `system_id: Union[int, str]`

### Post-Fix Improvements
- Consider adding config validation warnings for missing parameters
- Add integration tests for all backbone models
- Document proper weight initialization patterns in model_factory/CLAUDE.md
