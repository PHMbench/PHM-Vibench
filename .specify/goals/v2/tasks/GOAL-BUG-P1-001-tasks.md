# GOAL-BUG-P1-001: Task Breakdown

## Task Summary

修复 P1 级别的 7 个 Bug，涵盖 model_factory 和 trainer_factory 模块。

**Estimated Time**: 2 hours
**Priority**: P1 (High)
**Complexity**: Low-Medium (mostly straightforward fixes)

---

## Task List

### Task 1: Fix Hard-coded Parameters in B_03_FITS.py
**ID**: BUG-P1-001-T1
**File**: `src/model_factory/ISFM/backbone/B_03_FITS.py`
**Lines**: 13, 14, 15, 18
**Estimate**: 15 minutes

**Changes**:
```python
# Line 13: self.seq_len = 4096# configs.patch_size_L
self.seq_len = getattr(configs, 'patch_size_L', 4096)

# Line 14: self.pred_len = 0 # configs.pred_len
self.pred_len = getattr(configs, 'pred_len', 0)

# Line 15: self.individual = True # configs.individual
self.individual = getattr(configs, 'individual', True)

# Line 18: self.dominance_freq = 65# configs.cut_freq
self.dominance_freq = getattr(configs, 'cut_freq', 65)
```

**Validation**:
```bash
python -c "from src.model_factory.ISFM.backbone.B_03_FITS import B_03_FITS; from argparse import Namespace; c = Namespace(); B_03_FITS(c)"
```

**Acceptance**:
- [ ] No hard-coded numeric values remain
- [ ] All parameters have sensible defaults
- [ ] Instantiation works with empty config object

---

### Task 2: Fix Direct Weight Assignment in B_04_Dlinear.py
**ID**: BUG-P1-001-T2
**File**: `src/model_factory/ISFM/backbone/B_04_Dlinear.py`
**Lines**: 64-67, 72-75
**Estimate**: 20 minutes

**Changes**:
```python
# Lines 64-67 (individual mode)
# BEFORE:
self.Linear_Seasonal[i].weight = nn.Parameter(
    (1 / self.patch_size_L) * torch.ones([self.patch_size_L, self.patch_size_L]))
self.Linear_Trend[i].weight = nn.Parameter(
    (1 / self.patch_size_L) * torch.ones([self.patch_size_L, self.patch_size_L]))

# AFTER:
nn.init.constant_(self.Linear_Seasonal[i].weight, 1 / self.patch_size_L)
nn.init.constant_(self.Linear_Trend[i].weight, 1 / self.patch_size_L)

# Lines 72-75 (shared mode)
# BEFORE:
self.Linear_Seasonal.weight = nn.Parameter(...)
self.Linear_Trend.weight = nn.Parameter(...)

# AFTER:
nn.init.constant_(self.Linear_Seasonal.weight, 1 / self.patch_size_L)
nn.init.constant_(self.Linear_Trend.weight, 1 / self.patch_size_L)
```

**Validation**:
```bash
python -c "
from src.model_factory.ISFM.backbone.B_04_Dlinear import B_04_Dlinear
import torch
from argparse import Namespace

c = Namespace(num_patches=256, output_dim=128)
m = B_04_Dlinear(c)
assert m.Linear_Seasonal.weight.requires_grad, 'Weight not registered!'
print('Weight registration OK')
"
```

**Acceptance**:
- [ ] No direct `.weight = nn.Parameter()` assignments
- [ ] All weights properly registered (requires_grad=True)
- [ ] Model can be moved to GPU without errors
- [ ] Checkpoint saving/loading works

---

### Task 3: Fix Division by Zero in B_02_basic_other.py
**ID**: BUG-P1-001-T3
**File**: `src/model_factory/ISFM/backbone/B_02_basic_other.py`
**Line**: 165
**Estimate**: 15 minutes

**Changes**:
```python
# Line 165 in TimesBlock.forward()
# BEFORE:
period = x.shape[1] // top

# AFTER:
if top.numel() == 0 or top[0] == 0:
    # No valid frequency peaks, return input unchanged
    return x
period = x.shape[1] // (top[0] if top.numel() > 0 else 1)
```

**Validation**:
```bash
python -c "
import torch
from src.model_factory.ISFM.backbone.B_02_basic_other import TimesBlock

# Test with all-zero frequency (edge case)
m = TimesBlock()
x = torch.zeros(1, 100, 64)
output = m(x)  # Should not crash
print('Division by zero handled correctly')
"
```

**Acceptance**:
- [ ] No ZeroDivisionError when frequency[0] == 0
- [ ] Handles empty top_k tensor gracefully
- [ ] Returns sensible output for edge cases

---

### Task 4: Verify H_01_Linear_cla.py Key Type Handling
**ID**: BUG-P1-001-T4
**File**: `src/model_factory/ISFM/task_head/H_01_Linear_cla.py`
**Lines**: 13, 29-31
**Estimate**: 10 minutes

**Analysis**:
- Line 13: `self.mutiple_fc[str(data_name)] = ...` - Already converts to str
- Line 29: `normalize_system_ids(system_id, ...)` - Already handles conversion
- Line 30-31: Converts sid to int, then back to str for lookup

**Status**: VERIFIED CORRECT - No changes needed

**Validation**:
```bash
python -c "
from src.model_factory.ISFM.task_head.H_01_Linear_cla import H_01_Linear_cla
import torch
from argparse import Namespace

args = Namespace(output_dim=128, num_classes={'1': 10, '2': 8})
head = H_01_Linear_cla(args)
x = torch.randn(4, 128)

# Test with int
out1 = head(x, system_id=1)
# Test with str
out2 = head(x, system_id='1')
assert out1.shape == out2.shape, 'Int/str mismatch!'
print('Key type handling OK')
"
```

**Acceptance**:
- [ ] Int system_id works
- [ ] Str system_id works
- [ ] No KeyError for either type

---

### Task 5: Enhance Temperature Parameter Handling in contrastive_losses.py
**ID**: BUG-P1-001-T5
**File**: `src/task_factory/Components/contrastive_losses.py`
**Classes**: SupConLoss, PrototypicalLoss
**Estimate**: 20 minutes

**Changes**:

Apply InfoNCELoss-style tensor handling to other classes:

```python
# SupConLoss.__init__ (after line 251)
def __init__(self, temperature: float = 0.07, contrast_mode: str = 'all', base_temperature: float = 0.07):
    super().__init__()

    # Add tensor handling like InfoNCELoss
    if isinstance(temperature, torch.Tensor):
        if temperature.numel() == 1:
            temperature = temperature.item()
        else:
            temperature = temperature[0].item() if temperature.numel() > 0 else 0.07

    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    self.temperature = temperature
    self.contrast_mode = contrast_mode
    self.base_temperature = float(base_temperature)  # Also handle tensor

# PrototypicalLoss.__init__ (after line 350)
def __init__(self, distance_fn: str = 'euclidean', temperature: float = 1.0):
    super().__init__()

    # Add tensor handling
    if isinstance(temperature, torch.Tensor):
        temperature = temperature.item() if temperature.numel() == 1 else 1.0

    self.distance_fn = distance_fn.lower()
    self.temperature = float(temperature)
```

**Validation**:
```bash
python -c "
import torch
from src.task_factory.Components.contrastive_losses import InfoNCELoss, SupConLoss, PrototypicalLoss

temp_tensor = torch.tensor(0.07)
losses = [
    InfoNCELoss(temperature=temp_tensor),
    SupConLoss(temperature=temp_tensor),
    PrototypicalLoss(temperature=temp_tensor)
]
print('All losses handle tensor temperature')
"
```

**Acceptance**:
- [ ] All contrastive losses accept tensor temperature
- [ ] Raises ValueError for non-positive temperature
- [ ] Converts to float internally

---

### Task 6: Enhance Early Stopping Configuration in Default_trainer.py
**ID**: BUG-P1-001-T6
**File**: `src/trainer_factory/Default_trainer.py`
**Lines**: 138-140, 171-190
**Estimate**: 15 minutes

**Changes**:

```python
# Modify call_backs function (lines 138-140)
# BEFORE:
if getattr(args, "early_stopping", False):
    early_stopping = create_early_stopping_callback(args)
    callback_list.append(early_stopping)

# AFTER:
early_stopping_config = getattr(args, "early_stopping", None)
if early_stopping_config is not None:
    if isinstance(early_stopping_config, dict):
        # Direct dict config
        callback_list.append(EarlyStopping(**early_stopping_config))
    elif early_stopping_config is True:
        # Legacy boolean config
        early_stopping = create_early_stopping_callback(args)
        callback_list.append(early_stopping)
    # If False or None, don't add early stopping
```

**Validation**:
```bash
python -c "
from src.trainer_factory.Default_trainer import call_backs
from argparse import Namespace

# Test None (should not add)
args_none = Namespace()
callbacks = call_backs(args_none, '.')
print(f'None config: {len([c for c in callbacks if c.__class__.__name__ == \"EarlyStopping\"])} ES callbacks')

# Test True (should add with defaults)
args_true = Namespace(early_stopping=True, monitor='val_loss', patience=10, save_top_k=1)
callbacks = call_backs(args_true, '.')
print(f'True config: {len([c for c in callbacks if c.__class__.__name__ == \"EarlyStopping\"])} ES callbacks')

# Test dict (should add with custom values)
args_dict = Namespace(early_stopping={'monitor': 'val_acc', 'patience': 5, 'mode': 'max'}, monitor='val_loss', patience=10)
callbacks = call_backs(args_dict, '.')
print(f'Dict config: {len([c for c in callbacks if c.__class__.__name__ == \"EarlyStopping\"])} ES callbacks')
"
```

**Acceptance**:
- [ ] `early_stopping: None` doesn't add callback
- [ ] `early_stopping: true` adds callback with defaults
- [ ] `early_stopping: {...}` adds callback with dict values
- [ ] `early_stopping: false` doesn't add callback

---

### Task 7: Integration Validation and Smoke Test
**ID**: BUG-P1-001-T7
**Scope**: All fixes
**Estimate**: 25 minutes

**Validation Commands**:

```bash
# 1. Smoke test
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1

# 2. Config inspection
python -m scripts.config_inspect --config configs/demo/00_smoke/dummy_dg.yaml

# 3. Validate configs
python -m scripts.validate_configs

# 4. Quick model instantiation test
python -c "
from src.model_factory.ISFM.backbone.B_03_FITS import B_03_FITS
from src.model_factory.ISFM.backbone.B_04_Dlinear import B_04_Dlinear  
from src.model_factory.ISFM.backbone.B_02_basic_other import TimesBlock
from src.model_factory.ISFM.task_head.H_01_Linear_cla import H_01_Linear_cla
from argparse import Namespace

c = Namespace(num_patches=256, output_dim=128, patch_size_L=256)
m1 = B_03_FITS(c)
m2 = B_04_Dlinear(c)
m3 = TimesBlock()
print('All models instantiate')
"

# 5. Test with actual training config
python main.py --config configs/demo/01_classification/dummy.yaml --override trainer.num_epochs=1 trainer.early_stopping=true
```

**Acceptance**:
- [ ] Smoke test completes successfully
- [ ] Config inspection shows correct parameter resolution
- [ ] No ImportError, AttributeError, or KeyError
- [ ] Early stopping callback added when configured
- [ ] All models instantiate without errors

---

## Dependencies

```
T1, T2, T3, T4, T5, T6 (can run in parallel)
        ↓
    T7 (integration validation)
```

## Risk Matrix

| Task | Risk | Mitigation |
|------|------|------------|
| T1 | Low | Default values maintain behavior |
| T2 | Medium | Test weight registration explicitly |
| T3 | Low | Add guard clause only |
| T4 | None | Verification only |
| T5 | Low | Follow existing InfoNCELoss pattern |
| T6 | Low | Add dict support, keep bool path |
| T7 | Low | Smoke test catches regressions |

## Tracking

- [ ] T1: B_03_FITS.py config-driven parameters
- [ ] T2: B_04_Dlinear.py weight initialization
- [ ] T3: B_02_basic_other.py division by zero
- [ ] T4: H_01_Linear_cla.py verification
- [ ] T5: contrastive_losses.py temperature handling
- [ ] T6: Default_trainer.py early stopping config
- [ ] T7: Integration validation
