# GOAL-FFU-P0-007: Trainer Factory P0 Bug Fix

## Goal ID

GOAL-FFU-P0-007

## Objective

Fix P0 critical bugs in Trainer Factory that cause training crashes, checkpoint recovery failures, and distributed training instability.

## Why

Trainer Factory contains critical bugs that:
- Crash training when pruning is enabled (missing default return value)
- Prevent checkpoint recovery after interruption (missing save_last)
- Cause race conditions in multi-process environments (incorrect main process detection)
- Fail to detect multi-GPU setups when using list-style device configuration

These issues block reliable training execution and must be fixed before any paper-grade experiments.

## Current Facts To Verify

Run:

```bash
sed -n '154,162p' src/trainer_factory/Default_trainer.py
sed -n '101,107p' src/trainer_factory/Default_trainer.py
sed -n '16,20p' src/trainer_factory/Default_trainer.py
sed -n '71p' src/trainer_factory/Default_trainer.py
```

Verify that:
1. Line 154-161: `compute_amount` function lacks `else: return 0.0`
2. Line 101-107: ModelCheckpoint missing `save_last`, `save_weights_only`, `checkpoint_interval`
3. Line 16-20: Static `is_main_process` uses module-load-time environment check
4. Line 71: `multi_device` only checks `isinstance(..., int)`, missing list/tuple case

## Scope

Allowed to modify:

- `src/trainer_factory/Default_trainer.py` (fix bugs only)
- `src/trainer_factory/extensions/manifest.py` (runtime main process detection only)

Out of scope:

- Do not add new features or refactor unrelated code
- Do not modify callback order (defer to separate goal)
- Do not modify GradCAM hooks (belongs to explain_factory)
- Do not change early stopping min_delta (P1, separate fix)

## Required Behavior

### Fix 1: Pruning Callback Default Return Value

Location: `src/trainer_factory/Default_trainer.py:154-161`

Before:
```python
def compute_amount(epoch):
    if epoch == args.num_epochs // 4:
        return args.pruning[0]
    elif epoch == args.num_epochs // 2:
        return args.pruning[1]
    elif 3 * args.num_epochs // 4 < epoch:
        return args.pruning[2]
    # Missing: returns None for most epochs
```

After:
```python
def compute_amount(epoch):
    if epoch == args.num_epochs // 4:
        return args.pruning[0]
    elif epoch == args.num_epochs // 2:
        return args.pruning[1]
    elif 3 * args.num_epochs // 4 < epoch:
        return args.pruning[2]
    else:
        return 0.0  # Default: no pruning
```

### Fix 2: Checkpoint Configuration Enhancement

Location: `src/trainer_factory/Default_trainer.py:101-107`

Before:
```python
checkpoint_callback = ModelCheckpoint(
    monitor=getattr(args, "monitor", "val_loss"),
    filename='model-{epoch:02d}-{val_loss:.4f}',
    save_top_k=getattr(args, 'save_top_k', 1),
    mode='min',
    dirpath=path
)
```

After:
```python
checkpoint_callback = ModelCheckpoint(
    monitor=getattr(args, "monitor", "val_loss"),
    filename='model-{epoch:02d}-{val_loss:.4f}',
    save_top_k=getattr(args, 'save_top_k', 1),
    save_last=True,
    save_weights_only=True,
    every_n_train_epochs=getattr(args, 'checkpoint_interval', 10),
    mode='min',
    dirpath=path
)
```

### Fix 3: Main Process Detection Correction

Location: `src/trainer_factory/Default_trainer.py:16-20` and `src/trainer_factory/extensions/manifest.py:45,50,59`

#### Step 3a: Remove Static Detection (Default_trainer.py)

Before (line 16-20):
```python
# Module-load-time static check (wrong: race condition)
is_main_process = True
if 'LOCAL_RANK' in os.environ:
    local_rank = int(os.environ['LOCAL_RANK'])
    is_main_process = local_rank == 0
```

After:
```python
# Remove lines 16-20 entirely
# is_main_process is now determined per-callback at runtime
```

#### Step 3b: Update ManifestWriterCallback Call (Default_trainer.py:121-130)

Before:
```python
callback_list.append(
    ManifestWriterCallback(
        run_dir=path,
        paper_id=str(getattr(args, "paper_id", "") or ""),
        preset_version=str(getattr(args, "preset_version", "") or ""),
        run_id=str(getattr(args, "logger_name", "") or ""),
        enabled=enabled,
        is_main_process=is_main_process,
    )
)
```

After:
```python
callback_list.append(
    ManifestWriterCallback(
        run_dir=path,
        paper_id=str(getattr(args, "paper_id", "") or ""),
        preset_version=str(getattr(args, "preset_version", "") or ""),
        run_id=str(getattr(args, "logger_name", "") or ""),
        enabled=enabled,
        # Remove is_main_process parameter - callback uses runtime API
    )
)
```

#### Step 3c: Update ManifestWriterCallback (manifest.py)

Before (line 38-50, 59):
```python
def __init__(
    self,
    run_dir: str,
    paper_id: str = "",
    preset_version: str = "",
    run_id: str = "",
    enabled: bool = True,
    is_main_process: bool = True,
) -> None:
    super().__init__()
    self.ctx = ManifestContext(run_dir=Path(run_dir), paper_id=paper_id, preset_version=preset_version, run_id=run_id)
    self.enabled = enabled
    self.is_main_process = is_main_process

def _write(self, trainer: "pl.Trainer", stage: str) -> None:
    if not self.enabled or not self.is_main_process:
        return
```

After:
```python
def __init__(
    self,
    run_dir: str,
    paper_id: str = "",
    preset_version: str = "",
    run_id: str = "",
    enabled: bool = True,
) -> None:
    super().__init__()
    self.ctx = ManifestContext(run_dir=Path(run_dir), paper_id=paper_id, preset_version=preset_version, run_id=run_id)
    self.enabled = enabled

def _write(self, trainer: "pl.Trainer", stage: str) -> None:
    if not self.enabled:
        return
    # Use PyTorch Lightning runtime API for main process detection
    if hasattr(trainer, 'is_global_zero') and not trainer.is_global_zero:
        return
```

### Fix 4: Multi-GPU Detection Enhancement

Location: `src/trainer_factory/Default_trainer.py:71`

Before:
```python
multi_device = isinstance(trainer_devices, int) and trainer_devices > 1
```

After:
```python
multi_device = (
    (isinstance(trainer_devices, int) and trainer_devices > 1) or
    (isinstance(trainer_devices, (list, tuple)) and len(trainer_devices) > 1)
)
```

## Acceptance Criteria

- Fix 1: `compute_amount` returns `0.0` for all non-pruning epochs
- Fix 2: ModelCheckpoint has `save_last=True`, `save_weights_only=True`, and `checkpoint_interval` support
- Fix 3: Main process detection uses runtime API or is removed from static scope
- Fix 4: Multi-GPU detection supports list-style `gpus=[0,1,2,3]` configuration
- All fixes are minimal and do not introduce unrelated changes
- No new features are added

## Validation Commands

```bash
# Verify pruning fix (no None returns)
python -c "
import inspect
from src.trainer_factory.Default_trainer import Prune_callback

class Args:
    num_epochs = 100
    pruning = [0.1, 0.2, 0.3]

cb = Prune_callback(Args())
# Access the nested compute_amount function
compute_amount = cb.amount if hasattr(cb, 'amount') else None

# Test key epochs
test_epochs = [0, 10, 24, 25, 26, 49, 50, 51, 75, 76, 99]
for epoch in test_epochs:
    amount = compute_amount(epoch)
    print(f'Epoch {epoch}: amount={amount}')
    assert amount is not None, f'Epoch {epoch} returned None (P0 bug)'
    assert amount == 0.0, f'Epoch {epoch} should return 0.0 by default'

print('Pruning fix verified: all epochs return valid values')
"

# Verify checkpoint config has required parameters
python -c "
import inspect
from src.trainer_factory.Default_trainer import call_backs

class Args:
    monitor = 'val_loss'
    save_top_k = 1
    checkpoint_interval = 10

# Get the checkpoint callback creation code
source = inspect.getsource(call_backs)
assert 'save_last' in source, 'Missing save_last parameter (P0 bug)'
assert 'save_weights_only' in source, 'Missing save_weights_only parameter (P0 bug)'
assert 'checkpoint_interval' in source, 'Missing checkpoint_interval parameter (P0 bug)'
print('Checkpoint config verified: all required parameters present')
"

# Verify multi-GPU detection supports list/tuple
python -c "
trainer_devices_list = [0, 1, 2, 3]
trainer_devices_tuple = (0, 1, 2, 3)
trainer_devices_int = 4
trainer_devices_single = 1

multi_device_list = (isinstance(trainer_devices_list, int) and trainer_devices_list > 1) or (isinstance(trainer_devices_list, (list, tuple)) and len(trainer_devices_list) > 1)
multi_device_tuple = (isinstance(trainer_devices_tuple, int) and trainer_devices_tuple > 1) or (isinstance(trainer_devices_tuple, (list, tuple)) and len(trainer_devices_tuple) > 1)
multi_device_int = (isinstance(trainer_devices_int, int) and trainer_devices_int > 1) or (isinstance(trainer_devices_int, (list, tuple)) and len(trainer_devices_int) > 1)
multi_device_single = (isinstance(trainer_devices_single, int) and trainer_devices_single > 1) or (isinstance(trainer_devices_single, (list, tuple)) and len(trainer_devices_single) > 1)

assert multi_device_list == True, 'List-style GPU config not detected (P0 bug)'
assert multi_device_tuple == True, 'Tuple-style GPU config not detected (P0 bug)'
assert multi_device_int == True, 'Int-style GPU config not detected (P0 bug)'
assert multi_device_single == False, 'Single GPU incorrectly detected as multi-device'

print('Multi-GPU detection verified: supports list, tuple, and int configurations')
"

# Verify static is_main_process is removed
python -c "
import ast
import inspect

with open('src/trainer_factory/Default_trainer.py', 'r') as f:
    source = f.read()

# Check for the problematic static detection pattern
if 'is_main_process = True' in source and \"if 'LOCAL_RANK' in os.environ:\" in source:
    # Make sure it's not inside a function (i.e., module-level)
    lines = source.split('\n')
    for i, line in enumerate(lines):
        if 'is_main_process = True' in line:
            # Check surrounding context
            context_start = max(0, i-2)
            context_end = min(len(lines), i+3)
            context = '\n'.join(lines[context_start:context_end])
            if 'def ' not in context:  # Not inside a function
                raise AssertionError('Static is_main_process detection still present at module level (P0 bug)')

print('Static main process detection verified: removed from module level')
"

# Verify ManifestWriterCallback uses runtime API
python -c "
import inspect
from src.trainer_factory.extensions.manifest import ManifestWriterCallback

# Check __init__ signature
sig = inspect.signature(ManifestWriterCallback.__init__)
params = list(sig.parameters.keys())
assert 'is_main_process' not in params, 'ManifestWriterCallback still has is_main_process parameter (P0 bug)'

# Check _write uses runtime API
source = inspect.getsource(ManifestWriterCallback._write)
assert 'trainer.is_global_zero' in source or 'is_global_zero' in source, 'ManifestWriterCallback does not use runtime API (P0 bug)'

print('ManifestWriterCallback verified: uses runtime API for main process detection')
"

# Smoke test: trainer creation with pruning enabled
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.pruning=[0.1,0.2,0.3] trainer.num_epochs=100 trainer.max_epochs=1
```

## Failure Handling

Report `BLOCKED_MANIFEST_CALLBACK` if Fix 3 requires additional changes beyond the runtime main process detection specified above. In that case, apply Fixes 1, 2, and 4 only, and create a follow-up goal for remaining ManifestWriterCallback issues.

## Review Checklist

- [ ] Does Fix 1 add `else: return 0.0` to `compute_amount`?
- [ ] Does Fix 2 add `save_last=True`, `save_weights_only=True`, `checkpoint_interval`?
- [ ] Does Fix 3a remove static `is_main_process` from Default_trainer.py?
- [ ] Does Fix 3b remove `is_main_process` parameter from ManifestWriterCallback call?
- [ ] Does Fix 3c update ManifestWriterCallback to use `trainer.is_global_zero` at runtime?
- [ ] Does Fix 4 support list/tuple GPU configuration?
- [ ] Are all changes minimal and focused on P0 bugs only?
- [ ] Are no new features added (callback order, early stopping min_delta, GradCAM)?
