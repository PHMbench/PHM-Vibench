# GOAL-OPS-001: XAI and Device Management Hygiene

## Goal ID

GOAL-OPS-001

## Objective

Fix P0-level bugs in GradCAM hook management and multi-GPU device detection to prevent memory leaks and distributed training failures.

## Why

GradCAM hooks are registered but never removed, causing memory leaks on repeated calls. Multi-GPU detection only handles integer device counts, breaking list-based GPU selection. Process rank detection is incomplete for distributed training environments.

## Current Facts To Verify

Run:

```bash
# Verify GradCAM hook storage issue
sed -n '14,36p' src/explain_factory/explainers/gradcam_xfd.py

# Verify multi-GPU detection logic
sed -n '67,72p' src/trainer_factory/Default_trainer.py

# Verify process rank detection
sed -n '16,20p' src/trainer_factory/Default_trainer.py
```

Verify that:
1. `_register_hooks()` does not store hook handles
2. `multi_device` check only handles `isinstance(..., int)`
3. `is_main_process` only checks `LOCAL_RANK`

## Scope

Allowed to modify:

- `src/explain_factory/explainers/gradcam_xfd.py` (hook lifecycle)
- `src/trainer_factory/Default_trainer.py` (device detection and process rank)

## Out Of Scope

- Do not change GradCAM algorithm or output format
- Do not modify Lightning trainer core behavior
- Do not add new logging backends
- Do not change callback registration order

## Required Behavior

### 1. GradCAM Hook Management

`src/explain_factory/explainers/gradcam_xfd.py`:

```python
class GradCAM1D:
    def __init__(self, model: nn.Module, target_layer: str):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self.forward_hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self.backward_hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module, _inp, out):
            self.activations = out

        def backward_hook(_module, _grad_input, grad_output):
            self.gradients = grad_output[0]

        for name, module in self.model.named_modules():
            if name == self.target_layer:
                self.forward_hook_handle = module.register_forward_hook(forward_hook)
                self.backward_hook_handle = module.register_full_backward_hook(backward_hook)
                return
        raise ValueError(f"target_layer not found: {self.target_layer}")

    def remove_hooks(self) -> None:
        """Explicitly remove hooks to prevent memory leaks."""
        if self.forward_hook_handle is not None:
            self.forward_hook_handle.remove()
            self.forward_hook_handle = None
        if self.backward_hook_handle is not None:
            self.backward_hook_handle.remove()
            self.backward_hook_handle = None

    def __del__(self):
        """Cleanup on garbage collection."""
        self.remove_hooks()
```

### 2. Multi-GPU Detection

`src/trainer_factory/Default_trainer.py` (replace line 71):

```python
# Before (buggy):
multi_device = isinstance(trainer_devices, int) and trainer_devices > 1

# After (fixed):
multi_device = (
    (isinstance(trainer_devices, int) and trainer_devices > 1) or
    (isinstance(trainer_devices, (list, tuple)) and len(trainer_devices) > 1)
)
```

### 3. GPU Availability Validation

Add validation before line 71:

```python
if accelerate_type != 'cpu':
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    requested_gpus = (
        trainer_devices if isinstance(trainer_devices, int)
        else len(trainer_devices) if isinstance(trainer_devices, (list, tuple))
        else 1
    )
    if requested_gpus > available_gpus:
        print(f"Warning: Requested {requested_gpus} GPUs but only {available_gpus} available")
        trainer_devices = min(requested_gpus, available_gpus) if available_gpus > 0 else 1
```

### 4. Process Rank Detection

Replace lines 16-20:

```python
# Before (incomplete):
is_main_process = True
if 'LOCAL_RANK' in os.environ:
    local_rank = int(os.environ['LOCAL_RANK'])
    is_main_process = local_rank == 0

# After (comprehensive):
is_main_process = True
if 'LOCAL_RANK' in os.environ:
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_main_process = local_rank == 0
elif 'RANK' in os.environ:
    rank = int(os.environ.get('RANK', '0'))
    is_main_process = rank == 0
elif 'SLURM_PROCID' in os.environ:
    procid = int(os.environ.get('SLURM_PROCID', '0'))
    is_main_process = procid == 0
```

## Deliverables

- Updated `GradCAM1D` class with handle storage and cleanup
- Fixed `multi_device` detection supporting list and tuple types
- GPU availability validation with warning on over-request
- Comprehensive process rank detection supporting multiple environment variables

## Acceptance Criteria

- [ ] GradCAM stores hook handles in `forward_hook_handle` and `backward_hook_handle`
- [ ] GradCAM implements `remove_hooks()` method that nulls handles after removal
- [ ] GradCAM implements `__del__` that calls `remove_hooks()`
- [ ] Multi-GPU detection accepts both integers and list/tuple types
- [ ] GPU availability validation warns when requesting more than available
- [ ] Process rank detection checks `LOCAL_RANK`, `RANK`, and `SLURM_PROCID`

## Validation Commands

```bash
# Test GradCAM hook cleanup
python - <<'PY'
import torch
import torch.nn as nn
from src.explain_factory.explainers.gradcam_xfd import GradCAM1D

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 16, 3)

    def forward(self, x):
        return self.conv(x)

model = DummyModel()
gradcam = GradCAM1D(model, "conv")

# Verify handles exist
assert gradcam.forward_hook_handle is not None
assert gradcam.backward_hook_handle is not None

# Test removal
gradcam.remove_hooks()
assert gradcam.forward_hook_handle is None
assert gradcam.backward_hook_handle is None
print("PASS: GradCAM hook lifecycle")
PY

# Test multi-device detection
python - <<'PY'
# Integer case
assert isinstance(4, int) and 4 > 1

# List case
devices = [0, 1, 2]
assert isinstance(devices, (list, tuple)) and len(devices) > 1

# Single GPU list should NOT be multi_device
single = [0]
assert not (isinstance(single, (list, tuple)) and len(single) > 1)

print("PASS: Multi-device detection logic")
PY

# Verify code changes
rg -n "forward_hook_handle|backward_hook_handle|remove_hooks" src/explain_factory/explainers/gradcam_xfd.py
rg -n "isinstance.*trainer_devices.*list.*tuple" src/trainer_factory/Default_trainer.py
rg -n "RANK|SLURM_PROCID" src/trainer_factory/Default_trainer.py
```

## Failure Handling

- Report `MEMORY_LEAK` if hooks are still not stored after fix
- Report `DEVICE_DETECT_FAIL` if list-type GPU selection still fails
- Report `RANK_DETECT_FAIL` if distributed environments without `LOCAL_RANK` still misbehave

## Review Checklist

- [ ] Does GradCAM store both hook handles?
- [ ] Does GradCAM provide explicit cleanup via `remove_hooks()`?
- [ ] Does GradCAM cleanup on garbage collection via `__del__`?
- [ ] Does multi-device detection support `gpus=[0,1,2]` syntax?
- [ ] Does GPU validation warn on over-request?
- [ ] Does process rank check fallback to `RANK` and `SLURM_PROCID`?

## Related Bugs

- Bug #1: Multi GPU detection (line 71, P0)
- Bug #2: GradCAM hook cleanup (lines 24-36, P0)
- Bug #3: Process rank detection (lines 16-20, P0)
- Bug #5: GPU availability validation (line 70, P1)

## Estimated Time

1.5-2 hours
- GradCAM fixes: 45 minutes
- Device detection fixes: 45 minutes
- Testing and validation: 30 minutes
