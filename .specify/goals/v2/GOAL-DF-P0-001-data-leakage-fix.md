# GOAL-DF-P0-001: Data Factory Critical Data Leakage Fix

## Goal ID

GOAL-DF-P0-001

## Objective

Fix critical data leakage bugs in `src/data_factory/dataset_task/Default_dataset.py` where normalization is performed before train/val split, causing validation set statistics to leak into training set normalization parameters.

## Why

The current data processing pipeline has a P0-level data leakage bug:

1. **Normalization before split** (lines 139-145): All windows are normalized using statistics from the entire dataset
2. **Split after normalization** (lines 194-211): The dataset is divided into train/val portions after normalization has already been applied

This causes validation set information to contaminate the training process:
- Validation set statistics influence the normalization parameters
- Model performance is artificially inflated
- All experimental results using this dataset are unreliable
- Real-world deployment performance will be significantly worse than reported

This is a critical bug that invalidates all benchmark results and must be fixed immediately.

## Current Facts To Verify

Before implementing, inspect:

```bash
# Verify the bug exists
sed -n '130,150p' src/data_factory/dataset_task/Default_dataset.py
sed -n '194,211p' src/data_factory/dataset_task/Default_dataset.py

# Check affected configs (any using Default_dataset)
python -m scripts.config_inspect --config configs/demo/00_smoke/dummy_dg.yaml

# Count affected experiments
grep -r "Default_dataset" configs/
```

Verify:
- Normalization happens in `_process_single_data` (lines 139-145)
- Split happens in `_split_data_for_mode` (lines 194-211)
- `prepare_data` calls `_process_single_data` before `_split_data_for_mode`
- The bug exists in the current codebase

## Scope

Allowed to modify:

- `src/data_factory/dataset_task/Default_dataset.py` - Core fix
- `test/data_factory/test_default_dataset_leakage.py` - New leakage detection tests
- `src/data_factory/CLAUDE.md` - Add leakage prevention guidance
- `configs/demo/00_smoke/dummy_dg.yaml` - Update if needed for validation

Allowed to add:

- Normalization parameter computation utilities
- Data leakage detection test suite
- Documentation of the fix in `src/data_factory/CLAUDE.md`

## Out Of Scope

Do not modify:

- `src/data_factory/reader/` - Data readers are not part of this fix
- `src/model_factory/` - Model code is unaffected
- `src/task_factory/` - Task code is unaffected
- `src/trainer_factory/` - Trainer code is unaffected
- Other dataset implementations - Focus only on `Default_dataset`
- Config registry or atlas - Not affected by this fix

## Required Behavior

### Bug Root Cause

The current flow in `Default_dataset.__init__`:

```text
__init__
  -> prepare_data
    -> _process_single_data (includes normalization at lines 139-145)
    -> _split_data_for_mode (split at lines 194-211)
```

**Problem**: Normalization sees ALL windows before split, so train/val normalization parameters are contaminated.

### Corrected Flow

The corrected flow must be:

```text
__init__
  -> prepare_data
    -> _process_single_data (windowing ONLY, no normalization)
    -> _split_data_for_mode (split into train/val)
    -> _normalize_split_data (normalize AFTER split, using split-specific stats)
```

### Required Changes

1. **Refactor `_process_single_data`** (Step 1 - 1 hour):
   - Remove normalization from `_process_single_data`
   - Keep only window sampling (sequential/random/evenly_spaced)
   - Rename internal variable from `normalized_windows` to `sampled_windows`
   - Remove noise injection if it should happen post-split (verify this)

2. **Modify `_split_data_for_mode`** (Step 2 - 1 hour):
   - Keep the split logic but ensure it runs BEFORE any normalization
   - Return split-specific statistics for later normalization
   - Add logging to confirm split happens before normalization

3. **Add normalization parameter computation** (Step 3 - 1 hour):
   - Add `_compute_normalization_params(data)` method
   - Compute statistics (mean/std or min/max) on split-specific data only
   - Store params as instance variables: `self.norm_mean`, `self.norm_std`
   - Add `_apply_normalization(data, params)` method

4. **Add leakage detection tests** (Step 4 - 1 hour):
   - Test that train and val use different normalization parameters
   - Test that normalization parameters are computed from split-specific data
   - Test that no data leakage occurs across splits
   - Add integration test with smoke config

### Normalization Strategy

For `train` mode:
- Compute normalization parameters from training split only
- Apply parameters to training data

For `valid` mode:
- **Option A (strict)**: Compute normalization parameters from validation split only (recommended)
- **Option B (realistic)**: Use training split normalization parameters for validation
- Document which option is chosen in code comments

For `test` mode:
- Must use training split normalization parameters (never compute from test data)

### Validation Requirements

The fix must pass these checks:

1. **Unit Tests**:
   - `test_normalization_params_independence`: Train and val params are different
   - `test_split_before_normalization`: Split happens before any normalization
   - `test_no_leakage`: No validation data in training normalization stats
   - `test_normalization_reproducibility`: Same seed produces same params

2. **Integration Tests**:
   - Smoke test runs without errors
   - Results are deterministic with same seed
   - Normalization parameters are logged/inspectable

3. **Manual Verification**:
   - Add logging to show split then normalize order
   - Print normalization parameters for verification

### Migration Path

For existing experiments:

1. **Stop using current dataset** immediately
2. **Fix the code** using this goal
3. **Re-run all affected experiments** with fixed dataset
4. **Document before/after performance difference** (expected drop)
5. **Update any reported results** that used the leaked version

## Deliverables

This goal must deliver:

1. Fixed `Default_dataset.py` with split-before-normalize flow
2. Leakage detection test suite
3. Updated `src/data_factory/CLAUDE.md` with leakage prevention guidance
4. Before/after performance documentation (if available)
5. Validation that smoke test passes

## Acceptance Criteria

- [ ] `_process_single_data` performs windowing only, no normalization
- [ ] `_split_data_for_mode` executes before any normalization
- [ ] Normalization parameters are computed from split-specific data
- [ ] Unit tests verify no data leakage across splits
- [ ] Integration test with smoke config passes
- [ ] Code includes clear comments explaining the fix
- [ ] `src/data_factory/CLAUDE.md` updated with leakage prevention guidance

## Validation Commands

Run these to verify the fix:

```bash
# Unit tests for leakage detection
python -m pytest test/data_factory/test_default_dataset_leakage.py -v

# Integration test with smoke config
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1

# Verify normalization order in logs
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1 2>&1 | grep -E "(split|normalize)"

# Config inspection
python -m scripts.config_inspect --config configs/demo/00_smoke/dummy_dg.yaml

# Check that normalization params are logged
python -c "
from src.data_factory.dataset_task.Default_dataset import Default_dataset
import numpy as np

# Create mock data
data = {0: np.random.randn(1000, 2)}
metadata = {0: {'Label': 0}}

class Args:
    window_size = 128
    stride = 64
    train_ratio = 0.8
    num_window = 10
    normalization = 'standardization'
    window_sampling_strategy = 'sequential'

args_data = Args()

# Test train mode
train_ds = Default_dataset(data, metadata, args_data, None, mode='train')
print(f'Train norm mean: {train_ds.norm_mean}')
print(f'Train norm std: {train_ds.norm_std}')

# Test valid mode (should use different params)
val_ds = Default_dataset(data, metadata, args_data, None, mode='valid')
print(f'Val norm mean: {val_ds.norm_mean}')
print(f'Val norm std: {val_ds.norm_std}')
"
```

## Implementation Steps (Estimated 4-5 hours)

### Step 1: Refactor _process_single_data (1 hour)
- Remove normalization logic (lines 139-145)
- Keep only window sampling
- Update variable names for clarity
- Add comments explaining window-only behavior

### Step 2: Modify _split_data_for_mode (1 hour)
- Ensure split happens first
- Add parameter computation stub
- Add logging for verification
- Update docstring

### Step 3: Implement normalization after split (1 hour)
- Add `_compute_normalization_params` method
- Add `_apply_normalization` method
- Wire into `prepare_data` after split
- Store params for inspection/logging

### Step 4: Add leakage detection tests (1-2 hours)
- Create test file structure
- Implement unit tests
- Implement integration test
- Verify all tests pass

### Step 5: Documentation and validation (0.5 hour)
- Update CLAUDE.md
- Run validation commands
- Document results

## Related Bugs

This fix also addresses:
- Bug #2: Data split pollution (by ensuring proper split boundaries)
- Bug #3: Edge cases (by adding validation)
- Bug #4: Normalization validation (by adding parameter checks)

## Future Improvements

After this P0 fix, consider:
- P1: Add dataset-level normalization (across all training samples)
- P1: Add configurable normalization strategy (train-only vs split-specific)
- P2: Add normalization parameter persistence
- P2: Add more sophisticated leakage detection

## Notes

- **This is a P0 critical bug** - all current results are suspect
- Expected behavior: model performance may decrease after fix (this is correct)
- Do not "optimize" or add features - focus only on the leakage fix
- Keep changes minimal and focused on the specific bug
- Add comments explaining WHY the order matters

## Review Checklist

- [ ] Does the fix ensure split happens before normalization?
- [ ] Are normalization parameters computed from split-specific data?
- [ ] Do unit tests verify no leakage?
- [ ] Does the integration test pass?
- [ ] Is the fix documented in CLAUDE.md?
- [ ] Are validation commands runnable?
- [ ] Is the code minimally invasive (no extra features)?
