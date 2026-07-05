# GOAL-TF-P0-007: Cross-Domain Evaluation Bug Fix

## Objective

Fix critical bugs in the cross-domain evaluation system that prevent correct `all_to_all` mode operation and introduce numerical inconsistencies in metric computation.

## Context

Bug report: `.env/素材/5-4/review/6-24/task_factory/cross_domain_bugs.md`

The current `all_to_all` pairing mode incorrectly duplicates `one_to_all` logic instead of implementing the intended leave-one-out strategy. Additional issues include off-by-one errors in class counting and missing edge case handling.

## Scope

Allowed to modify:

- `src/task_factory/Components/metric_loss_cross_domainv2.py` (lines 100-210)
- `src/task_factory/Components/metrics.py` (lines 45-65)

Out of scope:

- API surface changes to `MatchCfg` dataclass
- Cross-domain evaluation semantic contract
- Additional pairing modes beyond fixing `all_to_all`

## Required Behavior

### 1. all_to_all Leave-One-Out Strategy

**Current Bug** (lines 200-206):
```python
elif cfg.pairing == "all_to_all":
    for d_src in range(cfg.num_domains):
        sup_idx = _collect(d_src, True)
        for d_tgt in range(cfg.num_domains):
            if d_tgt == d_src:
                continue
            episodes.append((sup_idx, _collect(d_tgt, False)))
```

This is identical to `one_to_all`, producing `num_domains * (num_domains - 1)` episodes with single-domain support sets.

**Required Fix**:
```python
elif cfg.pairing == "all_to_all":
    for d_query in range(cfg.num_domains):
        support_indices = []
        for d_support in range(cfg.num_domains):
            if d_support != d_query:
                support_indices.append(_collect(d_support, True))

        if not support_indices:
            continue  # skip if no support domains (should not happen with num_domains >= 2)

        combined_support = torch.cat(support_indices)
        query_idx = _collect(d_query, False)
        episodes.append((combined_support, query_idx))
```

This produces exactly `num_domains` episodes, each with leave-one-out support.

### 2. num_classes Off-by-One Fix

**Current Bug** (metrics.py:59):
```python
num_classes=int(n_class) + 1,  # Bug: unclear if +1 is needed
```

**Required Behavior**:
- Clarify `n_class` semantic in code comment
- If `n_class` is max label index (e.g., 2 means 3 classes 0,1,2), keep `+1`
- If `n_class` is actual class count, remove `+1`
- Add inline comment documenting the decision

### 3. Edge Case: Empty Support Set

**Current Missing Guard** (line 111):
```python
k = len(unique_classes)
n = sup_emb.size(0) // k  # ZeroDivisionError if k == 0
```

**Required Fix**:
```python
k = len(unique_classes)
if k == 0:
    raise ValueError("Support set has no unique classes")
if k == 1:
    # Single-class support: return default accuracy (no meaningful discrimination)
    return torch.tensor(0., device=embeddings.device), 1.0
n = sup_emb.size(0) // k
```

### 4. Device Consistency

**Current Risk** (line 127):
```python
qry_label_idx = torch.tensor(mapped_idx, device=qry_lbl.device)
# ... pred may be on different device
acc_ep = (pred.argmax(1) == qry_label_idx).float().mean().item()
```

**Required Fix**:
```python
target_device = embeddings.device  # Anchor to input embeddings
qry_label_idx = torch.tensor(mapped_idx, device=target_device)
# Ensure pred is also on target_device (already should be from attention ops)
```

### 5. Binary Classification Condition

**Current Inconsistency** (metrics.py:49):
```python
task_type = "multiclass" if n_class >= 2 else "binary"
```

**Required Fix**:
```python
task_type = "multiclass" if n_class > 2 else "binary"
```

Clarify: `> 2` because binary = 2 classes (labels 0 and 1), and `n_class` should represent actual class count after off-by-one resolution.

## Acceptance Criteria

- `all_to_all` produces exactly `num_domains` episodes (not `num_domains * (num_domains - 1)`)
- Each `all_to_all` episode has support from all domains except the query domain
- No `ZeroDivisionError` for edge cases (empty support, single class)
- All tensors in `MatchingLoss.forward()` remain on consistent device
- `get_metrics()` uses correct `num_classes` for binary/multiclass tasks
- Inline comments document the semantic decisions made

## Validation Commands

### Unit Test Verification
```bash
python -m pytest test/task_factory/test_cross_domain_metrics.py -q
```

### Smoke Test with Dummy Config
```bash
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1
```

### Direct Module Test
```bash
python -m src.task_factory.Components.metric_loss_cross_domainv2
```

### Manual Verification Commands
```python
# In Python REPL:
from src.task_factory.Components.metric_loss_cross_domainv2 import MatchCfg, _enumerate_episodes
import torch

cfg = MatchCfg(
    num_support=2, num_query=2, num_labels=3,
    num_domains=3, cross_domain=True, pairing="all_to_all"
)
episodes = _enumerate_episodes(total=36, cfg=cfg, device=torch.device("cpu"))
print(f"all_to_all episodes: {len(episodes)}")  # Should be 3, not 6
```

## Implementation Notes

1. **Backward Compatibility**: The fix changes episode count for `all_to_all`. Users relying on the old (buggy) behavior will see different results. This is acceptable because the old behavior was incorrect.

2. **Test Coverage**: Add unit tests for:
   - `all_to_all` episode count correctness
   - Empty support set edge case
   - Single-class support set edge case
   - Device consistency with multi-GPU scenarios

3. **Documentation**: Update `src/task_factory/Components/README.md` if it describes `all_to_all` behavior.

## Dependencies

None. This is a self-contained bug fix.

## Estimated Effort

1.5-2 hours total:
- Core logic fixes: 45 minutes
- Unit tests: 30 minutes
- Smoke test validation: 15 minutes
- Documentation/comments: 15 minutes
- Code review buffer: 15 minutes
