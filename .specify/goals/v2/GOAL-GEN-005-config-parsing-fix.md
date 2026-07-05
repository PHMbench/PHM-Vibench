# GOAL-GEN-005: Config System Parsing Fixes

## Objective

Fix critical type conversion and parsing bugs in the configuration system to ensure consistent, reliable configuration loading across all input sources.

## Why

The current `_auto_convert_type` function in `src/utils/config_utils.py` has incorrect type detection ordering that causes:
- Boolean values like "yes"/"no" to be misinterpreted
- Scientific notation numbers to fail parsing
- Inconsistent behavior between config loading paths

Additionally, missing escape handling for nested keys and lack of circular dependency detection in base_configs loading can cause runtime failures.

## Current Facts To Verify

Run:

```bash
# Test Bug #1: Scientific notation in parse_set_args path
python - <<'PY'
from src.configs.config_utils import _auto_convert_type

# Current implementation fails scientific notation without decimal point:
print("1e-3:", _auto_convert_type("1e-3"))  # Returns str "1e-3", should be float 0.001
print("1E-3:", _auto_convert_type("1E-3"))  # Returns str "1E-3", should be float 0.001
print("1.5e2:", _auto_convert_type("1.5e2"))  # Returns float 150.0 (works)

# Verify the issue: the function checks for '.' to decide int vs float
# but '1e-3' has no '.' so tries int('1e-3') which fails, then returns string
PY

# Test Bug #2: Escaped dot handling
python - <<'PY'
from src.configs.config_utils import load_config

# Current: split('.') doesn't handle escaped dots
# Should handle escaped dots in keys
config = load_config({'model\\.name': 'test'})
print("Has 'model.name' key:", hasattr(config, 'model.name'))
# Expected: True, Actual: False (creates nested model.name instead)
PY

# Test Bug #3: Circular dependency detection
python - <<'PY'
import tempfile
import os
from pathlib import Path
from src.configs.config_utils import load_config

# Create circular base_configs
tmpdir = tempfile.mkdtemp()
a_yaml = Path(tmpdir) / "a.yaml"
b_yaml = Path(tmpdir) / "b.yaml"

a_yaml.write_text("base_configs:\n  b: b.yaml\ndata:\n  batch_size: 32\n")
b_yaml.write_text("base_configs:\n  a: a.yaml\ndata:\n  batch_size: 64\n")

try:
    load_config(a_yaml)
    print("ERROR: Should have detected circular dependency")
except ValueError as e:
    print(f"OK: Caught {e}")
finally:
    os.unlink(a_yaml); os.unlink(b_yaml); os.rmdir(tmpdir)
PY
```

Verify:
- Scientific notation like "1e-3" parses as float (currently broken)
- Escaped dots create literal keys (currently broken)
- Circular base_configs raise ValueError (currently works via validation)
- Boolean "yes"/"no" already work correctly

## Scope

Allowed to modify:

- `src/utils/config_utils.py` - `_auto_convert_type` function (lines 685-744)
- `src/configs/config_utils.py` - base config loading (lines 157-177)
- `src/configs/config_utils.py` - `_recursive_update` method (lines 101-114)
- `src/configs/config_utils.py` - `_to_config_wrapper` nested key handling (lines 302)

Allowed to add tests:

- `test/unit/test_config_parsing.py` - new test file for parsing edge cases

## Out Of Scope

Do not modify:

- Public API of `load_config()`
- ConfigWrapper class interface
- Validation logic (`_validate_config_wrapper`)
- Preset templates structure

Do not change:

- The 4×4 config loading contract
- YAML encoding handling (UTF-8/GB18030)

## Required Behavior

### Bug #1: Scientific Notation Parsing (P1)

`_auto_convert_type` MUST properly parse scientific notation:

Current bug: The function checks `if '.' not in value` to decide int vs float.
But `1e-3` has no dot, so it tries `int('1e-3')` which fails, then returns the string.

Fix: Try float parsing for strings containing 'e' or 'E':

```python
# Numeric detection - check for scientific notation first
if 'e' in value.lower():
    try:
        return float(value)
    except ValueError:
        pass

# Then try int (no dot and no 'e')
if '.' not in value and 'e' not in value.lower():
    try:
        return int(value)
    except ValueError:
        pass

# Then try float for remaining cases
try:
    return float(value)
except ValueError:
    pass
```

Acceptance:
- "1e-3" → 0.001 (float)
- "1E-3" → 0.001 (float)
- "1.5e2" → 150.0 (float)
- "42" → 42 (int)
- "3.14" → 3.14 (float)

### Bug #2: List Scientific Notation (P1)

List items MUST also handle scientific notation:

```python
# Inside list processing, after boolean check
try:
    # Check for scientific notation first
    if 'e' in item.lower():
        items.append(float(item))
    elif '.' not in item:
        items.append(int(item))
    else:
        items.append(float(item))
except ValueError:
    # String fallback
    ...
```

Acceptance:
- "1e-3,2e-2" → [0.001, 0.02]
- Mixed types work correctly

### Bug #3: Escaped Dot Handling (P1)

Nested key processing MUST support backslash-escaped dots:

```python
def _split_key_with_escape(key: str) -> List[str]:
    """Split key on unescaped dots only."""
    parts = []
    current = []
    i = 0
    while i < len(key):
        if key[i] == '\\' and i + 1 < len(key) and key[i + 1] == '.':
            current.append('.')
            i += 2
        elif key[i] == '.':
            parts.append(''.join(current))
            current = []
            i += 1
        else:
            current.append(key[i])
            i += 1
    parts.append(''.join(current))
    return parts
```

Acceptance:
- "model\.name=value" → sets key "model.name" literally
- "model.config.name=value" → nested setting
- Backslash escapes only the dot, not other characters

### Bug #4: Circular Dependency Detection (P2)

Base config loading MUST track loaded files:

```python
def _load_yaml_file(yaml_path: Path, loaded_files: Optional[Set[str]] = None) -> Dict:
    if loaded_files is None:
        loaded_files = set()

    resolved = str(yaml_path.resolve())
    if resolved in loaded_files:
        raise ValueError(f"Circular config dependency: {resolved}")

    loaded_files.add(resolved)
    # ... rest of loading logic
```

Acceptance:
- Circular references raise ValueError with clear message
- Non-circular multi-level inheritance works
- Error message includes the circular path

### Bug #5: Recursive Depth Limit (P2)

`_recursive_update` MUST have depth protection:

```python
def _recursive_update(self, target, source, depth: int = 0, max_depth: int = 100):
    if depth > max_depth:
        raise ValueError(f"Config nesting depth exceeds {max_depth}")

    for key, value in source.__dict__.items():
        # ... existing logic with depth+1 in recursive call
```

Acceptance:
- Depth > 100 raises ValueError
- Normal nested configs work unchanged
- Error includes actual depth if possible

## Acceptance Criteria

### P1 Criteria (Must Pass)

1. Scientific notation parses correctly:
   ```python
   assert _auto_convert_type("1e-3") == 0.001
   assert _auto_convert_type("1E-3") == 0.001
   assert _auto_convert_type("1.5e2") == 150.0
   assert isinstance(_auto_convert_type("1e-3"), float)
   ```

2. Escaped dots create literal keys:
   ```python
   config = load_config({'model\\.name': 'test'})
   assert hasattr(config, 'model.name')
   assert getattr(config, 'model.name') == 'test'
   ```

3. Lists handle scientific notation:
   ```python
   assert _auto_convert_type("1e-3,2e-2") == [0.001, 0.02]
   ```

4. Boolean conversion still works:
   ```python
   assert _auto_convert_type("yes") is True
   assert _auto_convert_type("no") is False
   assert _auto_convert_type("true,false") == [True, False]
   ```

### P2 Criteria (Must Pass)

5. Circular base_configs raise ValueError:
   ```python
   # With circular a.yaml -> b.yaml -> a.yaml
   try:
       load_config(a_yaml)
       assert False, "Should have raised ValueError"
   except ValueError as e:
       assert "circular" in str(e).lower()
   ```

6. Deep nesting raises ValueError at depth 100:
   ```python
   # Create config with >100 levels
   deep = {'level': {}}
   current = deep['level']
   for i in range(101):
       current['level'] = {}
       current = current['level']
   # Should raise when processing
   ```

### Cross-Cutting Criteria

7. All existing tests continue to pass:
   ```bash
   python -m pytest test/unit/test_config*.py -q
   python -m src.configs.config_utils  # Built-in test
   ```

8. No regression in 4×4 config loading combinations:
   ```bash
   # The existing 16-combination test must still pass
   python -c "from src.configs.config_utils import test_all_config_combinations; test_all_config_combinations()"
   ```

## Validation Commands

```bash
# Run new parsing tests
python -m pytest test/unit/test_config_parsing.py -v

# Run existing config tests
python -m pytest test/unit/test_config*.py -q

# Run built-in config system validation
python -m src.configs.config_utils

# Test scientific notation edge cases
python - <<'PY'
from src.configs.config_utils import _auto_convert_type
test_cases = [
    ("1e-3", 0.001), ("1E-3", 0.001), ("1.5e2", 150.0),
    ("yes", True), ("no", False), ("true", True),
    ("true,false", [True, False]), ("1e-3,2e-2", [0.001, 0.02]),
]
all_pass = True
for inp, expected in test_cases:
    result = _auto_convert_type(inp)
    if result != expected:
        print(f"FAIL: {inp} -> {result} (expected {expected})")
        all_pass = False
print("OK" if all_pass else "FAILED")
PY

# Test escaped dot handling
python - <<'PY'
from src.configs.config_utils import load_config
config = load_config({'model\\.config.name': 'test', 'model': {'type': 'ISFM'}})
assert hasattr(config, 'model.config.name'), "Missing escaped dot key"
assert config.model.type == 'ISFM', "Broken nested keys"
print("OK")
PY
```

## Time Estimate

1.5-2 hours total:
- P1 fixes (boolean + escape): 45 minutes
- P2 fixes (circular + depth): 30 minutes
- Test coverage: 30 minutes
- Validation and documentation: 15 minutes

## Dependencies

- None (can proceed independently)

## Risks

- Low: Changes are internal to parsing logic
- No public API changes
- Existing tests provide safety net

## Notes

This is a pure bug fix goal. No new features are being added to the config system.

The fixes ensure the existing contract (4×4 loading, dot-notation keys, base_configs inheritance) works correctly for edge cases that currently fail.
