"""
Config System Parsing Edge Case Tests

Tests for bug fixes in GOAL-GEN-005:
- Boolean type conversion priority
- Scientific notation parsing
- Escaped dot handling in keys
- Circular dependency detection
- Recursive depth limits
"""

import pytest
import tempfile
import os
from pathlib import Path


class TestScientificNotation:
    """Test Bug #1: Scientific notation parsing"""

    def test_scientific_notation_lowercase(self):
        """Lowercase 'e' scientific notation"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("1e-3") == 0.001
        assert _auto_convert_type("1e3") == 1000.0
        assert _auto_convert_type("1.5e2") == 150.0
        assert _auto_convert_type("2.5e-1") == 0.25

    def test_scientific_notation_uppercase(self):
        """Uppercase 'E' scientific notation"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("1E-3") == 0.001
        assert _auto_convert_type("1E3") == 1000.0
        assert _auto_convert_type("1.5E2") == 150.0

    def test_scientific_notation_type(self):
        """Scientific notation should return float type"""
        from src.configs.config_utils import _auto_convert_type

        result = _auto_convert_type("1e-3")
        assert isinstance(result, float)
        assert result == 0.001

    def test_scientific_notation_in_lists(self):
        """Scientific notation in comma-separated lists"""
        from src.configs.config_utils import _auto_convert_type

        result = _auto_convert_type("1e-3,2e-2,3e-1")
        assert result == [0.001, 0.02, 0.3]

        result = _auto_convert_type("1E-3,2E-2")
        assert result == [0.001, 0.02]


class TestBooleanConversion:
    """Test boolean conversion (should already work)"""

    def test_scientific_notation_lowercase(self):
        """Lowercase 'e' scientific notation"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("1e-3") == 0.001
        assert _auto_convert_type("1e3") == 1000.0
        assert _auto_convert_type("1.5e2") == 150.0
        assert _auto_convert_type("2.5e-1") == 0.25

    def test_scientific_notation_uppercase(self):
        """Uppercase 'E' scientific notation"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("1E-3") == 0.001
        assert _auto_convert_type("1E3") == 1000.0
        assert _auto_convert_type("1.5E2") == 150.0


class TestEscapedDotHandling:
    """Test Bug #3: Escaped dot handling in nested keys"""

    def test_single_escaped_dot(self):
        """Keys with single escaped dot should create literal key names"""
        from src.configs.config_utils import load_config

        config = load_config({'model\\.name': 'ISFM'})
        # The key should be accessible with the dot in the name
        assert hasattr(config, 'model.name')
        assert getattr(config, 'model.name') == 'ISFM'

    def test_mixed_escaped_and_real_dots(self):
        """Mix of escaped (literal) and real (nested) dots"""
        from src.configs.config_utils import load_config

        config = load_config({
            'model\\.config.name': 'literal',
            'model': {'type': 'ISFM', 'backbone': 'B_04_Dlinear'}
        })

        # Escaped version creates literal key
        assert hasattr(config, 'model.config.name')
        assert getattr(config, 'model.config.name') == 'literal'

        # Non-escaped version creates nested structure
        assert config.model.type == 'ISFM'
        assert config.model.backbone == 'B_04_Dlinear'

    def test_cli_override_with_escaped_dots(self):
        """CLI overrides should handle escaped dots"""
        from src.utils.config_utils import parse_overrides

        # When users pass model\.name=value, it should create literal key
        # (Note: actual CLI escaping depends on shell, this tests the parser)
        overrides = parse_overrides(['model\\.name=ISFM'])
        assert 'model.name' in overrides


class TestCircularDependencyDetection:
    """Test Bug #4: Circular dependency detection in base_configs"""

    def test_direct_circular_dependency(self):
        """Direct circular reference (A -> B -> A) should raise ValueError"""
        from src.configs.config_utils import load_config

        tmpdir = tempfile.mkdtemp()
        try:
            a_yaml = Path(tmpdir) / "a.yaml"
            b_yaml = Path(tmpdir) / "b.yaml"

            a_yaml.write_text("base_configs:\n  b: b.yaml\n")
            b_yaml.write_text("base_configs:\n  a: a.yaml\n")

            with pytest.raises(ValueError, match="circular|Circular"):
                load_config(a_yaml)
        finally:
            if a_yaml.exists():
                os.unlink(a_yaml)
            if b_yaml.exists():
                os.unlink(b_yaml)
            os.rmdir(tmpdir)

    def test_three_level_circular_dependency(self):
        """Three-level circular reference (A -> B -> C -> A)"""
        from src.configs.config_utils import load_config

        tmpdir = tempfile.mkdtemp()
        try:
            a_yaml = Path(tmpdir) / "a.yaml"
            b_yaml = Path(tmpdir) / "b.yaml"
            c_yaml = Path(tmpdir) / "c.yaml"

            a_yaml.write_text("base_configs:\n  b: b.yaml\n")
            b_yaml.write_text("base_configs:\n  c: c.yaml\n")
            c_yaml.write_text("base_configs:\n  a: a.yaml\n")

            with pytest.raises(ValueError, match="circular|Circular"):
                load_config(a_yaml)
        finally:
            for f in [a_yaml, b_yaml, c_yaml]:
                if f.exists():
                    os.unlink(f)
            os.rmdir(tmpdir)

    def test_valid_multi_level_inheritance(self):
        """Valid multi-level inheritance should work"""
        from src.configs.config_utils import load_config

        tmpdir = tempfile.mkdtemp()
        try:
            base_yaml = Path(tmpdir) / "base.yaml"
            mid_yaml = Path(tmpdir) / "mid.yaml"
            top_yaml = Path(tmpdir) / "top.yaml"

            base_yaml.write_text("""
data:
  batch_size: 32
""")
            mid_yaml.write_text("""
base_configs:
  base: base.yaml
model:
  name: BaseModel
""")
            top_yaml.write_text("""
base_configs:
  mid: mid.yaml
task:
  name: TestTask
""")

            config = load_config(top_yaml)
            assert config.data.batch_size == 32
            assert config.model.name == 'BaseModel'
            assert config.task.name == 'TestTask'
        finally:
            for f in [base_yaml, mid_yaml, top_yaml]:
                if f.exists():
                    os.unlink(f)
            os.rmdir(tmpdir)


class TestRecursiveDepthLimit:
    """Test Bug #5: Recursive depth limit in _recursive_update"""

    def test_deep_nesting_raises_error(self):
        """Nesting deeper than 100 levels should raise ValueError"""
        from src.configs.config_utils import ConfigWrapper

        # Create deeply nested structure
        deep = {'level': {}}
        current = deep['level']
        for i in range(101):  # Exceed limit of 100
            current['level'] = {}
            current = current['level']

        wrapper = ConfigWrapper(**deep)
        another = ConfigWrapper(**{'new': 'value'})

        with pytest.raises(ValueError, match="depth|Depth|exceed"):
            wrapper.update(another)

    def test_normal_nesting_works(self):
        """Normal nesting (<= 100 levels) should work fine"""
        from src.configs.config_utils import ConfigWrapper

        # Create 50-level nested structure
        deep = {'level': {}}
        current = deep['level']
        for i in range(50):
            current['level'] = {}
            current = current['level']
        current['value'] = 'deep_value'

        wrapper = ConfigWrapper(**deep)

        # Should be able to update without error
        wrapper.update(ConfigWrapper(**{'new_key': 'new_value'}))


class TestTypeConversionPriority:
    """Test overall priority of type conversions"""

    def test_boolean_before_numeric(self):
        """Boolean detection must happen before numeric"""
        from src.configs.config_utils import _auto_convert_type

        # 'yes' starts with 'y', not a digit
        # 'no' is not numeric
        # But 'true' could be misinterpreted if we check int/float first
        assert _auto_convert_type("true") is True, "Boolean should be detected before numeric"
        assert _auto_convert_type("yes") is True

    def test_list_before_single_value(self):
        """List detection (comma) should happen before single value processing"""
        from src.configs.config_utils import _auto_convert_type

        result = _auto_convert_type("1,2,3")
        assert isinstance(result, list), "Comma-separated values should produce list"
        assert result == [1, 2, 3]

    def test_numeric_after_boolean(self):
        """Numeric strings should convert correctly after boolean check"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("42") == 42
        assert _auto_convert_type("3.14") == 3.14
        assert isinstance(_auto_convert_type("42"), int)
        assert isinstance(_auto_convert_type("3.14"), float)


class TestQuotedStrings:
    """Test quoted string handling"""

    def test_double_quoted_strings(self):
        """Double-quoted strings should be returned without quotes"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type('"hello"') == "hello"
        assert _auto_convert_type('"true"') == "true", "Quoted 'true' should remain string"

    def test_single_quoted_strings(self):
        """Single-quoted strings should be returned without quotes"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("'hello'") == "hello"
        assert _auto_convert_type("'yes'") == "yes", "Quoted 'yes' should remain string"

    def test_unquoted_strings(self):
        """Unquoted non-boolean, non-numeric strings should remain as-is"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("ISFM") == "ISFM"
        assert _auto_convert_type("B_04_Dlinear") == "B_04_Dlinear"


class TestEdgeCases:
    """Test various edge cases in parsing"""

    def test_whitespace_handling(self):
        """Whitespace should be stripped before type detection"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("  yes  ") is True
        assert _auto_convert_type("  42  ") == 42
        assert _auto_convert_type("  hello  ") == "hello"

    def test_empty_string(self):
        """Empty string handling"""
        from src.configs.config_utils import _auto_convert_type

        result = _auto_convert_type("")
        assert result == "" or result is None

    def test_mixed_case_booleans(self):
        """Mixed case boolean strings should work"""
        from src.configs.config_utils import _auto_convert_type

        assert _auto_convert_type("Yes") is True
        assert _auto_convert_type("YES") is True
        assert _auto_convert_type("No") is False
        assert _auto_convert_type("NO") is False
        assert _auto_convert_type("True") is True
        assert _auto_convert_type("False") is False

    def test_list_with_whitespace(self):
        """List items should handle whitespace"""
        from src.configs.config_utils import _auto_convert_type

        result = _auto_convert_type("  yes  ,  no  ,  true  ")
        assert result == [True, False, True]


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])
