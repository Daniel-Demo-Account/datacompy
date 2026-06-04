#
# Copyright 2026 Capital One Services, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Tests for base.py
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Add parent directory to path to allow importing from datacompy
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict

from datacompy.base import (
    BaseCompare,
    _resolve_template_path,
    df_to_str,
    get_column_tolerance,
    render,
    save_html_report,
    temp_column_name,
    validate_tolerance_parameter,
)


def test_temp_column_name_no_dataframes():
    """Test with no dataframes provided."""
    result = temp_column_name()
    assert result.startswith("_temp_")
    assert result == "_temp_0"  # First call should be _temp_0


def test_temp_column_name_with_columns():
    """Test with dataframes that have columns."""
    df1 = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame({"col3": [5, 6], "_temp_0": [7, 8]})

    # Should skip _temp_0 since it's in df2
    result = temp_column_name(df1, df2)
    assert result == "_temp_1"


def test_temp_column_name_multiple_calls():
    """Test multiple calls to temp_column_name."""
    # First call
    result1 = temp_column_name()
    assert result1 == "_temp_0"

    # Second call with a dataframe that has _temp_0
    df = pd.DataFrame({"_temp_0": [1, 2]})
    result2 = temp_column_name(df)
    assert result2 == "_temp_1"


def test_df_to_str_pandas_dataframe():
    """Test with pandas DataFrame."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    result = df_to_str(df)
    expected = df.to_string()
    assert result == expected


def test_df_to_str_pandas_dataframe_with_index():
    """Test with pandas DataFrame with index."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["x", "y"])
    result = df_to_str(df, on_index=True)
    expected = df.to_string()
    assert result == expected


def test_df_to_str_pandas_dataframe_without_index():
    """Test with pandas DataFrame without index."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["x", "y"])
    result = df_to_str(df, on_index=False)
    expected = df.reset_index(drop=True).to_string()
    assert result == expected


def test_df_to_str_other_type():
    """Test with a non-DataFrame type."""
    result = df_to_str([1, 2, 3])
    assert result == "[1, 2, 3]"


def test_render_template(tmp_path):
    """Test rendering a simple template."""
    # Create a test template file
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    template_file = template_dir / "test_template.j2"

    # Simple template with variables and a loop
    template_content = """Hello {{ name }}!

{% for item in items %}- {{ item }}
{% endfor %}

{% if show_message %}
Message: {{ message }}
{% endif %}"""

    template_file.write_text(template_content)

    # Test rendering with context
    context = {
        "name": "World",
        "items": ["Apple", "Banana", "Cherry"],
        "show_message": True,
        "message": "This is a test message",
    }

    # Render the template
    result = render(str(template_file), **context)

    # Verify the output
    expected_output = """Hello World!

- Apple
- Banana
- Cherry

Message: This is a test message"""

    # Normalize line endings for cross-platform compatibility
    assert (
        result.replace("\r\n", "\n").strip()
        == expected_output.replace("\r\n", "\n").strip()
    )

    # Test with a template in the specified templates directory
    default_template = template_dir / "default_test.j2"
    default_template.write_text("Default template: {{ value }}")

    # Use the full path to the template file
    result = render(str(default_template), value=42)
    assert result == "Default template: 42"


def test_save_html_report(tmp_path):
    """Test saving an HTML report."""
    temp_file = tmp_path / "report.html"

    # Call the function
    report_text = "Test report content"
    save_html_report(report_text, temp_file)

    # Check if file exists
    assert temp_file.exists()

    # Check file content
    content = temp_file.read_text()
    assert "Test report content" in content
    assert "<html>" in content
    assert "</html>" in content


def test_save_html_report_nonexistent_dir(tmp_path):
    """Test saving to a non-existent directory."""
    temp_path = tmp_path / "nonexistent" / "report.html"

    # This should create the directory and save the file
    save_html_report("Test report", temp_path)

    # Check if file exists
    assert temp_path.exists()


class TestCompareImplementation(BaseCompare):
    """Test implementation of BaseCompare for testing."""

    def __init__(self):
        self._df1 = None
        self._df2 = None
        self.join_columns = []

    @property
    def df1(self):
        return self._df1

    @df1.setter
    def df1(self, df1):
        self._df1 = df1

    @property
    def df2(self):
        return self._df2

    @df2.setter
    def df2(self, df2):
        self._df2 = df2

    def _validate_dataframe(self, index, cast_column_names_lower=True):
        pass

    def _compare(self, ignore_spaces, ignore_case):
        pass

    def df1_unq_columns(self):
        return set()

    def df2_unq_columns(self):
        return set()

    def intersect_columns(self):
        return set()

    def _dataframe_merge(self, ignore_spaces):
        pass

    def _intersect_compare(self, ignore_spaces, ignore_case):
        pass

    def all_columns_match(self):
        return True

    def all_rows_overlap(self):
        return True

    def count_matching_rows(self):
        return 0

    def intersect_rows_match(self):
        return True

    def matches(self, ignore_extra_columns=False):
        return True

    def subset(self):
        return True

    def sample_mismatch(self, column, sample_count=10, for_display=False):
        return None

    def all_mismatch(self, ignore_matching_cols=False):
        return None

    def report(self, sample_count=10, column_count=10, html_file=None):
        return ""


def test_base_compare_implementation():
    """Test that BaseCompare can be properly implemented and used."""
    test = TestCompareImplementation()
    assert isinstance(test, BaseCompare)

    # Test only_join_columns method
    test.join_columns = ["id"]
    test.df1 = pd.DataFrame({"id": [1, 2]})
    test.df2 = pd.DataFrame({"id": [1, 2]})
    assert test.only_join_columns()

    test.df2 = pd.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    assert not test.only_join_columns()


def test_resolve_absolute_path(tmp_path):
    """Test resolving an absolute path to a template file."""
    # Create a test template file
    template_file = tmp_path / "test_template.txt"
    template_file.write_text("Test template")

    # Test resolving the absolute path
    template_dir, resolved_name = _resolve_template_path(str(template_file))

    assert template_dir == str(template_file.parent)
    assert resolved_name == template_file.name


def test_resolve_relative_path(tmp_path, monkeypatch):
    """Test resolving a relative path to a template file."""
    # Create a test templates directory and file
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir()
    template_file = templates_dir / "test_template.j2"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving the relative path
    template_dir, resolved_name = _resolve_template_path("test_template.j2")

    assert template_dir == str(templates_dir)
    assert resolved_name == "test_template.j2"


def test_resolve_with_j2_extension(tmp_path, monkeypatch):
    """Test resolving a template without .j2 extension."""
    # Create a test templates directory and file with .j2 extension
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir()
    template_file = templates_dir / "test_template.j2"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving without .j2 extension
    template_dir, resolved_name = _resolve_template_path("test_template")

    assert template_dir == str(templates_dir)
    assert resolved_name == "test_template.j2"


def test_resolve_without_j2_extension(tmp_path, monkeypatch):
    """Test resolving a template that doesn't have .j2 extension."""
    # Create a test templates directory and file without .j2 extension
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir()
    template_file = templates_dir / "test_template"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving with .j2 extension
    template_dir, resolved_name = _resolve_template_path("test_template.j2")

    assert template_dir == str(templates_dir)
    assert resolved_name == "test_template"


def test_resolve_nonexistent_file(tmp_path, monkeypatch):
    """Test resolving a non-existent template file raises FileNotFoundError."""
    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test with a non-existent file
    with pytest.raises(FileNotFoundError) as excinfo:
        _resolve_template_path("nonexistent_template.j2")

    # Check that the error message contains the expected paths
    error_msg = str(excinfo.value)
    assert "nonexistent_template.j2" in error_msg
    assert "tried:" in error_msg


def test_resolve_with_subdirectories(tmp_path, monkeypatch):
    """Test resolving a template in a subdirectory."""
    # Create a test templates directory with subdirectories
    templates_dir = tmp_path / "templates"
    sub_dir = templates_dir / "subdir"
    sub_dir.mkdir(parents=True)

    template_file = sub_dir / "test_template.j2"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving with a relative path
    template_dir, resolved_name = _resolve_template_path("subdir/test_template.j2")

    assert template_dir == str(templates_dir)
    assert resolved_name == "subdir/test_template.j2"


def test_validate_tolerance_float() -> None:
    """Test validation of float tolerance values."""
    assert validate_tolerance_parameter(0.1, "abs_tol") == {"default": 0.1}
    assert validate_tolerance_parameter(0, "abs_tol") == {"default": 0.0}
    with pytest.raises(ValueError, match="abs_tol cannot be negative"):
        validate_tolerance_parameter(-0.1, "abs_tol")


def test_validate_tolerance_dict() -> None:
    """Test validation of dictionary tolerance values."""
    tol_dict: Dict[str, float] = {"col1": 0.1, "col2": 0.2, "default": 0.05}
    result = validate_tolerance_parameter(tol_dict, "abs_tol")
    assert result == {"col1": 0.1, "col2": 0.2, "default": 0.05}

    # Test dictionary without default value
    tol_dict = {"col1": 0.1, "col2": 0.2}
    result = validate_tolerance_parameter(tol_dict, "abs_tol")
    assert result == {"col1": 0.1, "col2": 0.2, "default": 0.0}

    # Test invalid values
    with pytest.raises(ValueError, match="must be numeric"):
        validate_tolerance_parameter({"col1": "invalid"}, "abs_tol")  # type: ignore
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_tolerance_parameter({"col1": -0.1}, "abs_tol")


def test_case_sensitivity() -> None:
    """Test case sensitivity handling."""
    tol_dict = {"COL1": 0.1, "Col2": 0.2}

    # Test with case sensitivity lower
    result = validate_tolerance_parameter(tol_dict, "abs_tol", case_mode="lower")
    assert result == {"col1": 0.1, "col2": 0.2, "default": 0.0}

    # Test with case sensitivity disabled
    result = validate_tolerance_parameter(tol_dict, "abs_tol", case_mode="preserve")
    assert result == {"COL1": 0.1, "Col2": 0.2, "default": 0.0}

    # Test with case sensitivity upper
    result = validate_tolerance_parameter(tol_dict, "abs_tol", case_mode="upper")
    assert result == {"COL1": 0.1, "COL2": 0.2, "default": 0.0}


def test_get_column_tolerance_exact_match():
    """Test get_column_tolerance returns the value for an exact column match."""
    tol_dict = {"col1": 0.1, "col2": 0.2, "default": 0.05}
    assert get_column_tolerance("col1", tol_dict) == pytest.approx(0.1)
    assert get_column_tolerance("col2", tol_dict) == pytest.approx(0.2)


def test_get_column_tolerance_default():
    """Test get_column_tolerance returns the default value if column not found."""
    tol_dict = {"col1": 0.1, "default": 0.05}
    assert get_column_tolerance("colX", tol_dict) == pytest.approx(0.05)


def test_get_column_tolerance_no_default():
    """Test get_column_tolerance returns 0.0 if column and default not found."""
    tol_dict = {"col1": 0.1}
    assert get_column_tolerance("colX", tol_dict) == pytest.approx(0.0)


def test_get_column_tolerance_empty_dict():
    """Test get_column_tolerance returns 0.0 if tol_dict is empty."""
    tol_dict = {}
    assert get_column_tolerance("col1", tol_dict) == pytest.approx(0.0)


def test_get_column_tolerance_column_is_default():
    """Test get_column_tolerance returns the value for 'default' if column is literally 'default'."""
    tol_dict = {"default": 0.07}
    assert get_column_tolerance("default", tol_dict) == pytest.approx(0.07)


# --- Additional coverage for validate_tolerance_parameter ---


def test_validate_tolerance_invalid_type() -> None:
    """Test that passing an invalid type raises TypeError."""
    with pytest.raises(TypeError, match="abs_tol must be a float or dictionary"):
        validate_tolerance_parameter("not_a_number", "abs_tol")  # type: ignore

    with pytest.raises(TypeError, match="rel_tol must be a float or dictionary"):
        validate_tolerance_parameter([0.1, 0.2], "rel_tol")  # type: ignore


def test_validate_tolerance_invalid_case_mode() -> None:
    """Test that an invalid case_mode raises ValueError."""
    with pytest.raises(ValueError, match="case_mode must be"):
        validate_tolerance_parameter(0.1, "abs_tol", case_mode="invalid")


def test_validate_tolerance_integer_input() -> None:
    """Test that integer input is coerced to float in the result dict."""
    result = validate_tolerance_parameter(1, "abs_tol")
    assert result == {"default": 1.0}
    assert isinstance(result["default"], float)


def test_validate_tolerance_dict_with_integer_values() -> None:
    """Test that integer values in a dict are converted to float."""
    tol_dict: Dict[str, float] = {"col1": 1, "col2": 2}
    result = validate_tolerance_parameter(tol_dict, "abs_tol")
    assert result == {"col1": 1.0, "col2": 2.0, "default": 0.0}
    assert isinstance(result["col1"], float)


# --- Additional coverage for _resolve_template_path ---


def test_resolve_absolute_path_nonexistent():
    """Test that an absolute path to a nonexistent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Template file not found"):
        _resolve_template_path("/tmp/nonexistent_template_xyz123.j2")


def test_resolve_default_report_template():
    """Test resolving the default report template file that ships with the package."""
    template_dir, template_file = _resolve_template_path("report_template.j2")
    assert template_file == "report_template.j2"
    assert Path(template_dir, template_file).exists()


# --- Additional coverage for render() ---


def test_render_with_default_report_template():
    """Test render() can load and render the real report_template.j2 with minimal context."""
    context = {
        "df1_name": "left",
        "df2_name": "right",
        "df1_shape": (3, 4),
        "df2_shape": (3, 4),
        "column_count": 10,
        "column_summary": {
            "common_columns": 4,
            "df1_unique": 0,
            "df2_unique": 0,
            "df1_name": "left",
            "df2_name": "right",
        },
        "row_summary": {
            "match_columns": "id",
            "has_duplicates": False,
            "abs_tol": 0.0,
            "rel_tol": 0.0,
            "common_rows": 3,
            "df1_unique": 0,
            "df2_unique": 0,
            "df1_name": "left",
            "df2_name": "right",
            "equal_rows": 3,
            "unequal_rows": 0,
        },
        "column_comparison": {
            "unequal_columns": 0,
            "equal_columns": 3,
            "unequal_values": 0,
        },
        "mismatch_stats": {
            "stats": [],
            "samples": [],
            "has_samples": False,
            "has_mismatches": False,
        },
        "df1_unique_rows": {"has_rows": False, "rows": "", "columns": []},
        "df2_unique_rows": {"has_rows": False, "rows": "", "columns": []},
    }
    result = render("report_template.j2", **context)
    assert "DataComPy Comparison" in result
    assert "left" in result
    assert "right" in result


def test_render_nonexistent_template_raises():
    """Test that render() raises FileNotFoundError for a nonexistent template."""
    with pytest.raises(FileNotFoundError):
        render("totally_nonexistent_template_xyz.j2")


# --- Additional coverage for _set_and_validate_sensitive_columns via BaseCompare ---


def test_set_and_validate_sensitive_columns_cast_lower():
    """Test that sensitive columns are lowered when cast_column_names_lower is True."""
    test = TestCompareImplementation()
    test.cast_column_names_lower = True
    test.df1 = pd.DataFrame({"col_a": [1], "col_b": [2]})
    test.df2 = pd.DataFrame({"col_a": [1], "col_b": [2]})

    test._set_and_validate_sensitive_columns(["COL_A", "COL_B"])
    assert test.sensitive_columns == ["col_a", "col_b"]


def test_set_and_validate_sensitive_columns_none_normalization():
    """Test that empty list is normalized to None."""
    test = TestCompareImplementation()
    test.cast_column_names_lower = False
    test.df1 = pd.DataFrame({"a": [1]})
    test.df2 = pd.DataFrame({"a": [1]})

    test._set_and_validate_sensitive_columns([])
    assert test.sensitive_columns is None

    test._set_and_validate_sensitive_columns(None)
    assert test.sensitive_columns is None


def test_set_and_validate_sensitive_columns_warns_unused(caplog):
    """Test that a warning is logged for columns not in either df."""
    import logging

    test = TestCompareImplementation()
    test.cast_column_names_lower = False
    test.df1 = pd.DataFrame({"a": [1], "b": [2]})
    test.df2 = pd.DataFrame({"a": [1], "c": [3]})

    with caplog.at_level(logging.WARNING):
        test._set_and_validate_sensitive_columns(["x", "y"])
    assert "sensitive columns not found in either df1 or df2" in caplog.text
    assert "x" in caplog.text
    assert "y" in caplog.text


# --- Additional coverage for df_to_str ---


def test_df_to_str_with_sample_count():
    """Test that df_to_str respects sample_count and truncates."""
    df = pd.DataFrame({"A": range(100), "B": range(100)})
    result = df_to_str(df, sample_count=5)
    # Should only have 5 data rows
    lines = [line for line in result.strip().split("\n") if line.strip()]
    # Header row + 5 data rows = 6 lines at most
    assert len(lines) <= 7


# --- Additional coverage for reveal_sensitive_columns NOP ---


def test_reveal_sensitive_columns_nop():
    """Test that reveal_sensitive_columns is a NOP when there are no sensitive columns."""
    test = TestCompareImplementation()
    test.cast_column_names_lower = False
    test._sensitive_columns = None
    test.column_stats = [{"column": "a", "unequal_cnt": 0}]
    test.ignore_spaces = False
    test.ignore_case = False

    # Should not raise and should not clear column_stats
    test.reveal_sensitive_columns()
    assert test.column_stats == [{"column": "a", "unequal_cnt": 0}]
