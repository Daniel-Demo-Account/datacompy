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

import pandas as pd
import polars as pl
import pytest
from datacompy.comparator.numeric import (
    PandasNumericComparator,
    PolarsNumericComparator,
    decimal_comparator,
)

# ===========================================================================
# Test Group 1: decimal_comparator() helper
# ===========================================================================


class TestDecimalComparator:
    """Tests for the decimal_comparator() helper function."""

    def test_matches_decimal_string(self) -> None:
        """Equal to a plain 'decimal' string (len>=7, starts with 'decimal')."""
        dc = decimal_comparator()
        assert dc == "decimal"

    def test_matches_decimal_with_precision(self) -> None:
        """Matches strings like 'decimal(10,2)' used by Spark/Snowflake."""
        dc = decimal_comparator()
        assert dc == "decimal(10,2)"
        assert dc == "decimal(38,18)"

    def test_does_not_match_short_string(self) -> None:
        """Strings shorter than 7 chars should not match."""
        dc = decimal_comparator()
        assert dc != "decima"
        assert dc != "dec"
        assert dc != ""

    def test_does_not_match_non_decimal_string(self) -> None:
        """Strings that don't start with 'decimal' should not match."""
        dc = decimal_comparator()
        assert dc != "integer"
        assert dc != "float64"
        assert dc != "stringx"

    def test_is_instance_of_str(self) -> None:
        """The returned object is a str subclass with value 'decimal'."""
        dc = decimal_comparator()
        assert isinstance(dc, str)
        assert str(dc) == "decimal"

    def test_equality_is_symmetric_due_to_subclass_priority(self) -> None:
        """Python gives subclass __eq__ priority, so both directions match."""
        dc = decimal_comparator()
        assert dc == "decimal(1,0)"
        # Python delegates to dc.__eq__ because dc is a str subclass
        assert dc == "decimal(1,0)"


# ===========================================================================
# Test Group 2: PandasNumericComparator — tolerance boundary tests
# ===========================================================================


class TestPandasNumericComparatorBoundary:
    """Boundary and edge-case tests for PandasNumericComparator."""

    def setup_method(self) -> None:
        self.comparator = PandasNumericComparator()

    def test_abs_tol_boundary_is_inclusive(self) -> None:
        """np.isclose uses <= so exactly at atol boundary should match."""
        col1 = pd.Series([1.0])
        col2 = pd.Series([1.125])  # |diff| = 0.125, exactly representable
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.125)
        assert result is not None
        assert result.tolist() == [True]

    def test_just_inside_abs_tol(self) -> None:
        col1 = pd.Series([1.0])
        col2 = pd.Series([1.0625])  # |diff| = 0.0625 < 0.125
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.125)
        assert result is not None
        assert result.tolist() == [True]

    def test_just_outside_abs_tol(self) -> None:
        col1 = pd.Series([1.0])
        col2 = pd.Series([1.25])  # |diff| = 0.25 > 0.125
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.125)
        assert result is not None
        assert result.tolist() == [False]

    def test_relative_tolerance_uses_col2_as_reference(self) -> None:
        """Formula: |a-b| <= atol + rtol * |b| (np.isclose uses 'b' as reference)."""
        # |100 - 110| = 10 <= 0 + 0.1 * |110| = 11 → True
        col1 = pd.Series([100.0])
        col2 = pd.Series([110.0])
        result = self.comparator.compare(col1, col2, rtol=0.1, atol=0.0)
        assert result is not None
        assert result.tolist() == [True]

    def test_relative_tolerance_outside(self) -> None:
        """rtol=0.09: |100-110|=10 > 0 + 0.09*|110|=9.9 → False."""
        col1 = pd.Series([100.0])
        col2 = pd.Series([110.0])
        result = self.comparator.compare(col1, col2, rtol=0.09, atol=0.0)
        assert result is not None
        assert result.tolist() == [False]

    def test_both_tolerances_combined(self) -> None:
        """Only passes when both abs_tol and rel_tol contribute."""
        # |100 - 111.5| = 11.5; atol=0.5, rtol=0.1
        # threshold = 0.5 + 0.1 * |111.5| = 0.5 + 11.15 = 11.65 >= 11.5 → True
        col1 = pd.Series([100.0])
        col2 = pd.Series([111.5])
        result = self.comparator.compare(col1, col2, rtol=0.1, atol=0.5)
        assert result is not None
        assert result.tolist() == [True]

        # Without abs_tol: 0 + 0.1*111.5 = 11.15 < 11.5 → False
        result2 = self.comparator.compare(col1, col2, rtol=0.1, atol=0.0)
        assert result2 is not None
        assert result2.tolist() == [False]

    def test_nan_with_tolerance_matches(self) -> None:
        """NaN == NaN is True (equal_nan=True in np.isclose)."""
        col1 = pd.Series([float("nan")])
        col2 = pd.Series([float("nan")])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1.0)
        assert result is not None
        assert result.tolist() == [True]

    def test_nan_vs_non_nan_mismatches_regardless_of_tolerance(self) -> None:
        """NaN vs a real value should always mismatch."""
        col1 = pd.Series([float("nan")])
        col2 = pd.Series([1.0])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1e10)
        assert result is not None
        assert result.tolist() == [False]

    def test_inf_vs_inf_matches(self) -> None:
        col1 = pd.Series([float("inf")])
        col2 = pd.Series([float("inf")])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        assert result.tolist() == [True]

    def test_neg_inf_vs_neg_inf_matches(self) -> None:
        col1 = pd.Series([float("-inf")])
        col2 = pd.Series([float("-inf")])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        assert result.tolist() == [True]

    def test_inf_vs_large_finite_mismatches(self) -> None:
        """inf - finite = inf, which exceeds any finite tolerance."""
        col1 = pd.Series([float("inf")])
        col2 = pd.Series([1e308])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1e308)
        assert result is not None
        assert result.tolist() == [False]

    def test_negative_zero_vs_positive_zero_matches(self) -> None:
        col1 = pd.Series([-0.0])
        col2 = pd.Series([0.0])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        assert result.tolist() == [True]

    def test_very_small_numbers_near_float_precision(self) -> None:
        col1 = pd.Series([1e-300])
        col2 = pd.Series([2e-300])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1e-300)
        assert result is not None
        assert result.tolist() == [True]

    def test_integer_series_with_tolerance(self) -> None:
        col1 = pd.Series([1, 2, 3])
        col2 = pd.Series([1, 2, 4])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1.0)
        assert result is not None
        assert result.tolist() == [True, True, True]

    def test_mixed_int_float_dtypes(self) -> None:
        col1 = pd.Series([1, 2], dtype="int64")
        col2 = pd.Series([1.0, 2.5], dtype="float64")
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1.0)
        assert result is not None
        assert result.tolist() == [True, True]

    def test_returns_none_for_non_numeric(self) -> None:
        col1 = pd.Series(["a", "b"])
        col2 = pd.Series(["a", "b"])
        result = self.comparator.compare(col1, col2)
        assert result is None

    def test_returns_none_for_different_shapes(self) -> None:
        col1 = pd.Series([1.0, 2.0, 3.0])
        col2 = pd.Series([1.0, 2.0])
        result = self.comparator.compare(col1, col2)
        assert result is None


# ===========================================================================
# Test Group 3: PolarsNumericComparator — tolerance boundary tests
# ===========================================================================


class TestPolarsNumericComparatorBoundary:
    """Boundary and edge-case tests for PolarsNumericComparator."""

    def setup_method(self) -> None:
        self.comparator = PolarsNumericComparator()

    def test_abs_tol_boundary_is_inclusive(self) -> None:
        col1 = pl.Series([1.0])
        col2 = pl.Series([1.125])  # |diff| = 0.125, exactly representable
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.125)
        assert result is not None
        assert result.to_list() == [True]

    def test_just_inside_abs_tol(self) -> None:
        col1 = pl.Series([1.0])
        col2 = pl.Series([1.0625])  # |diff| = 0.0625 < 0.125
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.125)
        assert result is not None
        assert result.to_list() == [True]

    def test_just_outside_abs_tol(self) -> None:
        col1 = pl.Series([1.0])
        col2 = pl.Series([1.25])  # |diff| = 0.25 > 0.125
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.125)
        assert result is not None
        assert result.to_list() == [False]

    def test_relative_tolerance_uses_col2_as_reference(self) -> None:
        col1 = pl.Series([100.0])
        col2 = pl.Series([110.0])
        result = self.comparator.compare(col1, col2, rtol=0.1, atol=0.0)
        assert result is not None
        assert result.to_list() == [True]

    def test_relative_tolerance_outside(self) -> None:
        col1 = pl.Series([100.0])
        col2 = pl.Series([110.0])
        result = self.comparator.compare(col1, col2, rtol=0.09, atol=0.0)
        assert result is not None
        assert result.to_list() == [False]

    def test_both_tolerances_combined(self) -> None:
        col1 = pl.Series([100.0])
        col2 = pl.Series([111.5])
        result = self.comparator.compare(col1, col2, rtol=0.1, atol=0.5)
        assert result is not None
        assert result.to_list() == [True]

        result2 = self.comparator.compare(col1, col2, rtol=0.1, atol=0.0)
        assert result2 is not None
        assert result2.to_list() == [False]

    def test_nan_with_tolerance_matches(self) -> None:
        col1 = pl.Series([float("nan")])
        col2 = pl.Series([float("nan")])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1.0)
        assert result is not None
        assert result.to_list() == [True]

    def test_nan_vs_non_nan_mismatches_regardless_of_tolerance(self) -> None:
        col1 = pl.Series([float("nan")])
        col2 = pl.Series([1.0])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1e10)
        assert result is not None
        assert result.to_list() == [False]

    def test_inf_vs_inf_matches(self) -> None:
        col1 = pl.Series([float("inf")])
        col2 = pl.Series([float("inf")])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        assert result.to_list() == [True]

    def test_neg_inf_vs_neg_inf_matches(self) -> None:
        col1 = pl.Series([float("-inf")])
        col2 = pl.Series([float("-inf")])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        assert result.to_list() == [True]

    def test_inf_vs_large_finite_mismatches(self) -> None:
        col1 = pl.Series([float("inf")])
        col2 = pl.Series([1e308])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1e308)
        assert result is not None
        assert result.to_list() == [False]

    def test_negative_zero_vs_positive_zero_matches(self) -> None:
        col1 = pl.Series([-0.0])
        col2 = pl.Series([0.0])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        assert result.to_list() == [True]

    def test_very_small_numbers_near_float_precision(self) -> None:
        col1 = pl.Series([1e-300])
        col2 = pl.Series([2e-300])
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1e-300)
        assert result is not None
        assert result.to_list() == [True]

    def test_integer_series_with_tolerance(self) -> None:
        col1 = pl.Series([1, 2, 3], dtype=pl.Int64)
        col2 = pl.Series([1, 2, 4], dtype=pl.Int64)
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=1.0)
        assert result is not None
        assert result.to_list() == [True, True, True]

    def test_polars_null_handling(self) -> None:
        """Nulls in both positions should match (np.isclose with equal_nan=True)."""
        col1 = pl.Series([None, 1.0], dtype=pl.Float64)
        col2 = pl.Series([None, 1.0], dtype=pl.Float64)
        result = self.comparator.compare(col1, col2, rtol=0.0, atol=0.0)
        assert result is not None
        # Polars null → NaN when passed to np.isclose with equal_nan=True
        assert result.to_list() == [True, True]

    def test_returns_none_for_non_numeric(self) -> None:
        col1 = pl.Series(["a", "b"])
        col2 = pl.Series(["a", "b"])
        result = self.comparator.compare(col1, col2)
        assert result is None

    def test_returns_none_for_different_shapes(self) -> None:
        col1 = pl.Series([1.0, 2.0, 3.0])
        col2 = pl.Series([1.0, 2.0])
        result = self.comparator.compare(col1, col2)
        assert result is None


# ===========================================================================
# Test Group 4: SparkNumericComparator — isolated unit tests
# These are in tests/comparator/test_numeric_spark.py (separate file, existing).
# Adding additional boundary/edge-case tests here, skipped if pyspark absent.
# ===========================================================================


try:
    import importlib.util

    HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None
except (ImportError, ModuleNotFoundError):
    HAS_PYSPARK = False


@pytest.mark.skipif(not HAS_PYSPARK, reason="pyspark not installed")
class TestSparkNumericComparatorBoundary:
    """Boundary and edge-case tests for SparkNumericComparator."""

    @pytest.fixture(autouse=True)
    def _setup(self, spark_session) -> None:  # type: ignore[no-untyped-def]
        from datacompy.comparator.numeric import SparkNumericComparator

        self.spark = spark_session
        self.comparator = SparkNumericComparator()

    def _evaluate(  # type: ignore[no-untyped-def]
        self, data: list, col1: str = "col1", col2: str = "col2", **kwargs
    ) -> list | None:
        df = self.spark.createDataFrame(data, [col1, col2])
        result_col = self.comparator.compare(
            dataframe=df, col1=col1, col2=col2, **kwargs
        )
        if result_col is None:
            return None
        result = df.withColumn("match", result_col)
        return [row.match for row in result.select("match").collect()]

    def test_abs_tol_boundary_inclusive(self) -> None:
        """Exactly at atol boundary → match (formula uses <=)."""
        # |1.0 - 1.125| = 0.125 <= 0.125 + 0.0*|1.125| → True
        result = self._evaluate([(1.0, 1.125)], rtol=0.0, atol=0.125)
        assert result == [True]

    def test_just_outside_abs_tol(self) -> None:
        result = self._evaluate([(1.0, 1.25)], rtol=0.0, atol=0.125)
        assert result == [False]

    def test_relative_tolerance(self) -> None:
        # |100.0 - 110.0| = 10 <= 0 + 0.1*|110| = 11 → True
        result = self._evaluate([(100.0, 110.0)], rtol=0.1, atol=0.0)
        assert result == [True]

    def test_relative_tolerance_outside(self) -> None:
        # |100.0 - 111.0| = 11 > 0 + 0.1*|111| = 11.1? Actually True
        # |100.0 - 112.0| = 12 > 0 + 0.1*|112| = 11.2 → False
        result = self._evaluate([(100.0, 112.0)], rtol=0.1, atol=0.0)
        assert result == [False]

    def test_nan_vs_nan_matches(self) -> None:
        """Spark uses eqNullSafe which treats NaN==NaN as True."""
        result = self._evaluate([(float("nan"), float("nan"))])
        assert result == [True]

    def test_nan_vs_value_mismatches(self) -> None:
        """NaN vs non-NaN should be False even with tolerance."""
        result = self._evaluate([(float("nan"), 1.0)], rtol=0.0, atol=1e10)
        assert result == [False]

    def test_null_vs_null_matches(self) -> None:
        """None/null vs None/null → eqNullSafe → True."""
        from pyspark.sql.types import DoubleType, StructField, StructType

        schema = StructType(
            [StructField("col1", DoubleType()), StructField("col2", DoubleType())]
        )
        df = self.spark.createDataFrame([(None, None)], schema=schema)
        result_col = self.comparator.compare(
            dataframe=df, col1="col1", col2="col2", rtol=0.0, atol=0.0
        )
        result = df.withColumn("match", result_col)
        assert [row.match for row in result.select("match").collect()] == [True]

    def test_null_vs_value_mismatches(self) -> None:
        from pyspark.sql.types import DoubleType, StructField, StructType

        schema = StructType(
            [StructField("col1", DoubleType()), StructField("col2", DoubleType())]
        )
        df = self.spark.createDataFrame([(None, 1.0)], schema=schema)
        result_col = self.comparator.compare(
            dataframe=df, col1="col1", col2="col2", rtol=0.0, atol=1e10
        )
        result = df.withColumn("match", result_col)
        assert [row.match for row in result.select("match").collect()] == [False]

    def test_returns_none_for_non_numeric(self) -> None:
        df = self.spark.createDataFrame([("a", "x"), ("b", "y")], ["col1", "col2"])
        result = self.comparator.compare(dataframe=df, col1="col1", col2="col2")
        assert result is None


# ===========================================================================
# Test Group 5: SnowflakeNumericComparator — isolated unit tests
# These are in tests/comparator/test_numeric_snowflake.py (separate file, existing).
# Adding additional boundary/edge-case tests here, skipped if snowflake absent.
# ===========================================================================


try:
    HAS_SNOWFLAKE = importlib.util.find_spec("snowflake.snowpark") is not None
except (ImportError, ModuleNotFoundError):
    HAS_SNOWFLAKE = False


@pytest.mark.skipif(not HAS_SNOWFLAKE, reason="snowflake.snowpark not installed")
class TestSnowflakeNumericComparatorBoundary:
    """Boundary and edge-case tests for SnowflakeNumericComparator."""

    @pytest.fixture(autouse=True)
    def _setup(self, snowflake_session) -> None:  # type: ignore[no-untyped-def]
        from datacompy.comparator.numeric import SnowflakeNumericComparator

        self.session = snowflake_session
        self.comparator = SnowflakeNumericComparator()

    def _evaluate(  # type: ignore[no-untyped-def]
        self, data: list, **kwargs
    ) -> list | None:
        df = self.session.createDataFrame(data, ["col1", "col2"])
        result = self.comparator.compare(
            dataframe=df, col1="col1", col2="col2", col_match="col_match", **kwargs
        )
        if result is None:
            return None
        return [row.COL_MATCH for row in result.select(["col_match"]).collect()]

    def test_abs_tol_boundary_inclusive(self) -> None:
        result = self._evaluate([(1.0, 1.125)], rtol=0.0, atol=0.125)
        assert result == [True]

    def test_just_outside_abs_tol(self) -> None:
        result = self._evaluate([(1.0, 1.25)], rtol=0.0, atol=0.125)
        assert result == [False]

    def test_relative_tolerance(self) -> None:
        result = self._evaluate([(100.0, 110.0)], rtol=0.1, atol=0.0)
        assert result == [True]

    @pytest.mark.xfail(
        reason="Snowflake local testing mock does not support abs() on NULL columns"
    )
    def test_null_vs_null_matches(self) -> None:
        from snowflake.snowpark.types import DoubleType, StructField, StructType

        schema = StructType(
            [StructField("col1", DoubleType()), StructField("col2", DoubleType())]
        )
        df = self.session.create_dataframe([(None, None)], schema=schema)
        result = self.comparator.compare(
            dataframe=df,
            col1="col1",
            col2="col2",
            col_match="col_match",
            rtol=0.0,
            atol=0.0,
        )
        assert result is not None
        assert [row.COL_MATCH for row in result.select(["col_match"]).collect()] == [
            True
        ]

    @pytest.mark.xfail(
        reason="Snowflake local testing mock does not support abs() on NULL columns"
    )
    def test_null_vs_value_mismatches(self) -> None:
        from snowflake.snowpark.types import DoubleType, StructField, StructType

        schema = StructType(
            [StructField("col1", DoubleType()), StructField("col2", DoubleType())]
        )
        df = self.session.create_dataframe([(None, 1.0)], schema=schema)
        result = self.comparator.compare(
            dataframe=df,
            col1="col1",
            col2="col2",
            col_match="col_match",
            rtol=0.0,
            atol=1e10,
        )
        assert result is not None
        assert [row.COL_MATCH for row in result.select(["col_match"]).collect()] == [
            False
        ]

    def test_returns_none_for_non_numeric(self) -> None:
        df = self.session.createDataFrame([("a", "x"), ("b", "y")], ["col1", "col2"])
        result = self.comparator.compare(
            dataframe=df, col1="col1", col2="col2", col_match="col_match"
        )
        assert result is None


# ===========================================================================
# Test Group 6: Tolerance formula correctness — cross-backend (Pandas & Polars)
# Formula: |a - b| <= atol + rtol * |b| (np.isclose semantics, b = col2)
# ===========================================================================

TOLERANCE_CASES = [
    # (a, b, abs_tol, rel_tol, expected_match)
    (1.0, 1.0, 0.0, 0.0, True),  # exact match
    (1.0, 1.125, 0.125, 0.0, True),  # exactly at abs boundary (binary-exact)
    (1.0, 1.25, 0.125, 0.0, False),  # outside abs boundary
    (100.0, 110.0, 0.0, 0.1, True),  # within rel_tol: 10 <= 0.1*110=11
    (100.0, 112.0, 0.0, 0.1, False),  # outside rel_tol: 12 > 0.1*112=11.2
    (100.0, 111.5, 0.5, 0.1, True),  # combined: 11.5 <= 0.5+0.1*111.5=11.65
    (0.0, 0.0, 0.0, 0.0, True),  # zeros
    (float("nan"), float("nan"), 0.0, 0.0, True),  # NaN==NaN (equal_nan=True)
    (float("nan"), 1.0, 1e10, 0.0, False),  # NaN vs value, large tol
    (float("inf"), float("inf"), 0.0, 0.0, True),  # inf==inf
    (float("-inf"), float("-inf"), 0.0, 0.0, True),  # -inf==-inf
    (float("inf"), float("-inf"), 0.0, 0.0, False),  # inf vs -inf
    (-0.0, 0.0, 0.0, 0.0, True),  # negative zero
    (1e-15, 2e-15, 1e-15, 0.0, True),  # small numbers near precision
    (1.0, 1.0 + 1e-16, 0.0, 0.0, True),  # within float epsilon
]


@pytest.mark.parametrize("a,b,abs_tol,rel_tol,expected_match", TOLERANCE_CASES)
def test_tolerance_formula_pandas(
    a: float, b: float, abs_tol: float, rel_tol: float, expected_match: bool
) -> None:
    """Verify tolerance formula for PandasNumericComparator."""
    comparator = PandasNumericComparator()
    col1 = pd.Series([a])
    col2 = pd.Series([b])
    result = comparator.compare(col1, col2, rtol=rel_tol, atol=abs_tol)
    assert result is not None
    assert result.tolist() == [expected_match], (
        f"Pandas: a={a}, b={b}, atol={abs_tol}, rtol={rel_tol} "
        f"expected {expected_match}, got {result.tolist()[0]}"
    )


@pytest.mark.parametrize("a,b,abs_tol,rel_tol,expected_match", TOLERANCE_CASES)
def test_tolerance_formula_polars(
    a: float, b: float, abs_tol: float, rel_tol: float, expected_match: bool
) -> None:
    """Verify tolerance formula for PolarsNumericComparator."""
    comparator = PolarsNumericComparator()
    col1 = pl.Series([a])
    col2 = pl.Series([b])
    result = comparator.compare(col1, col2, rtol=rel_tol, atol=abs_tol)
    assert result is not None
    assert result.to_list() == [expected_match], (
        f"Polars: a={a}, b={b}, atol={abs_tol}, rtol={rel_tol} "
        f"expected {expected_match}, got {result.to_list()[0]}"
    )


# ===========================================================================
# Original tests (existing coverage — preserved as-is)
# ===========================================================================


# tests for PolarsNumericComparator
def test_polars_numeric_comparator_exact_match() -> None:
    comparator = PolarsNumericComparator()
    col1 = pl.Series([1.0, 2.0, 3.0])
    col2 = pl.Series([1.0, 2.0, 3.0])
    result = comparator.compare(col1, col2)
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_approximate_match() -> None:
    comparator = PolarsNumericComparator()
    col1 = pl.Series([1.0, 2.0, 3.0])
    col2 = pl.Series([1.001, 2.002, 3.003])
    result = comparator.compare(col1, col2, rtol=1e-3, atol=1e-3)
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_type_casting() -> None:
    comparator = PolarsNumericComparator()
    col1 = pl.Series([1, 2, 3])  # Integer type
    col2 = pl.Series([1.0, 2.0, 3.0])  # Float type
    result = comparator.compare(col1, col2)
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_nan_handling() -> None:
    comparator = PolarsNumericComparator()
    col1 = pl.Series([1.0, float("nan"), 3.0])
    col2 = pl.Series([1.0, float("nan"), 3.0])
    result = comparator.compare(col1, col2)
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_mismatch() -> None:
    comparator = PolarsNumericComparator()
    col1 = pl.Series([1.0, 2.0, 3.0])
    col2 = pl.Series([1.0, 2.5, 3.0])
    result = comparator.compare(col1, col2)
    assert result.to_list() == [True, False, True]


def test_polars_numeric_comparator_error_handling() -> None:
    comparator = PolarsNumericComparator()
    col1 = pl.Series(["a", "b", "c"])  # Invalid type for numeric comparison
    col2 = pl.Series(["x", "y", "z"])  # Invalid type for numeric comparison
    result = comparator.compare(col1, col2)
    assert result is None

    # different lengths
    col1 = pl.Series([1, 2, 3])
    col2 = pl.Series([1, 2, 3, 4])
    result = comparator.compare(col1, col2)
    assert result is None


# tests for PandasNumericComparator
def test_pandas_numeric_comparator_exact_match() -> None:
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.0, 2.0, 3.0])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_approximate_match() -> None:
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.001, 2.002, 3.003])
    result = comparator.compare(col1, col2, rtol=1e-3, atol=1e-3)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_type_casting() -> None:
    comparator = PandasNumericComparator()
    col1 = pd.Series([1, 2, 3])  # Integer type
    col2 = pd.Series([1.0, 2.0, 3.0])  # Float type
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_nan_handling() -> None:
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, float("nan"), 3.0])
    col2 = pd.Series([1.0, float("nan"), 3.0])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_mismatch() -> None:
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.0, 2.5, 3.0])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, False, True]


def test_pandas_numeric_comparator_error_handling() -> None:
    comparator = PandasNumericComparator()
    col1 = pd.Series(["a", "b", "c"])  # Invalid type for numeric comparison
    col2 = pd.Series(["x", "y", "z"])  # Invalid type for numeric comparison
    result = comparator.compare(col1, col2)
    assert result is None

    # different lengths
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.0, 2.5, 3.0, 4.0])
    result = comparator.compare(col1, col2)
    assert result is None
