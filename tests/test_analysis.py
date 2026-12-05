import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from datapilot.analysis import (
    CorrelationArgs,
    MAX_CELL_TEXT_LENGTH,
    MAX_PREVIEW_CELLS,
    OutlierArgs,
    TableArgs,
    correlation,
    detect_outliers,
    query_table,
)


def test_table_projects_and_filters_before_applying_a_sorted_limit():
    frame = pd.DataFrame({"name": ["first", "second", "third", "fourth"],
                          "score": [3, 1, 4, 8], "active": [True, False, True, False]})
    data, warnings = query_table(frame, {
        "columns": ["name"], "limit": 1, "sort_by": "score", "descending": True,
        "filters": [{"column": "active", "operator": "eq", "value": True},
                    {"column": "score", "operator": "gte", "value": 2}],
    })
    assert data == {"columns": ["name"], "rows": [{"name": "third"}],
                    "rows_matched": 2, "total_rows": 2, "truncated": True}
    assert warnings == ["Showing 1 of 2 rows."]


@pytest.mark.parametrize(("aggregation", "expected"), [
    ("count", 4), ("sum", 15), ("mean", 3.75), ("min", 1), ("max", 8), ("median", 3),
])
def test_table_aggregates_only_finite_nonmissing_numeric_values(aggregation, expected):
    frame = pd.DataFrame({"score": [1, 2, 4, 8, np.inf, -np.inf, np.nan]})
    data, warnings = query_table(frame, TableArgs(column="score", aggregation=aggregation))
    assert data["rows"] == [{"value": expected}]
    assert data["rows_matched"] == 7
    assert len(warnings) == 1
    assert "1 missing and 2 infinite" in warnings[0]
    json.dumps(data, allow_nan=False)


def test_table_groups_and_counts_rows_including_missing_keys():
    frame = pd.DataFrame({"group_name": pd.Categorical(["a", "b", "a", None], categories=["a", "b", "c"]),
                          "score": [9, 4, np.nan, 5]})
    data, warnings = query_table(frame, {
        "aggregation": "count", "group_by": "group_name", "sort_by": "value", "descending": True,
    })
    assert data["rows"] == [{"group": "a", "value": 2}, {"group": "b", "value": 1},
                            {"group": None, "value": 1}]
    assert data["group_by"] == "group_name"
    assert data["rows_matched"] == 4
    assert data["total_rows"] == 3
    assert warnings == []


def test_table_groups_numeric_aggregates_after_filters():
    frame = pd.DataFrame({"team": ["a", "a", "b", "b"], "score": [3, 7, 5, 100], "keep": [True, True, True, False]})
    data, _ = query_table(frame, {
        "group_by": "team", "column": "score", "aggregation": "sum", "sort_by": "value", "descending": True,
        "filters": [{"column": "keep", "operator": "eq", "value": True}], "limit": 1,
    })
    assert data["rows"] == [{"group": "a", "value": 10}]
    assert data["rows_matched"] == 3
    assert data["total_rows"] == 2
    assert data["truncated"] is True


def test_table_counts_optional_text_column_and_matches_explicit_nulls():
    frame = pd.DataFrame({"text": ["a", None, "b"], "score": [1.0, np.inf, np.nan]})
    comparison = {"column": "score", "operator": "eq", "value": None}
    preview, warnings = query_table(frame, {"filters": [comparison]})
    assert preview["rows"] == [{"text": None, "score": None}, {"text": "b", "score": None}]
    assert warnings
    assert query_table(frame, {"aggregation": "count", "column": "text"})[0]["rows"] == [{"value": 2}]
    assert query_table(frame, {"filters": [{**comparison, "operator": "ne"}]})[0]["rows"] == [
        {"text": "a", "score": 1.0},
    ]


def test_table_does_not_round_large_integers_and_serializes_dates():
    frame = pd.DataFrame({"amount": [2**62, 2**62], "day": pd.to_datetime(["2024-01-01", None])})
    data, _ = query_table(frame, {"aggregation": "sum", "column": "amount"})
    assert data["rows"] == [{"value": 2**63}]
    rows, _ = query_table(frame, {})
    assert rows["rows"] == [{"amount": 2**62, "day": "2024-01-01T00:00:00"},
                            {"amount": 2**62, "day": None}]
    json.dumps(rows, allow_nan=False)


def test_table_aggregates_nullable_integers_exactly():
    frame = pd.DataFrame({"amount": pd.Series([2**62, 2**62 + 1, None], dtype="Int64")})
    summed, warnings = query_table(frame, {"aggregation": "sum", "column": "amount"})
    largest, _ = query_table(frame, {"aggregation": "max", "column": "amount"})
    assert summed["rows"] == [{"value": 2**63 + 1}]
    assert largest["rows"] == [{"value": 2**62 + 1}]
    assert warnings


def test_table_filters_timestamps_with_iso_dates_and_timestamps():
    frame = pd.DataFrame({"event": ["a", "b", "c", "unknown"],
                          "date": pd.to_datetime(["2024-01-01 10:00", "2024-01-02 09:00", "2024-01-02 11:00", None])})
    data, _ = query_table(frame, {"columns": ["event"], "filters": [
        {"column": "date", "operator": "gte", "value": "2024-01-02"},
        {"column": "date", "operator": "lte", "value": "2024-01-02T09:00:00"},
    ]})
    assert data["rows"] == [{"event": "b"}]


@pytest.mark.parametrize("date", ["Jan 2 2024", "2024-02-30", "2024-1-02", "2024-01-02T14:60", 20240102])
def test_table_rejects_invalid_iso_date_filters(date):
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"])})
    with pytest.raises(ValueError, match="ISO date"):
        query_table(frame, {"filters": [{"column": "date", "operator": "eq", "value": date}]})


def test_table_limits_preview_cells_and_warns_about_truncation():
    frame = pd.DataFrame({str(i): ["x" * (MAX_CELL_TEXT_LENGTH + 1)] * 100 for i in range(50)})
    data, warnings = query_table(frame, {"limit": 100})
    assert len(data["rows"]) * len(data["columns"]) <= MAX_PREVIEW_CELLS
    assert data["truncated"] is True
    assert data["total_rows"] == 100
    assert all(len(value) == MAX_CELL_TEXT_LENGTH for row in data["rows"] for value in row.values())
    assert any("Shortened" in warning for warning in warnings)
    assert any("of 100 rows" in warning for warning in warnings)


@pytest.mark.parametrize("args", [
    {"unknown": True}, {"limit": True}, {"limit": 0}, {"limit": 101},
    {"columns": ["score", "score"]}, {"columns": ["score"], "aggregation": "count"},
    {"aggregation": "mean"}, {"aggregation": "count", "sort_by": "invalid"},
    {"group_by": "score"}, {"columns": ["unknown"]}, {"sort_by": "unknown"},
    {"aggregation": "sum", "column": "enabled"},
    {"filters": [{"column": "score", "operator": "eq", "value": True}]},
    {"filters": [{"column": "score", "operator": "eq", "value": "1"}]},
    {"filters": [{"column": "score", "operator": "eq", "value": float("inf")}]},
    {"filters": [{"column": "score", "operator": "gt", "value": None}]},
    {"filters": [{"column": "score", "operator": "eq", "value": 1, "x": 0}]},
])
def test_table_rejects_invalid_argument_shapes_columns_and_filter_types(args):
    frame = pd.DataFrame({"score": [1.0], "enabled": [True]})
    with pytest.raises(ValueError):
        query_table(frame, args)


def test_table_rejects_duplicate_column_names_when_referenced():
    frame = pd.DataFrame([[1, 2]], columns=["score", "score"])
    with pytest.raises(ValueError, match="ambiguous"):
        query_table(frame, {"columns": ["score"]})


def test_analysis_returns_consistent_empty_results():
    frame = pd.DataFrame({"x": pd.Series(dtype="float64"), "y": pd.Series(dtype="float64")})
    assert query_table(frame, {})[0]["rows"] == []
    assert query_table(frame, {"aggregation": "count"})[0]["rows"] == [{"value": 0}]
    assert query_table(frame, {"aggregation": "sum", "column": "x"})[0]["rows"] == [{"value": None}]
    assert query_table(frame, {"aggregation": "count", "group_by": "x"})[0]["rows"] == []
    stats, warnings = correlation(frame, {"x": "x", "y": "y"})
    assert stats["coefficient"] is None and stats["count"] == 0 and warnings
    outliers, warnings = detect_outliers(frame, {"column": "x"})
    assert outliers["count"] == 0 and outliers["q1"] is None and warnings


def test_pearson_correlation_uses_only_complete_finite_pairs():
    frame = pd.DataFrame({"x": pd.Series([1, 2, None, 4, 5], dtype="Float64"),
                          "y": [3, 6, 9, -np.inf, 15]})
    data, warnings = correlation(frame, CorrelationArgs(x="x", y="y"))
    assert data["count"] == 3
    assert data["excluded_count"] == 2
    assert data["coefficient"] == pytest.approx(1.0)
    assert warnings
    json.dumps(data, allow_nan=False)


def test_spearman_uses_average_tie_ranks():
    frame = pd.DataFrame({"x": [1, 1, 2, 3], "y": [4, 3, 2, 1]})
    data, warnings = correlation(frame, {"x": "x", "y": "y", "method": "spearman"})
    assert data["coefficient"] == pytest.approx(-0.9486832980505138)
    assert warnings == []


def test_constant_correlation_returns_null_and_a_warning():
    frame = pd.DataFrame({"x": [2, 2, 2], "y": [3, 6, 9]})
    data, warnings = correlation(frame, {"x": "x", "y": "y"})
    assert data["coefficient"] is None and data["count"] == 3
    assert "constant" in warnings[0]


def test_iqr_reports_quartiles_and_fences_and_omits_raw_outliers():
    frame = pd.DataFrame({"x": [1.0, 2, 3, 4, 100, np.nan, np.inf]})
    data, warnings = detect_outliers(frame, OutlierArgs(column="x"))
    assert data == {"column": "x", "method": "iqr", "count": 1, "valid_count": 5,
                    "excluded_count": 2, "q1": 2.0, "q3": 4.0, "iqr": 2.0,
                    "lower_fence": -1.0, "upper_fence": 7.0}
    assert warnings
    json.dumps(data, allow_nan=False)


def test_iqr_fences_are_exclusive_and_zero_spread_is_valid():
    frame = pd.DataFrame({"fence": [1, 2, 3, 4, 7], "constant": [1, 1, 1, 1, 5]})
    assert detect_outliers(frame, {"column": "fence"})[0]["count"] == 0
    assert detect_outliers(frame, {"column": "constant"})[0]["count"] == 1


def test_statistics_handle_extreme_floats_without_emitting_nonfinite_json():
    frame = pd.DataFrame({"x": [-1e308, -1e308, 1e308, 1e308], "y": [-2, -1, 1, 2]})
    corr, _ = correlation(frame, {"x": "x", "y": "y"})
    assert corr["coefficient"] == pytest.approx(0.9486832980505138)
    outliers, warnings = detect_outliers(frame, {"column": "x"})
    assert outliers["count"] == 0 and outliers["iqr"] is None
    assert warnings
    json.dumps([corr, outliers], allow_nan=False)


def test_table_handles_float_sum_overflow_and_cancellation():
    frame = pd.DataFrame({"overflow": [1e308, 1e308, 0.0], "cancellation": [1e308, 1e308, -1e308]})
    overflow, warnings = query_table(frame, {"aggregation": "sum", "column": "overflow"})
    cancellation, _ = query_table(frame, {"aggregation": "sum", "column": "cancellation"})
    assert overflow["rows"] == [{"value": None}]
    assert warnings
    assert cancellation["rows"] == [{"value": 1e308}]


def test_statistics_preserve_small_differences_between_large_nullable_integers():
    base = 2**62
    frame = pd.DataFrame({"x": pd.Series([base + step for step in [1, 2, 3, 4, 100]], dtype="Int64"),
                          "y": [1, 2, 3, 4, 100]})
    stats, _ = correlation(frame, {"x": "x", "y": "y"})
    outliers, _ = detect_outliers(frame, {"column": "x"})
    assert stats["coefficient"] == pytest.approx(1.0)
    assert outliers["count"] == 1
    assert outliers["q1"] == base + 2
    assert outliers["q3"] == base + 4


@pytest.mark.parametrize(("function", "args"), [
    (correlation, {"x": "x", "y": "missing"}),
    (correlation, {"x": "x", "y": "x", "method": "kendall"}),
    (correlation, {"x": "boolean", "y": "x"}),
    (detect_outliers, {"column": "text"}),
    (detect_outliers, {"column": "x", "method": "zscore"}),
])
def test_statistical_tools_validate_columns_and_arguments(function, args):
    frame = pd.DataFrame({"x": [1, 2], "boolean": [True, False], "text": ["1", "2"]})
    with pytest.raises(ValueError):
        function(frame, args)


def test_analysis_operations_preserve_the_frame_index_values_and_types():
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [np.inf, 3, 4], "group": ["b", "b", "a"]}, index=[9, 1, 9])
    original = frame.copy(deep=True)
    query_table(frame, {"sort_by": "y", "filters": [{"column": "x", "operator": "gt", "value": 1}]})
    query_table(frame, {"aggregation": "mean", "column": "y", "group_by": "group"})
    correlation(frame, {"x": "x", "y": "y"})
    detect_outliers(frame, {"column": "x"})
    assert_frame_equal(frame, original)
