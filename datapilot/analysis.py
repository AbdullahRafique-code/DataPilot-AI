"""Read-only analysis of tabular data, with bounded JSON-compatible results."""

from datetime import date, datetime, time, timedelta
from fractions import Fraction
from hashlib import blake2s
from math import fsum, isfinite
import operator
import re
from statistics import mean
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


ColumnName = Annotated[str, Field(min_length=1, max_length=256)]
Scalar = bool | int | FiniteFloat | str | None
MAX_PREVIEW_CELLS = 500
MAX_CELL_TEXT_LENGTH = 160
_ISO_DATETIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[T ](?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:\.[0-9]{1,9})?)?"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?)?"
)


class _Arguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class TableFilter(_Arguments):
    column: ColumnName
    operator: Literal["eq", "ne", "lt", "lte", "gt", "gte"]
    value: Scalar = Field(description="A value of the column's type. Use an ISO date or timestamp for dates and null with eq or ne for missing values.")

    @model_validator(mode="after")
    def validate_comparison(self):
        if (self.value is None or isinstance(self.value, bool)) and self.operator not in {"eq", "ne"}:
            raise ValueError("Null and boolean filters support only eq and ne.")
        return self


class TableArgs(_Arguments):
    columns: list[ColumnName] | None = Field(None, min_length=1, max_length=100, description="Columns to return for a non-aggregate query.")
    group_by: ColumnName | None = Field(None, description="An optional column to group before aggregating.")
    column: ColumnName | None = Field(None, description="The target column for aggregation. Omit it to count rows.")
    aggregation: Literal["count", "sum", "mean", "min", "max", "median"] | None = None
    filters: list[TableFilter] = Field(default_factory=list, max_length=10, description="All filters must match and run before aggregation.")
    sort_by: ColumnName | None = Field(None, description="Column to sort by. Use group or value for grouped results and value for a single aggregate.")
    descending: bool = False
    limit: int = Field(20, ge=1, le=100)

    @model_validator(mode="after")
    def validate_query(self):
        if self.aggregation is None and (self.column is not None or self.group_by is not None):
            raise ValueError("A target or grouping column requires an aggregation.")
        if self.aggregation is not None:
            if self.columns is not None:
                raise ValueError("Projection is available for non-aggregate queries.")
            if self.aggregation != "count" and self.column is None:
                raise ValueError("The aggregation requires a target column.")
            sort_keys = {"group", "value", self.group_by} if self.group_by else {"value"}
            if self.sort_by is not None and self.sort_by not in sort_keys:
                raise ValueError("Sort aggregates by value, or by group in a grouped query.")
        if self.columns is not None and len(set(self.columns)) != len(self.columns):
            raise ValueError("Projection columns must be unique.")
        return self


class CorrelationArgs(_Arguments):
    x: ColumnName
    y: ColumnName
    method: Literal["pearson", "spearman"] = "pearson"


class OutlierArgs(_Arguments):
    column: ColumnName


_COMPARISONS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "lte": operator.le,
    "gt": operator.gt,
    "gte": operator.ge,
}

_AGGREGATES = {"mean": mean, "min": min, "max": max}


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        raise ValueError(f"Unknown column {name!r}.")
    column = frame[name]
    if isinstance(column, pd.DataFrame):
        raise ValueError(f"Column name {name!r} is ambiguous.")
    return column


def _infinite(column: pd.Series) -> np.ndarray:
    if is_float_dtype(column.dtype):
        return np.isinf(column.to_numpy(dtype=float, na_value=np.nan))
    if is_object_dtype(column.dtype) or isinstance(column.dtype, pd.CategoricalDtype):
        return np.fromiter(
            (isinstance(value, (float, np.floating)) and np.isinf(value) for value in column),
            dtype=bool,
            count=len(column),
        )
    return np.zeros(len(column), dtype=bool)


def _require_numeric(column: pd.Series) -> None:
    dtype = column.dtype
    if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
        raise ValueError(f"Column {column.name!r} must contain real numbers.")


def _parse_filter_date(value: Scalar, dtype) -> pd.Timestamp:
    if not isinstance(value, str) or not _ISO_DATETIME.fullmatch(value):
        raise ValueError("A date filter requires an ISO date or timestamp string.")
    try:
        timestamp = pd.Timestamp(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid ISO date or timestamp {value!r}.") from exc
    if (getattr(dtype, "tz", None) is None) != (timestamp.tz is None):
        raise ValueError("A date filter must match whether the column uses a timezone.")
    return timestamp


def _filter_rows(frame: pd.DataFrame, condition: TableFilter) -> np.ndarray:
    column = _column(frame, condition.column)
    valid = column.notna().to_numpy() & ~_infinite(column)
    value = condition.value
    if value is None:
        return ~valid if condition.operator == "eq" else valid

    dtype = column.dtype
    matches = np.zeros(len(column), dtype=bool)
    compare = _COMPARISONS[condition.operator]
    if is_datetime64_any_dtype(dtype):
        matches[valid] = compare(column[valid], _parse_filter_date(value, dtype)).to_numpy(dtype=bool)
        return matches

    if is_bool_dtype(dtype):
        expected = (bool,)
    elif is_numeric_dtype(dtype) and not is_complex_dtype(dtype):
        expected = (int, float)
    elif is_string_dtype(dtype) and not is_object_dtype(dtype) and not isinstance(dtype, pd.CategoricalDtype):
        # Pandas uses a dedicated string dtype for some inputs and object for others.
        expected = (str,)
    else:
        kind = infer_dtype(column[valid].astype(object), skipna=True)
        expected = {
            "boolean": (bool,), "string": (str,), "integer": (int, float),
            "floating": (int, float), "mixed-integer-float": (int, float),
            "empty": (bool, int, float, str),
        }.get(kind, ())
    if type(value) not in expected:
        raise ValueError(f"Filter value {value!r} does not match the type of column {condition.column!r}.")
    # Unwrap categoricals so range comparisons use the values' order.
    comparable = column[valid]
    if isinstance(dtype, pd.CategoricalDtype):
        comparable = comparable.astype(object)
    matches[valid] = compare(comparable, value).to_numpy(dtype=bool)
    return matches


def _json_cell(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.datetime64):
        return _json_cell(pd.Timestamp(value))
    if isinstance(value, np.timedelta64):
        return _json_cell(pd.Timedelta(value))
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if isfinite(number) else None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (date, datetime, time, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return pd.Timedelta(value).isoformat()
    raise ValueError(f"Unsupported table cell type {type(value).__name__!r}.")


def _sort_rows(frame: pd.DataFrame, name: str, descending: bool) -> pd.DataFrame:
    _column(frame, name)
    try:
        return frame.sort_values(
            name, ascending=not descending, kind="stable", na_position="last",
            key=lambda values: values.mask(_infinite(values)),
        )
    except TypeError as exc:
        raise ValueError(f"Column {name!r} contains values that cannot be sorted together.") from exc


def _aggregate(column: pd.Series | None, aggregation: str, row_count: int):
    if column is None:
        return row_count
    if aggregation == "count":
        return int(column.count())
    values = column.dropna().tolist()
    if not values:
        return None
    if aggregation == "sum":
        if is_integer_dtype(column.dtype):
            return sum(values)
        try:
            return fsum(values)
        except OverflowError:
            exact_sum = sum(map(Fraction, values))
            try:
                return float(exact_sum)
            except OverflowError:
                return -np.inf if exact_sum < 0 else np.inf
    if aggregation == "median":
        values.sort()
        middle = len(values) // 2
        return values[middle] if len(values) % 2 else mean(values[middle - 1:middle + 1])
    return _AGGREGATES[aggregation](values)


def _render_rows(columns, records, warnings: list[str]) -> list[dict]:
    rows = []
    shortened = 0
    for record in records:
        row = {}
        for name, value in zip(columns, record):
            cell = _json_cell(value)
            if isinstance(cell, str) and len(cell) > MAX_CELL_TEXT_LENGTH:
                suffix = "…" + blake2s(cell.encode("utf-8", errors="surrogatepass"), digest_size=4).hexdigest()
                cell = cell[:MAX_CELL_TEXT_LENGTH - len(suffix)] + suffix
                shortened += 1
            row[name] = cell
        rows.append(row)
    if shortened:
        warnings.append(f"Shortened {shortened} text cell(s) to {MAX_CELL_TEXT_LENGTH} characters.")
    return rows


def query_table(df: pd.DataFrame, args: TableArgs | dict) -> tuple[dict, list[str]]:
    """Return a filtered row preview or finite-value aggregates."""
    args = TableArgs.model_validate(args)
    warnings = []
    mask = np.ones(len(df), dtype=bool)
    for condition in args.filters:
        mask &= _filter_rows(df, condition)
    frame = df[mask] if args.filters else df
    data = {"rows_matched": len(frame)}

    if args.aggregation is None:
        if args.sort_by is not None:
            frame = _sort_rows(frame, args.sort_by, args.descending)
        if args.columns is not None:
            for name in args.columns:
                _column(frame, name)
            frame = frame[args.columns]
        if not frame.columns.is_unique or any(not isinstance(name, str) for name in frame.columns):
            raise ValueError("Table output requires unique string column names.")
        cell_limit = max(1, MAX_PREVIEW_CELLS // max(1, len(frame.columns)))
        preview = frame.head(min(args.limit, cell_limit))
        for name, column in preview.items():
            count = int(_infinite(column).sum())
            if count:
                warnings.append(f"Column {name!r}: returned {count} infinite value(s) as null.")
        records = preview.itertuples(index=False, name=None) if len(preview.columns) else [()] * len(preview)
        columns = list(preview.columns)
        total_rows = len(frame)
    else:
        target = None
        if args.column is not None:
            target = _column(frame, args.column)
            if args.aggregation != "count":
                _require_numeric(target)
            infinite = _infinite(target)
            missing_count = int(target.isna().sum())
            infinite_count = int(infinite.sum())
            if missing_count or infinite_count:
                warnings.append(f"Column {args.column!r}: omitted {missing_count} missing and {infinite_count} infinite value(s).")
            target = target.mask(infinite)
        data.update(aggregation=args.aggregation, column=args.column, group_by=args.group_by)
        if args.group_by is None:
            value = _aggregate(target, args.aggregation, len(frame))
            result = pd.DataFrame({"value": [value]}, dtype=object)
        else:
            groups = _column(frame, args.group_by)
            infinite = _infinite(groups)
            if infinite.any():
                warnings.append(f"Column {args.group_by!r}: grouped {int(infinite.sum())} infinite value(s) with missing values.")
            groups = groups.mask(infinite)
            # Categorical grouping can omit its missing bucket from GroupBy.indices.
            if isinstance(groups.dtype, pd.CategoricalDtype):
                groups = groups.astype(object)
            group_positions = frame.groupby(groups, sort=False, observed=True, dropna=False).indices
            rows = []
            for group, positions in group_positions.items():
                values = target.iloc[positions] if target is not None else None
                rows.append((group, _aggregate(values, args.aggregation, len(positions))))
            result = pd.DataFrame(rows, columns=["group", "value"], dtype=object)
        for value in result["value"]:
            if isinstance(value, (float, np.floating)) and not isfinite(value):
                warnings.append("One or more aggregate results exceeded the finite floating-point range and are shown as null.")
                break
        if args.sort_by is not None:
            sort_key = "value" if args.sort_by == "value" else "group"
            result = _sort_rows(result, sort_key, args.descending)
        total_rows = len(result)
        columns = list(result.columns)
        records = result.head(args.limit).itertuples(index=False, name=None)

    rows = _render_rows(columns, records, warnings)
    if len(rows) < total_rows:
        warnings.append(f"Showing {len(rows)} of {total_rows} rows.")
    data.update(
        columns=columns,
        rows=rows,
        total_rows=total_rows,
        truncated=len(rows) < total_rows,
    )
    return data, warnings


def _numeric_array(df: pd.DataFrame, name: str) -> tuple[np.ndarray, int]:
    column = _column(df, name)
    _require_numeric(column)
    if is_integer_dtype(column.dtype):
        smallest = column.min()
        # Shift large integers before conversion so adjacent values stay distinct.
        if pd.notna(smallest) and abs(int(smallest)) > 2**53:
            offset = int(smallest)
            values = np.fromiter(
                (int(value) - offset if pd.notna(value) else np.nan for value in column),
                dtype=float, count=len(column),
            )
            return values, offset
    return column.to_numpy(dtype=float, na_value=np.nan), 0


def _unit_centered(values: np.ndarray) -> np.ndarray | None:
    scale = np.abs(values).max()
    if scale == 0:
        return None
    scaled = values / scale
    centered = scaled - scaled.mean()
    norm = np.linalg.norm(centered)
    return None if norm == 0 else centered / norm


def correlation(df: pd.DataFrame, args: CorrelationArgs | dict) -> tuple[dict, list[str]]:
    """Compute Pearson or rank-based Spearman correlation on finite row pairs."""
    args = CorrelationArgs.model_validate(args)
    x, _ = _numeric_array(df, args.x)
    y, _ = _numeric_array(df, args.y)
    valid = np.isfinite(x) & np.isfinite(y)
    count = int(valid.sum())
    excluded = len(df) - count
    data = {"x": args.x, "y": args.y, "method": args.method, "count": count,
            "excluded_count": excluded, "coefficient": None}
    warnings = []
    if excluded:
        warnings.append(f"Excluded {excluded} pair(s) with missing or non-finite values.")
    if count < 2:
        warnings.append("Correlation needs at least two finite pairs.")
        return data, warnings

    x, y = x[valid], y[valid]
    if args.method == "spearman":
        x = pd.Series(x).rank(method="average").to_numpy()
        y = pd.Series(y).rank(method="average").to_numpy()
    x_unit, y_unit = _unit_centered(x), _unit_centered(y)
    if x_unit is None or y_unit is None:
        warnings.append("Correlation is undefined when either column is constant among the finite pairs.")
    else:
        data["coefficient"] = float(np.clip(np.dot(x_unit, y_unit), -1, 1))
    return data, warnings


def detect_outliers(df: pd.DataFrame, args: OutlierArgs | dict) -> tuple[dict, list[str]]:
    """Count values strictly outside the 1.5 IQR fences using linear quartiles."""
    args = OutlierArgs.model_validate(args)
    values, offset = _numeric_array(df, args.column)
    values = values[np.isfinite(values)]
    excluded = len(df) - len(values)
    data = {"column": args.column, "method": "iqr", "count": 0, "valid_count": len(values),
            "excluded_count": excluded, "q1": None, "q3": None, "iqr": None,
            "lower_fence": None, "upper_fence": None}
    warnings = []
    if excluded:
        warnings.append(f"Excluded {excluded} missing or non-finite value(s).")
    if len(values) == 0:
        warnings.append("Outlier detection needs at least one finite value.")
        return data, warnings

    magnitude = float(np.abs(values).max())
    scale = magnitude if magnitude > np.finfo(float).max / 8 else 1.0
    scaled_values = values / scale
    q1, q3 = map(float, np.quantile(scaled_values, [0.25, 0.75], method="linear"))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    data["count"] = int(((scaled_values < lower_fence) | (scaled_values > upper_fence)).sum())
    data["iqr"] = _json_cell(iqr * scale)
    for key, value in (("q1", q1), ("q3", q3), ("lower_fence", lower_fence), ("upper_fence", upper_fence)):
        restored = value * scale
        data[key] = _json_cell((int(restored) if offset and restored.is_integer() else restored) + offset)
    if any(data[key] is None for key in ("iqr", "lower_fence", "upper_fence")):
        warnings.append("One or more IQR statistics exceeded the finite floating-point range and are shown as null.")
    return data, warnings
