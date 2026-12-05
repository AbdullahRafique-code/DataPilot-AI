"""Compute bounded chart data from a DataFrame and render it with Plotly."""

from bisect import bisect_left, bisect_right
from datetime import date, time, timedelta
from hashlib import blake2s
from math import ceil, isfinite, sqrt
from statistics import mean
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)
import plotly.graph_objects as go
from pydantic import BaseModel, ConfigDict, Field


MAX_POINTS = 500
MAX_GROUPS = 30
MAX_BINS = 20
MAX_LABEL_LENGTH = 120


class ChartArgs(BaseModel):
    """Choose a supported chart and refer to columns by their exact names."""

    model_config = ConfigDict(strict=True, extra="forbid")

    kind: Literal["bar", "line", "scatter", "histogram", "box"]
    x: str = Field(
        min_length=1, max_length=256,
        description="Group column for bar and grouped box charts. Numeric or datetime for line and scatter. "
                    "Numeric for a histogram or a single box.",
    )
    y: str | None = Field(
        default=None, min_length=1, max_length=256,
        description="Numeric column required for line and scatter. Optional for bar means and grouped boxes. "
                    "Omit for histograms.",
    )


def _column(df, name):
    if name not in df.columns:
        raise ValueError(f"Unknown chart column: {name!r}.")
    column = df[name]
    if not isinstance(column, pd.Series):
        raise ValueError(f"Chart column {name!r} is ambiguous.")
    return column


def _numbers(column):
    dtype = column.dtype
    if is_numeric_dtype(dtype) and not (is_bool_dtype(dtype) or is_complex_dtype(dtype)):
        return column.to_numpy(dtype=float, na_value=np.nan).tolist()
    if column.isna().all():
        return [None] * len(column)
    raise ValueError(f"Chart column {column.name!r} must be numeric.")


def _category(value):
    # Check NaT separately because it is a datetime subclass.
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, date, time, timedelta)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    raise ValueError("Grouping columns must contain text, numbers, booleans, or date/time values.")


def _display_value(value):
    if isinstance(value, (date, time, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return pd.Timedelta(value).isoformat()
    if type(value) is int and value.bit_length() > 53:
        # Plotly renders numbers in JavaScript, where larger integers may round.
        value = str(value)
    if isinstance(value, str) and len(value) > MAX_LABEL_LENGTH:
        digest = blake2s(value.encode("utf-8", errors="surrogatepass"), digest_size=4).hexdigest()
        return f"{value[:MAX_LABEL_LENGTH - 9]}…{digest}"
    return value


def _groups(rows):
    groups = {}
    for x, y in rows:
        # Python compares True and False equal to the numbers 1 and 0.
        groups.setdefault((isinstance(x, bool), x), []).append(y)
    # Python's stable sort preserves first appearance when row counts tie.
    return sorted(((x, ys) for (_, x), ys in groups.items()),
                  key=lambda group: len(group[1]), reverse=True)


def _histogram(values):
    low, high = min(values), max(values)
    if low == high:
        return [{"lower": low, "upper": high, "count": len(values)}]

    # A weighted interpolation keeps the edges finite even if high - low overflows.
    fractions = np.linspace(0, 1, min(MAX_BINS, ceil(sqrt(len(values)))) + 1)
    edges = np.unique(np.clip((1 - fractions) * low + fractions * high, low, high))
    indices = np.minimum(np.searchsorted(edges, values, side="right") - 1, len(edges) - 2)
    counts = np.bincount(indices, minlength=len(edges) - 1).tolist()
    return [
        {"lower": float(left), "upper": float(right), "count": count}
        for left, right, count in zip(edges[:-1], edges[1:], counts)
    ]


def _box(label, values):
    ordered = sorted(values)

    def quartile(fraction):
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        weight = position - lower
        return (1 - weight) * ordered[lower] + weight * ordered[ceil(position)]

    q1, median, q3 = (quartile(fraction) for fraction in (0.25, 0.5, 0.75))
    distance = 1.5 * (q3 - q1)
    lower = min(q1, ordered[bisect_left(ordered, q1 - distance)])
    upper = max(q3, ordered[bisect_right(ordered, q3 + distance) - 1])
    return {"label": label, "count": len(ordered), "q1": q1, "median": median,
            "q3": q3, "lower_fence": lower, "upper_fence": upper}


def make_chart(df: pd.DataFrame, args: ChartArgs) -> tuple[dict, list[str]]:
    """Summarize complete rows and return JSON-compatible data and warnings.

    Bar charts show counts or arithmetic means. Bar and grouped box charts rank
    groups by size, breaking ties by first appearance. Lines sort by x before
    sampling and scatter plots sample in input order. Sampling evenly spaces
    row positions and keeps both endpoints. Histograms use equal-width bins
    with the uppermost edge included. Box whiskers reach the outermost observed
    values within 1.5 interquartile ranges, or stop at the quartile if the box
    already extends farther. Individual outlier points are omitted.
    """
    kind, x_name, y_name = args.kind, args.x, args.y
    if kind in {"line", "scatter"} and y_name is None:
        raise ValueError(f"A {kind} chart requires a y column.")
    if kind == "histogram" and y_name is not None:
        raise ValueError("A histogram accepts only an x column.")

    x_column = _column(df, x_name)
    y_column = _column(df, y_name) if y_name is not None else None
    numeric_x = kind in {"line", "scatter", "histogram"} or (kind == "box" and y_name is None)
    if kind in {"line", "scatter"} and is_datetime64_any_dtype(x_column.dtype):
        numeric_x = False

    xs = _numbers(x_column) if numeric_x else [_category(value) for value in x_column]
    ys = _numbers(y_column) if y_column is not None else [None] * len(df)
    rows = [(x, y) for x, y in zip(xs, ys)
            if x is not None and (not isinstance(x, float) or isfinite(x))
            and (y_name is None or (y is not None and isfinite(y)))]

    field = {"histogram": "bins", "box": "boxes"}.get(kind, "points")
    data = {"kind": kind, "x": x_name, "y": y_name, "input_rows": len(df),
            "valid_rows": len(rows), field: []}
    warnings = []
    if len(rows) < len(df):
        omitted = len(df) - len(rows)
        noun = "row" if omitted == 1 else "rows"
        warnings.append(f"Omitted {omitted} {noun} with missing or non-finite values.")
    if not rows:
        warnings.append("No valid rows to plot.")
        return data, warnings

    if kind in {"line", "scatter"}:
        if kind == "line":
            rows.sort(key=lambda row: row[0])
        if len(rows) > MAX_POINTS:
            positions = np.linspace(0, len(rows) - 1, MAX_POINTS, dtype=int)
            rows = [rows[position] for position in positions]
            warnings.append(f"Showing {MAX_POINTS} evenly spaced points from {data['valid_rows']} rows.")
        data[field] = [{"x": _display_value(x), "y": y} for x, y in rows]
    elif kind == "histogram":
        data[field] = _histogram([x for x, _ in rows])
    elif kind == "box" and y_name is None:
        data[field] = [_box(x_name, [x for x, _ in rows])]
    else:
        groups = _groups(rows)
        if len(groups) > MAX_GROUPS:
            warnings.append(f"Showing the {MAX_GROUPS} largest of {len(groups)} groups by row count.")
        visible = groups[:MAX_GROUPS]
        if any(isinstance(label, str) and len(label) > MAX_LABEL_LENGTH for label, _ in visible):
            warnings.append("Shortened long group labels.")
        if kind == "bar":
            data[field] = [
                {"x": _display_value(label), "y": len(values) if y_name is None else mean(values),
                 "count": len(values)}
                for label, values in visible
            ]
        else:
            data[field] = [_box(_display_value(label), values) for label, values in visible]
    return data, warnings


def build_figure(data: dict) -> go.Figure:
    """Render only the values and statistics computed by make_chart."""
    kind, x_name, y_name = data["kind"], data["x"], data["y"]
    figure = go.Figure()
    if kind == "histogram":
        bins = data["bins"]
        figure.add_bar(
            x=[item["lower"] / 2 + item["upper"] / 2 for item in bins],
            y=[item["count"] for item in bins],
            width=[(item["upper"] - item["lower"]) or max(1, abs(item["lower"]) * 0.01)
                   for item in bins],
            customdata=[[item["lower"], item["upper"]] for item in bins],
            hovertemplate="Range %{customdata[0]} to %{customdata[1]}<br>Count %{y}<extra></extra>",
        )
        figure.update_layout(xaxis_title=x_name, yaxis_title="Count", bargap=0)
    elif kind == "box":
        boxes = data["boxes"]
        figure.add_box(
            x=[box["label"] for box in boxes],
            q1=[box["q1"] for box in boxes],
            median=[box["median"] for box in boxes],
            q3=[box["q3"] for box in boxes],
            lowerfence=[box["lower_fence"] for box in boxes],
            upperfence=[box["upper_fence"] for box in boxes],
            orientation="v", boxpoints=False,
        )
        figure.update_xaxes(type="category", title_text=x_name if y_name is not None else None)
        figure.update_yaxes(title_text=y_name if y_name is not None else x_name)
    elif kind in {"bar", "line", "scatter"}:
        points = data["points"]
        xs, ys = [point["x"] for point in points], [point["y"] for point in points]
        if kind == "bar":
            figure.add_bar(x=xs, y=ys)
            figure.update_xaxes(type="category")
            y_title = f"Mean of {y_name}" if y_name is not None else "Count"
        else:
            figure.add_scatter(x=xs, y=ys, mode="lines+markers" if kind == "line" else "markers")
            y_title = y_name
        figure.update_layout(xaxis_title=x_name, yaxis_title=y_title)
    else:
        raise ValueError(f"Unsupported chart kind: {kind!r}.")
    return figure
