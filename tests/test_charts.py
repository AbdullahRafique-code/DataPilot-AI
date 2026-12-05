import json

import pandas as pd
import pytest
from pydantic import ValidationError

from datapilot.charts import MAX_GROUPS, MAX_POINTS, ChartArgs, build_figure, make_chart


def chart(frame, **arguments):
    data, warnings = make_chart(frame, ChartArgs.model_validate(arguments))
    # The same data must work in the tool response and in the chart renderer.
    data = json.loads(json.dumps(data, allow_nan=False))
    return data, warnings, build_figure(data)


def test_bar_counts_groups_and_uses_first_occurrence_to_break_ties():
    frame = pd.DataFrame({"group": ["b", "c", "a", "a", "b", None]})
    data, warnings, figure = chart(frame, kind="bar", x="group")

    assert data["points"] == [
        {"x": "b", "y": 2, "count": 2},
        {"x": "a", "y": 2, "count": 2},
        {"x": "c", "y": 1, "count": 1},
    ]
    assert data["input_rows"] == 6
    assert data["valid_rows"] == 5
    assert warnings == ["Omitted 1 row with missing or non-finite values."]
    assert list(figure.data[0].x) == ["b", "a", "c"]
    assert figure.layout.yaxis.title.text == "Count"


def test_bar_uses_group_means_and_excludes_nonfinite_values():
    frame = pd.DataFrame({"group": ["a", "b", "a", "b"], "value": [2, 8, 6, float("inf")]})
    data, warnings, figure = chart(frame, kind="bar", x="group", y="value")

    assert data["points"] == [{"x": "a", "y": 4, "count": 2}, {"x": "b", "y": 8, "count": 1}]
    assert warnings
    assert list(figure.data[0].y) == [4, 8]
    assert figure.layout.yaxis.title.text == "Mean of value"


def test_bar_bounds_group_count_and_label_size():
    labels = ["a" * 300 + str(index) for index in range(MAX_GROUPS + 1)]
    frame = pd.DataFrame({"group": labels})
    data, warnings, _ = chart(frame, kind="bar", x="group")

    visible = [point["x"] for point in data["points"]]
    assert len(visible) == len(set(visible)) == MAX_GROUPS
    assert max(map(len, visible)) < 300
    assert len(warnings) == 2


def test_bar_keeps_boolean_and_numeric_groups_distinct():
    frame = pd.DataFrame({"group": pd.Series([True, 1, 1], dtype=object)})
    data, _, _ = chart(frame, kind="bar", x="group")

    assert data["points"][0]["y"] == 2
    assert data["points"][1]["x"] is True
    assert data["points"][1]["y"] == 1


def test_line_sorts_datetime_x_and_drops_missing_pairs():
    frame = pd.DataFrame({"day": pd.to_datetime(["2026-05-03", "2026-05-01", None]),
                          "value": [3, 1, 2]})
    data, warnings, figure = chart(frame, kind="line", x="day", y="value")

    assert data["points"] == [
        {"x": "2026-05-01T00:00:00", "y": 1},
        {"x": "2026-05-03T00:00:00", "y": 3},
    ]
    assert warnings
    assert figure.data[0].mode == "lines+markers"


def test_scatter_samples_deterministically_and_keeps_source_order():
    size = MAX_POINTS + 50
    frame = pd.DataFrame({"x": range(size - 1, -1, -1), "y": range(size)})
    data, warnings, figure = chart(frame, kind="scatter", x="x", y="y")
    repeated, _ = make_chart(frame, ChartArgs(kind="scatter", x="x", y="y"))

    assert data == repeated
    assert len(data["points"]) == MAX_POINTS
    assert data["points"][0] == {"x": size - 1, "y": 0}
    assert data["points"][-1] == {"x": 0, "y": size - 1}
    assert warnings
    assert figure.data[0].mode == "markers"


@pytest.mark.parametrize("values", [[0, 1, 2, 3, 4], [4, 4, 4], [-1.7e308, 1.7e308]])
def test_histogram_precomputes_bins_covering_every_value(values):
    data, warnings, figure = chart(pd.DataFrame({"value": values}), kind="histogram", x="value")

    assert not warnings
    assert data["bins"][0]["lower"] == min(values)
    assert data["bins"][-1]["upper"] == max(values)
    assert sum(item["count"] for item in data["bins"]) == len(values)
    assert list(figure.data[0].y) == [item["count"] for item in data["bins"]]


def test_histogram_assigns_internal_edges_to_the_bin_on_the_right():
    data, _, _ = chart(pd.DataFrame({"value": [0, 2, 4, 4]}), kind="histogram", x="value")

    assert data["bins"] == [{"lower": 0, "upper": 2, "count": 1},
                           {"lower": 2, "upper": 4, "count": 3}]


def test_grouped_box_precomputes_quartiles_and_whiskers():
    frame = pd.DataFrame({"group": ["a"] * 5 + ["b"], "value": [1, 2, 3, 4, 100, 9]})
    data, _, figure = chart(frame, kind="box", x="group", y="value")

    assert data["boxes"] == [
        {"label": "a", "count": 5, "q1": 2, "median": 3, "q3": 4, "lower_fence": 1, "upper_fence": 4},
        {"label": "b", "count": 1, "q1": 9, "median": 9, "q3": 9, "lower_fence": 9, "upper_fence": 9},
    ]
    assert list(figure.data[0].median) == [3, 9]
    assert figure.data[0].boxpoints is False


def test_box_accepts_one_numeric_column():
    data, _, figure = chart(pd.DataFrame({"value": [1, 2, 3, 4]}), kind="box", x="value")

    assert data["boxes"][0]["median"] == 2.5
    assert figure.layout.yaxis.title.text == "value"


@pytest.mark.parametrize("values", [[], [None, float("inf")]])
def test_chart_with_no_valid_rows_returns_empty_data(values):
    data, warnings, figure = chart(pd.DataFrame({"value": values}), kind="histogram", x="value")

    assert data["bins"] == []
    assert data["valid_rows"] == 0
    assert warnings[-1] == "No valid rows to plot."
    assert list(figure.data[0].y) == []


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"kind": "bar", "x": "unknown"}, "Unknown chart column"),
        ({"kind": "bar", "x": "group", "y": "group"}, "must be numeric"),
        ({"kind": "histogram", "x": "group"}, "must be numeric"),
        ({"kind": "histogram", "x": "value", "y": "value"}, "only an x column"),
        ({"kind": "line", "x": "value"}, "requires a y column"),
        ({"kind": "scatter", "x": "group", "y": "value"}, "must be numeric"),
    ],
)
def test_chart_rejects_unknown_columns_and_unsupported_pairings(arguments, message):
    frame = pd.DataFrame({"group": ["a"], "value": [1]})

    with pytest.raises(ValueError, match=message):
        make_chart(frame, ChartArgs.model_validate(arguments))


@pytest.mark.parametrize("arguments", [{"kind": "pie", "x": "a"}, {"kind": "bar", "x": 1},
                                       {"kind": "bar", "x": "a", "code": "print(1)"}])
def test_chart_arguments_are_strict(arguments):
    with pytest.raises(ValidationError):
        ChartArgs.model_validate(arguments)
