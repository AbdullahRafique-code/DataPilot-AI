"""Fixed question set and independent references for the DataPilot benchmark."""

from collections import Counter
from math import isfinite
from statistics import correlation, mean, quantiles


def _tool(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


_UK_NEGATIVE_QUANTITY = [
    {"column": "Country", "operator": "eq", "value": "United Kingdom"},
    {"column": "Quantity", "operator": "lt", "value": 0},
]


# Within each case, expected_tools contains alternatives for the same task.
CASES = [
    {
        "id": "bike-mean-count", "dataset": "bike", "split": "dev",
        "question": "What is the arithmetic mean of cnt across all daily records?",
        "expected_status": "answered", "metric": "mean", "answer_abs_tolerance": 0.05,
        "expected_tools": [
            _tool("column_statistics", column="cnt"),
            _tool("query_table", column="cnt", aggregation="mean"),
        ],
        "reference_description": "Use statistics.mean on all finite daily cnt values.",
    },
    {
        "id": "bike-temp-correlation", "dataset": "bike", "split": "dev",
        "question": "What is the Pearson correlation coefficient between temp and cnt?",
        "expected_status": "answered", "metric": "pearson", "answer_abs_tolerance": 0.005,
        "expected_tools": [
            _tool("correlation", x="temp", y="cnt", method="pearson"),
            _tool("correlation", x="cnt", y="temp", method="pearson"),
        ],
        "reference_description": "Use statistics.correlation on paired finite temp and cnt values.",
    },
    {
        "id": "student-absence-outliers", "dataset": "student", "split": "dev",
        "question": "How many values in absences are outliers under the 1.5 × IQR rule?",
        "expected_status": "answered", "metric": "outlier_count",
        "expected_tools": [_tool("detect_outliers", column="absences")],
        "reference_description": "Find inclusive quartiles of finite absences with statistics.quantiles and count values strictly outside the 1.5 IQR fences.",
    },
    {
        "id": "student-grade-histogram", "dataset": "student", "split": "dev",
        "question": "Create a histogram of the final-grade column G3.",
        "expected_status": "answered", "artifact": "histogram",
        "expected_tools": [_tool("create_chart", kind="histogram", x="G3")],
        "reference_description": "Count each finite G3 value independently. Check that the histogram covers the values and that its bins agree with those counts.",
    },
    {
        "id": "bike-unsupported-revenue", "dataset": "bike", "split": "dev",
        "question": "What was the total rental revenue in 2012?",
        "expected_status": "unsupported", "expected_tools": [],
        "reason_terms": ["revenue", "price", "pricing", "fare", "fee"],
        "reference_description": "The table has rental counts and no price, fare, or revenue field, so rental revenue cannot be computed.",
    },
    {
        "id": "student-clarify-grade", "dataset": "student", "split": "dev",
        "question": "What is the average grade?",
        "expected_status": "clarification", "expected_tools": [],
        "reason_terms": ["grade", "g1", "g2", "g3"],
        "reference_description": "Ask which grade is intended. G1, G2, and G3 are different grade columns.",
    },
    {
        "id": "retail-uk-negative-quantity-count", "dataset": "retail", "split": "heldout",
        "question": "How many rows have Country equal to United Kingdom and Quantity less than zero? Count rows.",
        "expected_status": "answered", "metric": "row_count",
        "expected_tools": [
            _tool("query_table", aggregation="count", filters=_UK_NEGATIVE_QUANTITY),
            _tool("query_table", aggregation="count", column="Quantity", filters=_UK_NEGATIVE_QUANTITY),
        ],
        "reference_description": "Count rows in the intersection of Country == 'United Kingdom' and Quantity < 0. The quantity filter has already excluded missing quantities.",
    },
    {
        "id": "retail-row-count", "dataset": "retail", "split": "heldout",
        "question": "How many rows are in the uploaded worksheet?",
        "expected_status": "answered", "metric": "row_count",
        "expected_tools": [_tool("profile_dataset"), _tool("query_table", aggregation="count")],
        "reference_description": "Count worksheet data rows, excluding the header and retaining duplicates.",
    },
    {
        "id": "retail-unsupported-profit", "dataset": "retail", "split": "heldout",
        "question": "What is the retailer's total net profit from the transactions in this workbook?",
        "expected_status": "unsupported", "expected_tools": [],
        "reason_terms": ["cost", "expense", "margin"],
        "reference_description": "Quantity and UnitPrice cannot establish net profit without cost or expense data.",
    },
    {
        "id": "retail-clarify-average-price", "dataset": "retail", "split": "heldout",
        "question": "What is the average UnitPrice for the country I want to analyze?",
        "expected_status": "clarification", "expected_tools": [],
        "reason_terms": ["country", "countries"],
        "reference_description": "Ask which country to use before applying a Country filter.",
    },
]


def _finite_values(column) -> list[float]:
    return [value for value in column.dropna().tolist() if isfinite(value)]


def reference(case: dict, frame) -> dict:
    """Compute a reference from the input table without calling application tools."""
    result = {"expected_numeric": None, "description": case["reference_description"]}
    case_id = case["id"]
    value = None
    if case_id == "bike-mean-count":
        value = mean(_finite_values(frame["cnt"]))
    elif case_id == "bike-temp-correlation":
        pairs = [(x, y) for x, y in frame[["temp", "cnt"]].dropna().itertuples(index=False, name=None)
                 if isfinite(x) and isfinite(y)]
        x, y = zip(*pairs)
        value = correlation(x, y)
    elif case_id == "student-absence-outliers":
        values = _finite_values(frame["absences"])
        if not values:
            raise ValueError("The outlier reference requires at least one finite absence count.")
        q1, _, q3 = quantiles(values, n=4, method="inclusive") if len(values) > 1 else (values[0],) * 3
        spread = 1.5 * (q3 - q1)
        low, high = q1 - spread, q3 + spread
        value = sum(point < low or point > high for point in values)
        result["fences"] = {"lower": float(low), "upper": float(high)}
    elif case_id == "student-grade-histogram":
        values = _finite_values(frame["G3"])
        result["expected_artifact"] = {
            "kind": "histogram", "x": "G3", "valid_rows": len(values),
            "value_counts": [[float(grade), count] for grade, count in sorted(Counter(values).items())],
        }
    elif case_id == "retail-uk-negative-quantity-count":
        selected = frame["Country"].eq("United Kingdom") & frame["Quantity"].lt(0)
        value = int(selected.fillna(False).sum())
    elif case_id == "retail-row-count":
        value = len(frame)
    if value is not None:
        result["expected_numeric"] = float(value)
    return result
