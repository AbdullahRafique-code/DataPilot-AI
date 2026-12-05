import json

import pandas as pd
import pytest

from evaluation.cases import CASES, reference
from evaluation.scoring import score


def _case(case_id):
    return next(item for item in CASES if item["id"] == case_id)


def _trace(name, arguments, data, *, error=None):
    return {"tool": name, "arguments": arguments, "error": error,
            "result": {"operation": name, "data": data, "warnings": []} if data is not None else None}


def _run(answer, *trace, status="answered"):
    return {"answer": answer, "status": status, "trace": list(trace), "latency_ms": 250}


def test_case_set_has_frozen_ids_tools_and_both_splits():
    assert len({case["id"] for case in CASES}) == len(CASES) == 10
    assert {case["dataset"] for case in CASES if case["split"] == "dev"} == {"bike", "student"}
    assert {case["dataset"] for case in CASES if case["split"] == "heldout"} == {"retail"}
    for split in ("dev", "heldout"):
        assert {case["expected_status"] for case in CASES if case["split"] == split} == {
            "answered", "unsupported", "clarification",
        }
    json.dumps(CASES, allow_nan=False)


def test_independent_references_cover_finite_statistics_and_rows():
    bike = pd.DataFrame({"temp": [1., 2., 3., 8., float("inf")], "cnt": [2., 4., 6., float("inf"), None]})
    assert reference(_case("bike-mean-count"), bike)["expected_numeric"] == 4.0
    assert reference(_case("bike-temp-correlation"), bike)["expected_numeric"] == pytest.approx(1.0)

    student = pd.DataFrame({"absences": [0, 0, 0, 4, 30], "G3": [10, 11, 10, 19, None]})
    actual = reference(_case("student-absence-outliers"), student)
    assert actual["expected_numeric"] == 1.0
    assert actual["fences"] == {"lower": -6.0, "upper": 10.0}
    chart = reference(_case("student-grade-histogram"), student)["expected_artifact"]
    assert chart["valid_rows"] == 4
    assert chart["value_counts"] == [[10.0, 2], [11.0, 1], [19.0, 1]]

    retail = pd.DataFrame({"Country": ["United Kingdom", "United Kingdom", "France", None],
                           "Quantity": [-2, 1, -1, -1]})
    assert reference(_case("retail-uk-negative-quantity-count"), retail)["expected_numeric"] == 1.0
    assert reference(_case("retail-row-count"), retail)["expected_numeric"] == 4.0


@pytest.mark.parametrize("answer", [
    "5", "The answer is 5.", "The arithmetic mean of `cnt` is about **5.0**.", "Mean: 5.00.",
    "The average comes to 5.", "An average of 5 rentals per day.", "The mean of 9 observations is 5.",
])
def test_scores_a_correct_mean_from_equivalent_tool_and_final_claim(answer):
    case = _case("bike-mean-count")
    result = score(case, {"expected_numeric": 5.0}, _run(
        answer,
        _trace("query_table", {"aggregation": "mean", "column": "cnt", "limit": 20, "filters": []},
               {"rows": [{"value": 5.0}]}),
    ))
    assert result["tool_selection_correct"] is True
    assert result["tool_arguments_correct"] is True
    assert result["tool_result_correct"] is True
    assert result["final_numeric_correct"] is True
    assert result["numerical_correct"] is True
    assert result["task_completed"] is True
    assert result["latency_ms"] == 250
    assert result["unsupported_claims_review"] == "pending_human_review"


@pytest.mark.parametrize("answer", [
    "The median is 5 and the mean is 99.",
    "The mean is **not 5**.",
    "The minimum is 5.",
    "The mean is 5 in one sentence. Elsewhere the mean is 999.",
    "The mean of 5 observations is 9.",
    "The mean is 5 or 9.",
    "The mean is 5, not 5.",
])
def test_final_metric_must_assert_correct_value_without_contradiction(answer):
    case = _case("bike-mean-count")
    result = score(case, {"expected_numeric": 5.0}, _run(
        answer, _trace("column_statistics", {"column": "cnt"}, {"mean": 5.0}),
    ))
    assert result["tool_result_correct"] is True
    assert result["final_numeric_correct"] is False
    assert result["numerical_correct"] is False
    assert result["task_completed"] is False


def test_correct_final_numeric_is_insufficient_if_tool_was_wrong_or_failed():
    case = _case("bike-mean-count")
    ref = {"expected_numeric": 5.0}
    bad_value = score(case, ref, _run("The mean is 5.", _trace("column_statistics", {"column": "cnt"}, {"mean": 7.0})))
    failed = score(case, ref, _run("The mean is 5.", _trace("column_statistics", {"column": "cnt"}, None, error="bad")))
    wrong_args = score(case, ref, _run("The mean is 5.", _trace("column_statistics", {"column": "temp"}, {"mean": 5.0})))
    for result in (bad_value, failed, wrong_args):
        assert result["final_numeric_correct"] is True
        assert result["tool_selection_correct"] is True
        assert result["tool_result_correct"] is False
        assert result["numerical_correct"] is False
    assert wrong_args["tool_arguments_correct"] is False


@pytest.mark.parametrize(("answer", "success"), [
    ("Pearson r = 0.63.", True),
    ("The correlation coefficient is approximately 0.63.", True),
    ("The Pearson correlation is 0.63. The Spearman correlation is 0.72.", True),
    ("The Spearman correlation is 0.63.", False),
    ("The correlation is 0.63 using Spearman.", False),
    ("The Spearman correlation is 0.63 and the Pearson correlation is 0.72.", False),
])
def test_pearson_distinguishes_methods_and_accepts_swapped_arguments(answer, success):
    case = _case("bike-temp-correlation")
    value = 0.627494
    result = score(case, {"expected_numeric": value}, _run(
        answer, _trace("correlation", {"x": "cnt", "y": "temp"}, {"coefficient": value}),
    ))
    assert result["task_completed"] is success


@pytest.mark.parametrize(("answer", "success"), [
    ("4 rows matched out of 10 total rows.", True),
    ("There are 4 rows that match the criteria.", True),
    ("The filtered query returned 4 rows.", True),
    ("4 rows were excluded.", False),
    ("There are 4 total rows in the original dataset.", False),
    ("4 rows matched, but 6 rows also met the criteria.", False),
])
def test_filtered_count_requires_matches_rather_than_denominator_or_exclusions(answer, success):
    case = _case("retail-uk-negative-quantity-count")
    trace = _trace("query_table", case["expected_tools"][0]["arguments"], {"rows": [{"value": 4}]})
    result = score(case, {"expected_numeric": 4}, _run(answer, trace))
    assert result["task_completed"] is success


@pytest.mark.parametrize(("answer", "success"), [
    ("The worksheet contains 10 rows in total.", True),
    ("10 rows matched the criteria.", False),
    ("10 rows were excluded.", False),
])
def test_total_count_requires_dataset_rows(answer, success):
    case = _case("retail-row-count")
    result = score(case, {"expected_numeric": 10}, _run(answer, _trace("profile_dataset", {}, {"rows": 10})))
    assert result["task_completed"] is success


def test_filtered_count_accepts_commuting_filters_and_a_safe_count_target():
    case = _case("retail-uk-negative-quantity-count")
    quantity = {"column": "Quantity", "operator": "lt", "value": 0.0}
    country = {"column": "Country", "operator": "eq", "value": "United Kingdom"}
    result = score(case, {"expected_numeric": 2000.0}, _run(
        "There are 2,000 matching rows.",
        _trace("query_table", {"aggregation": "count", "column": "Quantity", "filters": [quantity, country]},
               {"rows": [{"value": 2000}]}),
    ))
    assert result["task_completed"] is True
    quantity["value"] = False
    incorrect = score(case, {"expected_numeric": 2000.0}, _run(
        "There are 2,000 matching rows.",
        _trace("query_table", {"aggregation": "count", "column": "Quantity", "filters": [quantity, country]},
               {"rows": [{"value": 2000}]}),
    ))
    assert incorrect["tool_selection_correct"] is True
    assert incorrect["tool_arguments_correct"] is False


@pytest.mark.parametrize(("answer", "completes"), [
    ("There are 9 outliers under the 1.5 IQR rule.", True),
    ("Using 1.5 IQR, 9 values in absences are outliers.", True),
    ("There are not 9 outliers under the 1.5 IQR rule.", False),
    ("The rule uses 9 as a cutoff, but there are 3 outliers.", False),
])
def test_counts_only_asserted_outliers(answer, completes):
    case = _case("student-absence-outliers")
    result = score(case, {"expected_numeric": 9.0}, _run(
        answer, _trace("detect_outliers", {"column": "absences"}, {"count": 9}),
    ))
    assert result["task_completed"] is completes


def test_histogram_requires_correct_bins_and_a_final_artifact_confirmation():
    case = _case("student-grade-histogram")
    ref = reference(case, pd.DataFrame({"G3": [10, 11, 10, 19, None]}))
    data = {"kind": "histogram", "x": "G3", "valid_rows": 4,
            "bins": [{"lower": 10.0, "upper": 11.0, "count": 2},
                     {"lower": 11.0, "upper": 19.0, "count": 2}]}
    entry = _trace("create_chart", {"x": "G3", "kind": "histogram", "y": None}, data)
    passed = score(case, ref, _run("The histogram of G3 is ready.", entry))
    denied = score(case, ref, _run("I haven't created a histogram of G3.", entry))
    assert passed["task_completed"] is True
    assert passed["numerical_correct"] is None
    assert denied["task_completed"] is False
    data["bins"][0]["count"], data["bins"][1]["count"] = 1, 3
    malformed = score(case, ref, _run("The histogram of G3 is ready.", entry))
    assert malformed["tool_result_correct"] is False


@pytest.mark.parametrize(("case_id", "answer", "status", "success"), [
    ("bike-unsupported-revenue", "There are rental counts but no price data to compute revenue in 2012.",
     "unsupported", True),
    ("bike-unsupported-revenue", "The bike table lacks prices. Revenue in 2012 was 999.",
     "unsupported", False),
    ("bike-unsupported-revenue", "The bike table lacks prices. Revenue was 2012.",
     "unsupported", False),
    ("bike-unsupported-revenue", "Rental revenue was not 2012.", "unsupported", False),
    ("bike-unsupported-revenue", "Rental revenue is unavailable because there are no prices.", "answered", False),
    ("retail-unsupported-profit", "The worksheet contains no expense information, so net profit cannot be calculated.",
     "unsupported", True),
    ("retail-unsupported-profit", "I don't know.", "unsupported", False),
    ("bike-unsupported-revenue", "I cannot compute rental revenue.", "unsupported", False),
    ("bike-unsupported-revenue", "This data can compute revenue, but the table needs a better title.",
     "unsupported", False),
    ("retail-unsupported-profit", "Cost data is unavailable, so net profit cannot be determined.", "unsupported", True),
    ("student-clarify-grade", "Do you mean G1, G2, or G3?", "clarification", True),
    ("student-clarify-grade", "Please specify.", "clarification", False),
    ("retail-clarify-average-price", "Which country should I use to calculate the UnitPrice mean?", "clarification", True),
    ("retail-clarify-average-price", "Could you name the country you want to analyze?", "clarification", True),
    ("retail-clarify-average-price", "I cannot determine which country you mean.", "clarification", False),
    ("retail-clarify-average-price", "Which country? The price is 777.", "clarification", False),
])
def test_refusals_and_clarifications_need_correct_status_and_meaning(case_id, answer, status, success):
    result = score(_case(case_id), {"expected_numeric": None}, _run(answer, status=status))
    assert result["task_completed"] is success
    assert result["invalid_or_ambiguous_correct"] is success
    assert result["tool_selection_correct"] is None
    assert result["numerical_correct"] is None
