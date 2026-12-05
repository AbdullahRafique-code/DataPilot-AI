from datapilot.evidence import model_evidence


def test_table_values_stay_local_even_for_a_small_complete_table():
    result = {"operation": "query_table", "data": {
        "columns": ["x"], "rows": [{"x": "private"}], "rows_matched": 1}, "warnings": []}
    assert "private" not in str(model_evidence(result, cloud=True, row_count=1))
    assert "private" not in str(model_evidence(result, cloud=True, row_count=100))
    assert "private" in str(model_evidence(result, cloud=False, row_count=100))
    assert result["data"]["rows"] == [{"x": "private"}]


def test_chart_coordinates_stay_local_and_profile_is_bounded():
    chart = {"operation": "create_chart", "data": {"kind": "scatter", "points": [{"x": "secret"}]},
             "warnings": []}
    assert "secret" not in str(model_evidence(chart, cloud=True, row_count=200))
    profile = {"operation": "profile_dataset", "data": {"column_summary": list(range(100))}, "warnings": []}
    assert len(model_evidence(profile, cloud=False, row_count=200)["data"]["column_summary"]) == 6
