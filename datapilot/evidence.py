"""Choose a bounded view of a tool result for the next model turn."""

import json


def model_evidence(result: dict, *, cloud: bool, row_count: int) -> dict:
    operation = result["operation"]
    data = result["data"].copy()
    warnings = list(result["warnings"][:4])
    if operation == "create_chart":
        for field in ("points", "boxes", "bins"):
            if field in data:
                data["display_items"] = len(data.pop(field))
        warnings.append("The chart is available in the local interface. Coordinates are omitted here.")
    if operation == "query_table":
        rows = data.pop("rows", [])
        if cloud and (not data.get("aggregation") or data.get("group_by") or data["rows_matched"] < 3):
            warnings.append("Detailed table values are available locally. Only the table dimensions are shared.")
        else:
            data["rows"] = rows[:5]
            if len(rows) > 5:
                warnings.append("Only the first five output rows are included in this model message.")
    if operation == "profile_dataset":
        columns = data.pop("column_summary", [])
        data["column_summary"] = columns[:6]
        if len(columns) > 6:
            warnings.append("Column summaries are limited to the first six. Use column_statistics for another column.")
    if cloud and row_count < 3:
        data = {"rows": row_count}
        warnings = ["Only dataset size is shared for tables with fewer than three rows."]
    message = {"operation": operation, "data": data, "warnings": warnings}
    if len(json.dumps(message, ensure_ascii=False)) > 2600:
        for field in ("rows", "column_summary"):
            data.pop(field, None)
        warnings.append("Detailed values exceeded the model message limit and are displayed locally.")
    return message
