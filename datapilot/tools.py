"""Execute one validated, read-only analytical operation on the current frame."""

import json

import pandas as pd
from pydantic import ValidationError

from .analysis import correlation, detect_outliers, query_table
from .charts import make_chart
from .dataset import column_stats_data, profile_data
from .schemas import CATALOG


def execute_tool(frame: pd.DataFrame, name: str, arguments: dict) -> dict:
    if name not in CATALOG:
        raise ValueError("Unknown analytical tool.")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    try:
        args = CATALOG[name][0].model_validate(arguments)
    except ValidationError as exc:
        issues = exc.errors(include_input=False, include_url=False)
        details = [f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}" for issue in issues[:4]]
        raise ValueError("Invalid tool arguments. " + " | ".join(details)) from exc
    if name == "profile_dataset":
        data, warnings = profile_data(frame)
    elif name == "column_statistics":
        data, warnings = column_stats_data(frame, args.column)
    elif name == "query_table":
        data, warnings = query_table(frame, args)
    elif name == "correlation":
        data, warnings = correlation(frame, args)
    elif name == "detect_outliers":
        data, warnings = detect_outliers(frame, args)
    else:
        data, warnings = make_chart(frame, args)
    result = {"operation": name, "data": data, "warnings": warnings}
    json.dumps(result, allow_nan=False)
    return result
