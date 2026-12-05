"""Public tool catalog. Pydantic is used for both wire schemas and validation."""

from pydantic import BaseModel, ConfigDict, Field

from .analysis import CorrelationArgs, OutlierArgs, TableArgs
from .charts import ChartArgs


class ProfileArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ColumnArgs(ProfileArgs):
    column: str = Field(min_length=1, max_length=256)


CATALOG = {
    "profile_dataset": (ProfileArgs, "Count rows, columns, missing cells and duplicate rows, and summarize columns."),
    "column_statistics": (ColumnArgs, "Get descriptive statistics for one named column, including its arithmetic mean if numeric."),
    "query_table": (TableArgs, "Filter, group, aggregate, project or sort a table. Use this for conditional or grouped calculations."),
    "correlation": (CorrelationArgs, "Compute the Pearson or Spearman correlation of two numeric columns."),
    "detect_outliers": (OutlierArgs, "Count numeric outliers using the 1.5 times IQR rule."),
    "create_chart": (ChartArgs, "Build a bar, line, scatter, histogram or box chart using named columns."),
}


def _inline_schema(node, definitions: dict):
    """Inline local references so small models see nested filter arguments directly."""
    if isinstance(node, list):
        return [_inline_schema(item, definitions) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return _inline_schema(definitions[node["$ref"].split("/")[-1]], definitions)
    return {key: _inline_schema(value, definitions) for key, value in node.items()
            if key not in {"$defs", "title"}}


def tool_definitions() -> list[dict]:
    tools = []
    for name, (arguments, description) in CATALOG.items():
        schema = arguments.model_json_schema()
        tools.append({"type": "function", "function": {
            "name": name, "description": description,
            "parameters": _inline_schema(schema, schema.get("$defs", {})),
        }})
    return tools
